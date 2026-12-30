//! CLI error-class tests: every bad input must exit non-zero with a one-line actionable message on stderr and no
//! panic / backtrace / Rust Debug dump. Plain `std::process::Command`, no extra dev-deps.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli_tests");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn fixture(name: &str, body: &str) -> PathBuf {
    let p = dir().join(name);
    std::fs::write(&p, body).unwrap();
    p
}

fn run(args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fymesher"));
    for a in args {
        c.arg(a.as_ref());
    }
    c.output().unwrap()
}

/// Assert: failed (non-zero, not a panic), stderr names the problem, is free of panic/backtrace/Debug noise.
fn fails_with(o: &Output, needle: &str) {
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success(), "expected failure, got success; stderr: {err}");
    assert_ne!(o.status.code(), Some(101), "panicked: {err}");
    assert!(!err.contains("panicked") && !err.contains("RUST_BACKTRACE") && !err.contains("stack backtrace"), "panic noise: {err}");
    assert!(!err.contains("Os {") && !err.contains("Error {") && !err.contains("kind:"), "Debug dump: {err}");
    assert!(err.contains(needle), "stderr lacks {needle:?}: {err}");
    let first: Vec<&str> = err.lines().filter(|l| l.starts_with("fymesher:")).collect();
    assert_eq!(first.len(), 1, "want exactly one 'fymesher:' line: {err}");
}

#[test]
fn help_has_examples() {
    for sub in ["info", "features", "field", "decimate", "remesh", "quad", "guide-check", "dist", "score", "clean", "validate-guides", "mirror-asym", "bench", "visibility", "voxel", "modules", "recipes", "run"] {
        let o = run(&[&sub, &"--help"]);
        assert!(o.status.success(), "{sub} --help");
        let t = String::from_utf8_lossy(&o.stdout);
        assert!(t.contains("Example"), "{sub} --help lacks an Example: {t}");
    }
}

#[test]
fn good_run_still_works() {
    let cube = fixture("good_run_still_works_cube.obj", CUBE);
    let o = run(&[&"info", &cube]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stdout).contains("topology"));
}

#[test]
fn missing_required_arg_names_it() {
    let cube = fixture("missing_required_arg_names_it_cube.obj", CUBE);
    let o = run(&[&"remesh", &cube]);
    assert_eq!(o.status.code(), Some(2));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("--output"), "stderr must name the missing argument: {err}");
}

#[test]
fn bare_invocation_lists_subcommands() {
    let o = run(&[]);
    assert_eq!(o.status.code(), Some(2));
    let err = String::from_utf8_lossy(&o.stderr);
    for sub in ["info", "remesh", "decimate", "clean"] {
        assert!(err.contains(sub), "bare help lacks {sub}: {err}");
    }
    assert!(err.contains("Usage"), "{err}");
    assert!(!err.contains("fymesher: fymesher:"), "{err}");
}

#[test]
fn decimate_target_ge_faces_is_noop() {
    let cube = fixture("decimate_target_ge_faces_is_noop_cube.obj", CUBE);
    for n in ["12", "100000"] {
        let o = dir().join(format!("decimate_target_ge_faces_is_noop_o{n}.obj"));
        let r = run(&[&"decimate", &cube, &"-o", &o, &"--target-faces", &n]);
        assert!(r.status.success(), "N={n}: {}", String::from_utf8_lossy(&r.stderr));
        // FYM-STR2 (FYM-AOA2 D): the written file is the cube itself: 12 faces, the same vertex positions
        let key = |m: &fymesher_core::TriMesh| {
            let mut v: Vec<[u64; 3]> = m.positions.iter().map(|p| p.map(f64::to_bits)).collect();
            v.sort_unstable();
            v
        };
        let (a, b) = (fymesher_core::io::load(&cube).unwrap(), fymesher_core::io::load(&o).unwrap());
        assert_eq!(b.n_faces(), 12, "N={n}: a no-op decimate keeps every face");
        assert_eq!(key(&b), key(&a), "N={n}: a no-op decimate keeps every vertex where it was");
    }
}

#[test]
fn unknown_flag_keeps_clap_message() {
    let cube = fixture("unknown_flag_keeps_clap_message_cube.obj", CUBE);
    let o = run(&[&"info", &cube, &"--bogus"]);
    assert_eq!(o.status.code(), Some(2));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("--bogus") && err.contains("Usage"), "{err}");
}

// ---- FYM-T15: remesh / field / quad contracts ----

/// Cube + a second cube sharing only the corner vertex (1,1,1): a pinch vertex, every edge manifold.
fn two_cubes_pinch() -> String {
    let mut s = String::new();
    for (ox, oy, oz) in [(0, 0, 0), (1, 1, 1)] {
        for (x, y, z) in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)] {
            s += &format!("v {} {} {}\n", x + ox, y + oy, z + oz);
        }
    }
    for base in [0usize, 8] {
        for f in [(1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8)] {
            let m = |i: usize| if base == 8 && i == 1 { 7 } else { i + base };
            s += &format!("f {} {} {}\n", m(f.0), m(f.1), m(f.2));
        }
    }
    s
}

#[test]
fn remesh_still_splits_pinch_vertices() {
    let p = fixture("remesh_pinch.obj", &two_cubes_pinch());
    let o = dir().join("remesh_pinch_out.obj");
    let _ = std::fs::remove_file(&o);
    let out = run(&[&"remesh", &p, &"-o", &o, &"--target-faces", &"200"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(o.exists());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout JSON");
    assert!(v["pinch_vertices_split"].as_u64().unwrap() >= 1, "{v}");
}

#[test]
fn quad_mode_rejects_mesh_extension_output() {
    let cube = fixture("quad_ext_cube.obj", CUBE);
    for (mode, name) in [("quad", "quad_ext_a.obj"), ("quad-dominant", "quad_ext_b.glb"), ("quad", "quad_ext_c.gltf")] {
        let o = dir().join(name);
        let _ = std::fs::remove_dir_all(o.with_extension(""));
        let out = run(&[&"remesh", &cube, &"-o", &o, &"--mode", &mode, &"--target-faces", &"50"]);
        fails_with(&out, "quad mode writes a directory of LOD meshes: pass -o <dir> (no extension)");
        assert!(!o.exists() && !o.with_extension("").exists(), "must not create anything");
    }
}

#[test]
fn quad_mode_warns_about_ignored_flags() {
    let cube = fixture("quad_warn_cube.obj", CUBE);
    let o = dir().join("quad_warn_out");
    let out = run(&[&"remesh", &cube, &"-o", &o, &"--mode", &"quad", &"--target-faces", &"50", &"--weld", &"0.001", &"--iterations", &"3"]);
    let err = String::from_utf8_lossy(&out.stderr);
    let w: Vec<&str> = err.lines().filter(|l| l.contains("ignored in quad mode")).collect();
    assert_eq!(w.len(), 1, "want exactly one warning line: {err}");
    assert!(w[0].contains("--weld") && w[0].contains("--iterations"), "{}", w[0]);
    assert!(!w[0].contains("--features") && !w[0].contains("--target-edge"), "{}", w[0]);
}

#[test]
fn field_and_quad_validate_input_before_creating_out() {
    let missing = dir().join("p3_missing_input.obj");
    for sub in ["field", "quad"] {
        let out = dir().join(format!("p3_{sub}_deep")).join("new").join("dir");
        let _ = std::fs::remove_dir_all(dir().join(format!("p3_{sub}_deep")));
        let o = run(&[&sub, &missing, &"--out", &out]);
        assert_eq!(o.status.code(), Some(2), "{sub}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(!dir().join(format!("p3_{sub}_deep")).exists(), "{sub} created the output dir before validating input");
    }
}

fn quad_stderr(name: &str, extra: &[&str]) -> String {
    let cube = fixture(&format!("{name}_cube.obj"), CUBE);
    let o = dir().join(name);
    let _ = std::fs::remove_dir_all(&o);
    let mut args: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"remesh", &cube, &"-o", &o, &"--mode", &"quad", &"--target-faces", &"50"];
    for e in extra {
        args.push(e);
    }
    String::from_utf8_lossy(&run(&args).stderr).to_string()
}

#[test]
fn quad_mode_no_flags_no_warning() {
    let cube = fixture("quad_nowarn_cube.obj", CUBE);
    for (mode, name) in [("quad", "quad_nowarn_a"), ("quad-dominant", "quad_nowarn_b")] {
        let o = dir().join(name);
        let _ = std::fs::remove_dir_all(&o);
        let out = run(&[&"remesh", &cube, &"-o", &o, &"--mode", &mode, &"--target-faces", &"50"]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!err.contains("ignored in quad mode"), "{mode}: spurious warning: {err}");
    }
}

#[test]
fn quad_mode_warns_for_explicit_default_values() {
    let err = quad_stderr("quad_explicit_defaults", &["--weld", "0", "--iterations", "10", "--feature-angle", "35", "--features", "voting"]);
    for f in ["--weld", "--iterations", "--feature-angle", "--features"] {
        assert!(err.contains(f) && err.contains("ignored in quad mode"), "missing {f}: {err}");
    }
}

#[test]
fn quad_mode_warns_for_predecimate_and_budget_iterations() {
    let err = quad_stderr("quad_warn_pre", &["--predecimate", "5000", "--budget-iterations", "3"]);
    assert!(err.contains("--predecimate") && err.contains("--budget-iterations") && err.contains("ignored in quad mode"), "{err}");
}

#[test]
fn quad_route_b_warns_guides_unused() {
    let err = quad_stderr("quad_rb_guides", &["--backend", "route-b", "--guides", "nonexistent_guides.json"]);
    assert!(err.contains("--guides is not used with --backend route-b"), "{err}");
}

#[test]
fn quad_mode_rejects_all_mesh_extensions_but_allows_dotted_dir() {
    let cube = fixture("quad_ext2_cube.obj", CUBE);
    let _ = std::fs::remove_dir_all(dir().join("quad_ext2_x"));
    for ext in ["ply", "stl", "fbx", "usd", "usdz", "OBJ"] {
        let o = dir().join(format!("quad_ext2_x.{ext}"));
        let out = run(&[&"remesh", &cube, &"-o", &o, &"--mode", &"quad", &"--target-faces", &"50"]);
        fails_with(&out, "quad mode writes a directory");
        assert!(!dir().join("quad_ext2_x").exists(), "{ext}: created a dir");
    }
    let d = dir().join("quad_ext2_out.v2");
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::remove_dir_all(dir().join("quad_ext2_out"));
    let out = run(&[&"remesh", &cube, &"-o", &d, &"--mode", &"quad", &"--target-faces", &"50"]);
    assert!(!String::from_utf8_lossy(&out.stderr).contains("quad mode writes a directory"), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn quad_mode_missing_target_faces_error_comes_before_warning() {
    let err = quad_stderr_no_tf("quad_notf");
    assert!(err.contains("needs --target-faces") && !err.contains("ignored in quad mode"), "{err}");
}

fn quad_stderr_no_tf(name: &str) -> String {
    let cube = fixture(&format!("{name}_cube.obj"), CUBE);
    let o = dir().join(name);
    String::from_utf8_lossy(&run(&[&"remesh", &cube, &"-o", &o, &"--mode", &"quad", &"--target-edge", &"0.1"]).stderr).to_string()
}

// ---- T15c: help text + quad output directory naming ----

/// The `--help` block of one flag: from its "  --flag" line to the next flag line.
fn flag_help(help: &str, flag: &str) -> String {
    let mut out = String::new();
    let mut on = false;
    for l in help.lines() {
        let t = l.trim_start();
        // long help: flag lines are indented <= 6, their doc lines 10
        let is_flag_line = t.starts_with('-') && l.len() - t.len() <= 6;
        if is_flag_line {
            on = t.starts_with(&format!("{flag} ")) || t.contains(&format!(", {flag} ")) || t == flag;
        }
        if on {
            out.push_str(l);
            out.push('\n');
        }
    }
    out
}

#[test]
fn remesh_help_mentions_every_default() {
    let o = run(&[&"remesh", &"--help"]);
    let h = String::from_utf8_lossy(&o.stdout).to_string();
    for (flag, def) in [("--iterations", "(default 10)"), ("--feature-angle", "(default 35)"), ("--weld", "(default 0)"),
                        ("--features", "(default voting"), ("--budget-iterations", "(default 3)"), ("--target-rel", "(default 0.01)"),
                        ("--mode", "default"), ("--backend", "default")] {
        let b = flag_help(&h, flag);
        assert!(!b.is_empty(), "no help block for {flag}: {h}");
        assert!(b.contains(def) || b.contains("[default:"), "{flag} help lacks its default {def:?}: {b}");
    }
}

#[test]
fn remesh_weld_help_tells_the_truth() {
    let h = String::from_utf8_lossy(&run(&[&"remesh", &"--help"]).stdout).to_string();
    let b = flag_help(&h, "--weld");
    assert!(!b.contains("load raw"), "remesh never loads raw: {b}");
    assert!(b.contains("exact duplicates"), "{b}");
}

/// Subcommand names as declared in the `enum Cmd` of src/main.rs (variant -> kebab-case), independent of the help text.
fn declared_subcommands() -> Vec<String> {
    let src = include_str!("../src/main.rs");
    let body = &src[src.find("enum Cmd {").expect("enum Cmd")..];
    let body = &body[..body.find("\n}\n").expect("end of enum Cmd")];
    let mut v = Vec::new();
    for l in body.lines() {
        let Some(r) = l.strip_prefix("    ") else { continue };
        if !r.starts_with(|c: char| c.is_ascii_uppercase()) {
            continue;
        }
        let name: String = r.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
        let mut k = String::new();
        for (i, c) in name.chars().enumerate() {
            if c.is_ascii_uppercase() {
                if i > 0 {
                    k.push('-');
                }
                k.push(c.to_ascii_lowercase());
            } else {
                k.push(c);
            }
        }
        v.push(k);
    }
    v
}

/// Subcommand names listed in clap's own `Commands:` section of `fymesher --help`.
fn listed_subcommands(help: &str) -> Vec<String> {
    let mut on = false;
    let mut v = Vec::new();
    for l in help.lines() {
        if l.starts_with("Commands:") {
            on = true;
        } else if on && (l.is_empty() || !l.starts_with(' ')) {
            break;
        } else if on && l.starts_with("  ") && !l.starts_with("   ") {
            if let Some(n) = l.split_whitespace().next() {
                v.push(n.to_string());
            }
        }
    }
    v
}

#[test]
fn top_level_help_lists_every_subcommand() {
    let o = run(&[&"--help"]);
    let h = String::from_utf8_lossy(&o.stdout).to_string();
    let declared = declared_subcommands();
    assert!(declared.len() >= 13, "parsed too few declared subcommands: {declared:?}");
    for sub in &declared {
        assert!(h.lines().any(|l| l.trim_start().starts_with(&format!("{sub} "))), "--help lacks subcommand {sub}: {h}");
    }
    let mut listed: Vec<String> = listed_subcommands(&h).into_iter().filter(|n| n != "help").collect();
    let mut decl = declared.clone();
    listed.sort();
    decl.sort();
    assert_eq!(listed, decl, "help Commands: section differs from enum Cmd");
    for sub in &declared {
        assert!(run(&[sub, &"--help"]).status.success(), "{sub} --help");
    }
}

#[test]
fn no_flag_shows_its_default_twice() {
    for sub in declared_subcommands() {
        let h = String::from_utf8_lossy(&run(&[&sub, &"--help"]).stdout).to_string();
        let mut blocks: Vec<String> = Vec::new();
        for l in h.lines() {
            let t = l.trim_start();
            if t.starts_with('-') && l.len() - t.len() <= 6 {
                blocks.push(String::new());
            }
            if let Some(b) = blocks.last_mut() {
                b.push_str(l);
                b.push('\n');
            }
        }
        for b in blocks {
            let lc = b.to_ascii_lowercase();
            assert!(!(lc.contains("(default") && lc.contains("[default:")), "{sub}: default shown twice: {b}");
        }
    }
}

#[test]
fn info_score_weld_help_uses_clap_default_only() {
    for sub in ["info", "score", "features"] {
        let h = String::from_utf8_lossy(&run(&[&sub, &"--help"]).stdout).to_string();
        let b = flag_help(&h, "--weld");
        assert!(b.contains("[default: 0]"), "{sub}: {b}");
        assert!(!b.contains("(default"), "{sub}: {b}");
    }
}

#[test]
fn remesh_mode_help_lists_modes() {
    let h = String::from_utf8_lossy(&run(&[&"remesh", &"--help"]).stdout).to_string();
    let b = flag_help(&h, "--mode");
    for m in ["tri", "quad", "quad-dominant"] {
        assert!(b.contains(m), "--mode help lacks {m}: {b}");
    }
    assert!(b.contains("[default: tri]"), "{b}");
    assert!(!b.contains("directory of LODs"), "remesh writes one LOD: {b}");
    assert!(b.contains("one LOD") && b.contains("lod0_"), "{b}");
}

#[test]
fn quad_help_documents_overwrite() {
    for (sub, flag) in [("remesh", "--output"), ("quad", "--out")] {
        let h = String::from_utf8_lossy(&run(&[&sub, &"--help"]).stdout).to_string();
        let b = flag_help(&h, flag);
        assert!(b.contains("existing files with the same names are overwritten"), "{sub} {flag}: {b}");
    }
}

#[test]
fn quad_output_that_is_a_file_is_rejected() {
    let cube = fixture("t15d_cube.obj", CUBE);
    for name in ["t15d_afile", "t15d_f.v2"] {
        let f = fixture(name, "keep me");
        let needle = format!("quad mode writes a directory: {} is a file", f.display());
        for mode in ["quad", "quad-dominant"] {
            let o = run(&[&"remesh", &cube, &"-o", &f, &"--mode", &mode, &"--target-faces", &"50"]);
            fails_with(&o, &needle);
            assert_eq!(o.status.code(), Some(2));
            assert_eq!(std::fs::read_to_string(&f).unwrap(), "keep me");
        }
        let o = run(&[&"quad", &cube, &"--out", &f, &"--budgets", &"50"]);
        fails_with(&o, &needle);
        assert_eq!(o.status.code(), Some(2));
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "keep me");
    }
}

#[test]
fn quad_output_dangling_symlink_and_trailing_slash_rejected() {
    let cube = fixture("t15e_cube.obj", CUBE);
    // dangling symlink
    let l = dir().join("t15e_dangling");
    let _ = std::fs::remove_file(&l);
    std::os::unix::fs::symlink(dir().join("t15e_nowhere"), &l).unwrap();
    let needle = format!("quad mode writes a directory: {} is not a directory", l.display()); // FYM-T20 nit: was "is a file"
    for args in [
        vec!["quad".to_string(), cube.display().to_string(), "--out".into(), l.display().to_string(), "--budgets".into(), "50".into()],
        vec!["remesh".into(), cube.display().to_string(), "-o".into(), l.display().to_string(), "--mode".into(), "quad".into(), "--target-faces".into(), "50".into()],
    ] {
        let refs: Vec<&dyn AsRef<std::ffi::OsStr>> = args.iter().map(|x| x as &dyn AsRef<std::ffi::OsStr>).collect();
        let o = run(&refs);
        fails_with(&o, &needle);
        assert_eq!(o.status.code(), Some(2));
        assert!(std::fs::symlink_metadata(&l).unwrap().file_type().is_symlink());
        assert!(!dir().join("t15e_nowhere").exists());
    }
    // file with trailing slash
    let f = fixture("t15e_afile", "keep me");
    let slashed = format!("{}/", f.display());
    let o = run(&[&"quad", &cube, &"--out", &slashed, &"--budgets", &"50"]);
    fails_with(&o, "quad mode writes a directory:");
    assert!(String::from_utf8_lossy(&o.stderr).contains("is a file"));
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(std::fs::read_to_string(&f).unwrap(), "keep me");
}

#[test]
fn negative_weld_space_forms_and_flag_swallow_guard() {
    let soup = fixture("t15e_soup.obj", &cube_soup());
    for sub in ["info", "features"] {
        // FYM-T20: -inf / nan are rejected as non-finite (non_finite_numeric_flags_rejected); the space form still parses
        for w in ["-1e-3", "-.5", "-1"] {
            let o = run(&[&sub, &soup, &"--weld", &w]);
            assert!(o.status.success(), "{sub} --weld {w}: {}", String::from_utf8_lossy(&o.stderr));
        }
    }
    let o = run(&[&"score", &soup, &soup, &"--weld", &"-1e-3"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = dir().join("t15e_w.obj");
    for w in ["-1e-3", "-.5"] {
        let o = run(&[&"remesh", &soup, &"--target-faces", &"100", &"--weld", &w, &"-o", &out]);
        assert!(o.status.success(), "remesh --weld {w}: {}", String::from_utf8_lossy(&o.stderr));
    }
    // a following flag is not silently swallowed into a weld of 0: clear error, nothing written
    let _ = std::fs::remove_file(&out);
    for tail in [vec!["--features"], vec!["-o"]] {
        let mut a: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"remesh", &soup, &"--target-faces", &"100", &"--weld"];
        for t in &tail {
            a.push(t);
        }
        let o = run(&a);
        assert!(!o.status.success());
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("--weld") && err.contains(tail[0]) && !err.contains("panicked"), "{err}");
        assert!(!out.exists());
    }
    let o = run(&[&"info", &soup, &"--weld", &"--help"]);
    assert!(!o.status.success());
}

#[test]
fn quad_output_non_empty_dir_still_allowed() {
    let cube = fixture("t15d_cube2.obj", CUBE);
    let d = dir().join("t15d_nonempty");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("other.txt"), "x").unwrap();
    let o = run(&[&"remesh", &cube, &"-o", &d, &"--mode", &"quad", &"--target-faces", &"50"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(d.join("other.txt").exists() && d.join("quad_report.json").exists());
}

/// `--weld -1` (space) and `--weld=-1` must behave the same on every subcommand that has --weld.
#[test]
fn negative_weld_space_and_equals_agree() {
    let soup = fixture("t15d_soup.obj", &cube_soup());
    let strip = |b: &[u8]| -> serde_json::Value {
        let mut v: serde_json::Value = serde_json::from_slice(b).unwrap();
        fn rm(v: &mut serde_json::Value) {
            match v {
                serde_json::Value::Object(m) => {
                    m.retain(|k, _| !(k.contains("seconds") || k.contains("rss") || k == "output"));
                    m.values_mut().for_each(rm);
                }
                serde_json::Value::Array(a) => a.iter_mut().for_each(rm),
                _ => {}
            }
        }
        rm(&mut v);
        v
    };
    let o1 = dir().join("t15d_w1.obj");
    let o2 = dir().join("t15d_w2.obj");
    let cases: Vec<(&str, Vec<String>)> = vec![
        ("info", vec!["info".into(), soup.display().to_string()]),
        ("features", vec!["features".into(), soup.display().to_string()]),
        ("score", vec!["score".into(), soup.display().to_string(), soup.display().to_string()]),
        ("remesh", vec!["remesh".into(), soup.display().to_string(), "--target-faces".into(), "100".into()]),
    ];
    for (name, base) in cases {
        let mut outs = Vec::new();
        for spaced in [true, false] {
            let mut a = base.clone();
            if spaced {
                a.push("--weld".into());
                a.push("-1".into());
            } else {
                a.push("--weld=-1".into());
            }
            if name == "remesh" {
                a.push("-o".into());
                a.push(if spaced { o1.display().to_string() } else { o2.display().to_string() });
            }
            let refs: Vec<&dyn AsRef<std::ffi::OsStr>> = a.iter().map(|x| x as &dyn AsRef<std::ffi::OsStr>).collect();
            let r = run(&refs);
            assert!(r.status.success(), "{name} spaced={spaced}: {}", String::from_utf8_lossy(&r.stderr));
            outs.push(strip(&r.stdout));
        }
        assert_eq!(outs[0], outs[1], "{name}: --weld -1 vs --weld=-1");
    }
    assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o2).unwrap());
    // behaviours: features <0 loads raw (36 verts of soup -> more feature edges than the welded 12)
    let f = |w: &[&str]| -> serde_json::Value {
        let mut a: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"features", &soup];
        for x in w {
            a.push(x);
        }
        serde_json::from_slice(&run(&a).stdout).unwrap()
    };
    assert_ne!(strip(&serde_json::to_vec(&f(&["--weld", "-1"])).unwrap()), strip(&serde_json::to_vec(&f(&["--weld", "0"])).unwrap()),
               "features: <0 is raw, 0 welds exact duplicates");
}

/// CUBE as a triangle soup: every face owns its 3 vertices (exact duplicates across faces).
fn cube_soup() -> String {
    let mut v: Vec<&str> = Vec::new();
    let mut f: Vec<[usize; 3]> = Vec::new();
    for l in CUBE.lines() {
        if l.starts_with("v ") {
            v.push(l);
        } else if let Some(r) = l.strip_prefix("f ") {
            let i: Vec<usize> = r.split(' ').map(|x| x.parse().unwrap()).collect();
            f.push([i[0], i[1], i[2]]);
        }
    }
    let mut s = String::new();
    for t in &f {
        for &i in t {
            s.push_str(v[i - 1]);
            s.push('\n');
        }
    }
    for k in 0..f.len() {
        s.push_str(&format!("f {} {} {}\n", 3 * k + 1, 3 * k + 2, 3 * k + 3));
    }
    s
}

#[test]
fn remesh_welds_exact_duplicates_for_any_weld_le_zero() {
    let soup = fixture("t15c_soup.obj", &cube_soup());
    let cube = fixture("t15c_cube.obj", CUBE);
    let mut outs = Vec::new();
    for (tag, w) in [("none", None), ("zero", Some("0")), ("neg", Some("-1")), ("small", Some("1e-6"))] {
        let o = dir().join(format!("t15c_remesh_{tag}.obj"));
        let _ = std::fs::remove_file(&o);
        let mut a: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"remesh", &soup, &"-o", &o, &"--target-faces", &"100"];
        let flag = w.map(|x| format!("--weld={x}"));
        if let Some(f) = &flag {
            a.push(f);
        }
        let r = run(&a);
        assert!(r.status.success(), "{tag}: {}", String::from_utf8_lossy(&r.stderr));
        outs.push(std::fs::read(&o).unwrap());
    }
    let oc = dir().join("t15c_remesh_cube.obj");
    let _ = std::fs::remove_file(&oc);
    assert!(run(&[&"remesh", &cube, &"-o", &oc, &"--target-faces", &"100"]).status.success());
    let welded = std::fs::read(&oc).unwrap();
    for (i, o) in outs.iter().enumerate() {
        assert_eq!(o, &welded, "variant {i}: soup output must equal the welded-cube output (exact duplicates are always welded)");
    }
}

#[test]
fn quad_dotted_dir_name_used_verbatim() {
    let cube = fixture("t15c_q_cube.obj", CUBE);
    let base = dir().join("t15c_q");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let sibling = base.join("out");
    std::fs::create_dir(&sibling).unwrap();
    std::fs::write(sibling.join("keep.txt"), "x").unwrap();
    let d = base.join("out.v2");
    let o = run(&[&"remesh", &cube, &"-o", &d, &"--mode", &"quad", &"--target-faces", &"50"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let j: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(std::path::PathBuf::from(j["out"].as_str().unwrap()), d, "JSON out must be the directory created");
    assert!(d.join("quad_report.json").exists(), "nothing written to {d:?}");
    let names: Vec<_> = std::fs::read_dir(&sibling).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names.len(), 1, "sibling dir 'out' was written into: {names:?}");
}

// ------------------------------------------------------------------------------------------------ FYM-V1 visibility

/// CUBE ([0,1]^3) plus a copy shrunk to [0.25,0.75]^3 inside it (faces 13..24).
fn cube_in_cube() -> String {
    let mut s = CUBE.to_string();
    for l in CUBE.lines().filter(|l| l.starts_with("v ")) {
        let c: Vec<f64> = l[2..].split(' ').map(|x| x.parse().unwrap()).collect();
        s.push_str(&format!("v {} {} {}\n", 0.25 + 0.5 * c[0], 0.25 + 0.5 * c[1], 0.25 + 0.5 * c[2]));
    }
    for l in CUBE.lines().filter(|l| l.starts_with("f ")) {
        let i: Vec<usize> = l[2..].split(' ').map(|x| x.parse().unwrap()).collect();
        s.push_str(&format!("f {} {} {}\n", i[0] + 8, i[1] + 8, i[2] + 8));
    }
    s
}

fn vis_json(args: &[&dyn AsRef<std::ffi::OsStr>]) -> serde_json::Value {
    let mut a: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"visibility"];
    a.extend_from_slice(args);
    let o = run(&a);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap()
}

fn scores_of(p: &Path) -> Vec<f64> {
    let j: serde_json::Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
    j["score"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

#[test]
fn visibility_cube_in_cube_hidden_share() {
    let p = fixture("v1_cic.obj", &cube_in_cube());
    let j = vis_json(&[&p]);
    let h = &j["hidden_share"];
    assert_eq!(j["faces"], 24);
    assert_eq!((j["directions"].as_u64(), j["views_per_side_max"].as_u64()), (Some(64), Some(32)));
    for r in h["hidden"].as_array().unwrap() {
        assert_eq!(r["faces"], 12, "{r}");
        assert_eq!(r["area"].as_f64(), Some(1.5));
        assert_eq!(r["count_share"].as_f64(), Some(0.5));
        assert_eq!(r["area_share"].as_f64(), Some(1.5 / 7.5));
    }
    assert_eq!(h["hidden"][0]["rule"], "score == 0");
    assert_eq!((h["components"].as_u64(), h["components_fully_hidden"].as_u64()), (Some(2), Some(1)));
    assert_eq!(h["total_area"].as_f64(), Some(7.5));
    assert_eq!(h["inner_only"]["faces"], 0);
    for k in ["load", "weld", "visibility", "report", "write", "total"] {
        assert!(j["seconds"][k].is_number(), "seconds.{k}");
    }
    assert!(j["peak_rss_mb"].as_f64().unwrap() > 0.0);
}

#[test]
fn visibility_writes_scores_glb_and_mesh() {
    let p = fixture("v1_out_cic.obj", &cube_in_cube());
    let (s, g, o) = (dir().join("v1_out_scores.json"), dir().join("v1_out_vis.glb"), dir().join("v1_out_mesh.obj"));
    for f in [&s, &g, &o] {
        let _ = std::fs::remove_file(f);
    }
    let j = vis_json(&[&p, &"--scores", &s, &"--glb", &g, &"-o", &o]);
    let sc: serde_json::Value = serde_json::from_slice(&std::fs::read(&s).unwrap()).unwrap();
    assert_eq!(sc["faces"], 24);
    assert_eq!(sc["format"], "fymesher-visibility-scores/1");
    let fnv = std::fs::read(&p).unwrap().iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    assert_eq!(sc["input_fnv1a64"], format!("{fnv:016x}"));
    assert_eq!(j["input_fnv1a64"], sc["input_fnv1a64"]);
    let v = scores_of(&s);
    assert_eq!(v.len(), 24);
    assert!(v[..12].iter().all(|&x| x == 1.0) && v[12..].iter().all(|&x| x == 0.0), "{v:?}");
    // the GLB carries COLOR_0 and _VISIBILITY and loads back in fymesher (same faces as -o and the scores)
    let b = std::fs::read(&g).unwrap();
    let jl = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let gj: serde_json::Value = serde_json::from_slice(&b[20..20 + jl]).unwrap();
    let at = &gj["meshes"][0]["primitives"][0]["attributes"];
    assert!(at["COLOR_0"].is_number() && at["_VISIBILITY"].is_number(), "{at}");
    for m in [&g, &o] {
        let i = run(&[&"info", m]);
        assert!(i.status.success(), "{m:?}: {}", String::from_utf8_lossy(&i.stderr));
        let ij: serde_json::Value = serde_json::from_slice(&i.stdout).unwrap();
        assert_eq!(ij["topology"]["faces"], 24, "{m:?}");
    }
}

#[test]
fn visibility_ground_cone_and_views() {
    let p = fixture("v1_gc_cube.obj", CUBE); // [0,1]^3: faces 0,1 bottom (z = 0), 2,3 top
    let s = dir().join("v1_gc_scores.json");
    let j = vis_json(&[&p, &"--ground-z", &"0", &"--scores", &s]);
    assert_eq!(j["hidden_share"]["ground_faces"], 2);
    let v = scores_of(&s);
    assert_eq!(&v[..2], &[0.0, 0.0]);
    assert!(v[2..].iter().all(|&x| x == 1.0));
    // the camera from above (cone 60 degrees around +z): top 1 > sides > bottom 0
    vis_json(&[&p, &"--cone", &"z,60", &"--scores", &s]);
    let v = scores_of(&s);
    assert_eq!((v[2], v[3], v[0], v[1]), (1.0, 1.0, 0.0, 0.0));
    assert!(v[4..].iter().all(|&x| x > 0.0 && x < 1.0), "{v:?}");
    // the same cone written as a vector
    let s2 = dir().join("v1_gc_scores2.json");
    vis_json(&[&p, &"--cone", &"0,0,2,60", &"--scores", &s2]);
    assert_eq!(scores_of(&s2), v);
    // an explicit list: one camera straight above
    let views = fixture("v1_gc_views.json", r#"{"views": [[0, 0, 1]]}"#);
    vis_json(&[&p, &"--views", &views, &"--scores", &s]);
    assert_eq!(scores_of(&s), vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn visibility_soup_with_weld_matches_indexed() {
    let soup = fixture("v1_soup.obj", &cube_soup());
    let cube = fixture("v1_soup_cube.obj", CUBE);
    let strip = |mut j: serde_json::Value| {
        // the input differs by construction (file, its hash, the vertex count before the weld is the same after it)
        for k in ["seconds", "peak_rss_mb", "input", "input_fnv1a64", "scores", "weld"] {
            j.as_object_mut().unwrap().remove(k);
        }
        j
    };
    let (s1, s2) = (dir().join("v1_soup_s1.json"), dir().join("v1_soup_s2.json"));
    let a = strip(vis_json(&[&cube, &"--scores", &s1]));
    let b = strip(vis_json(&[&soup, &"--scores", &s2]));
    assert_eq!(a, b, "default weld (exact duplicates): the soup is the cube");
    assert_eq!(scores_of(&s1), scores_of(&s2));
    let c = strip(vis_json(&[&soup, &"--weld", &"1e-6"]));
    assert_eq!(a, c);
    assert_eq!(a["hidden_share"]["components"], 1);
}

#[test]
fn visibility_deterministic_across_threads() {
    let p = fixture("v1_det.obj", &cube_in_cube());
    let mut outs = Vec::new();
    for t in ["1", "16", "16"] {
        let s = dir().join(format!("v1_det_{t}_{}.json", outs.len()));
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .args(["visibility".as_ref(), p.as_os_str(), "--dirs".as_ref(), "32".as_ref(), "--cone".as_ref(), "1,0.3,0.5,100".as_ref(),
                   "--scores".as_ref(), s.as_os_str()])
            .env("RAYON_NUM_THREADS", t)
            .output()
            .unwrap();
        assert!(o.status.success());
        let mut j: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        j.as_object_mut().unwrap().remove("seconds");
        j.as_object_mut().unwrap().remove("peak_rss_mb");
        j.as_object_mut().unwrap().remove("scores");
        outs.push((std::fs::read(&s).unwrap(), j));
    }
    assert_eq!(outs[0], outs[1]);
    assert_eq!(outs[1], outs[2]);
}

#[test]
fn visibility_accepts_nonmanifold_and_partly_degenerate_input() {
    // a fin through the cube on its bottom / top diagonals: non-manifold edges (remesh refuses this, visibility not)
    let fin = format!("{CUBE}f 1 3 7\nf 1 7 5\nv 5 5 5\nv 6 5 5\nv 7 5 5\nf 9 10 11\n");
    let p = fixture("v1_nm.obj", &fin);
    let s = dir().join("v1_nm_scores.json");
    let j = vis_json(&[&p, &"--scores", &s]);
    assert_eq!(j["hidden_share"]["degenerate_faces"], 1);
    assert_eq!(j["hidden_share"]["faces"], 14);
    assert_eq!(j["hidden_share"]["hidden"][0]["faces"], 2);
    let v = scores_of(&s);
    assert_eq!(v.len(), 15);
    assert!(v[..12].iter().all(|&x| x == 1.0) && v[12..].iter().all(|&x| x == 0.0), "{v:?}");
}

#[test]
fn visibility_errors_are_one_line_and_write_nothing() {
    let cube = fixture("v1_err_cube.obj", CUBE);
    let empty = fixture("v1_err_empty.obj", "");
    let missing = dir().join("v1_err_missing.obj");
    let s = dir().join("v1_err_scores.json");
    let _ = std::fs::remove_file(&s);
    fails_with(&run(&[&"visibility", &missing, &"--scores", &s]), "not found");
    fails_with(&run(&[&"visibility", &empty, &"--scores", &s]), "no faces");
    fails_with(&run(&[&"visibility", &cube, &"--dirs", &"63", &"--scores", &s]), "--dirs 63");
    fails_with(&run(&[&"visibility", &cube, &"--dirs", &"0"]), "positive integer");
    for c in ["w,60", "z", "z,0", "z,181", "z,nan", "0,0,0,30", "1,2,30", "z,60,1"] {
        fails_with(&run(&[&"visibility", &cube, &"--cone", &c, &"--scores", &s]), "--cone");
    }
    fails_with(&run(&[&"visibility", &cube, &"--ground-z", &"nan", &"--scores", &s]), "--ground-z");
    fails_with(&run(&[&"visibility", &cube, &"--ground-z=-inf", &"--scores", &s]), "--ground-z");
    fails_with(&run(&[&"visibility", &cube, &"--weld", &"inf", &"--scores", &s]), "--weld");
    fails_with(&run(&[&"visibility", &cube, &"--eps", &"0"]), "> 0");
    for (name, body) in [("v1_err_v1.json", "{"), ("v1_err_v2.json", "[]"), ("v1_err_v3.json", "[[0,0]]"), ("v1_err_v4.json", "[[0,0,0]]"),
                         ("v1_err_v5.json", r#"{"views": 3}"#)] {
        let v = fixture(name, body);
        fails_with(&run(&[&"visibility", &cube, &"--views", &v, &"--scores", &s]), name);
    }
    fails_with(&run(&[&"visibility", &cube, &"--views", &dir().join("v1_err_nope.json")]), "not found");
    // --cone and --views together: clap's own conflict message, exit 2
    let v = fixture("v1_err_ok_views.json", "[[0,0,1]]");
    let o = run(&[&"visibility", &cube, &"--cone", &"z,60", &"--views", &v]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("cannot be used with"));
    // outputs: never the input, never the same file twice, right extensions, existing directories
    fails_with(&run(&[&"visibility", &cube, &"-o", &cube]), "is the input file");
    let dotted = dir().join(".").join("v1_err_cube.obj");
    fails_with(&run(&[&"visibility", &cube, &"--scores", &dotted]), "is the input file");
    let g = dir().join("v1_err_same.glb");
    fails_with(&run(&[&"visibility", &cube, &"--glb", &g, &"-o", &g]), "name the same file");
    fails_with(&run(&[&"visibility", &cube, &"--glb", &dir().join("v1_err_x.obj")]), ".glb");
    fails_with(&run(&[&"visibility", &cube, &"-o", &dir().join("v1_err_x.ply")]), "unsupported output extension");
    fails_with(&run(&[&"visibility", &cube, &"--scores", &dir().join("v1_err_nodir").join("s.json")]), "does not exist");
    fails_with(&run(&[&"visibility", &cube, &"--scores", &dir()]), "is a directory");
    assert!(!s.exists(), "an error run wrote {s:?}");
    assert!(!g.exists());
}

// ------------------------------------------------------------------------------------------------ FYM-V1b hardening

#[cfg(unix)]
#[test]
fn visibility_never_overwrites_the_input_through_links_or_aliases() {
    // S1: same_path compared canonical paths only: a hard link to the input passed as an output overwrote the input
    let d = dir().join("v1b_links");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("sub")).unwrap();
    let input = d.join("in.obj");
    std::fs::write(&input, CUBE).unwrap();
    let hard_obj = d.join("hard.obj");
    std::fs::hard_link(&input, &hard_obj).unwrap();
    let sym_obj = d.join("sym.obj");
    std::os::unix::fs::symlink(&input, &sym_obj).unwrap();
    // a .glb / .json name that is a hard link of the input (the input is read by content, not by extension)
    let (hard_glb, hard_json) = (d.join("hard.glb"), d.join("hard.json"));
    std::fs::hard_link(&input, &hard_glb).unwrap();
    std::fs::hard_link(&input, &hard_json).unwrap();
    let dotdot = d.join("sub").join("..").join("in.obj");
    let dotted = d.join(".").join("in.obj");
    for (flag, out) in [("-o", &hard_obj), ("-o", &sym_obj), ("-o", &dotdot), ("-o", &dotted), ("--glb", &hard_glb), ("--scores", &hard_json),
                        ("--scores", &sym_obj)] {
        fails_with(&run(&[&"visibility", &input, &flag, out]), "is the input file");
        assert_eq!(std::fs::read_to_string(&input).unwrap(), CUBE, "{flag} {out:?} changed the input");
    }
    // relative spellings, run from the input's directory
    for out in ["./in.obj", "sub/../in.obj", "hard.obj"] {
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).current_dir(&d).args(["visibility", "in.obj", "-o", out]).output().unwrap();
        fails_with(&o, "is the input file");
    }
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).current_dir(d.join("sub")).args(["visibility", "../in.obj", "-o", "../hard.obj"]).output().unwrap();
    fails_with(&o, "is the input file");
    assert_eq!(std::fs::read_to_string(&input).unwrap(), CUBE);
    // two outputs that are one file: hard-linked existing files and two spellings of a new one
    let (g1, g2) = (d.join("a.glb"), d.join("b.glb"));
    std::fs::write(&g1, b"x").unwrap();
    std::fs::hard_link(&g1, &g2).unwrap();
    fails_with(&run(&[&"visibility", &input, &"--glb", &g1, &"-o", &g2]), "name the same file");
    let n1 = d.join("new.glb");
    let n2 = d.join("sub").join("..").join("new.glb");
    fails_with(&run(&[&"visibility", &input, &"--glb", &n1, &"-o", &n2]), "name the same file");
    assert!(!n1.exists());
    assert_eq!(std::fs::read(&g1).unwrap(), b"x");
    // distinct files still work
    let j = vis_json(&[&input, &"--glb", &d.join("ok.glb"), &"-o", &d.join("ok.obj"), &"--scores", &d.join("ok.json")]);
    assert_eq!(j["faces"], 12);
}

#[test]
fn visibility_reports_the_eps_used() {
    // S3: the default eps is 1e-4 x the bbox diagonal (relative); an explicit --eps is absolute
    let p = fixture("v1b_eps_cic.obj", &cube_in_cube());
    let s = dir().join("v1b_eps_scores.json");
    let j = vis_json(&[&p, &"--scores", &s]);
    let diag = 3f64.sqrt();
    let e = j["params"]["eps"].as_f64().unwrap();
    assert!((e - 1e-4 * diag).abs() < 1e-15, "{}", j["params"]);
    assert_eq!(j["params"]["eps_relative"], true);
    let sc: serde_json::Value = serde_json::from_slice(&std::fs::read(&s).unwrap()).unwrap();
    assert_eq!(sc["params"]["eps"], j["params"]["eps"]);
    assert_eq!(sc["params"]["eps_relative"], true);
    let j = vis_json(&[&p, &"--eps", &"0.001"]);
    assert_eq!(j["params"]["eps"].as_f64(), Some(0.001));
    assert_eq!(j["params"]["eps_relative"], false);
    // a 1000x smaller copy reports the same hidden share (the absolute 2e-4 default jumped its shell gap)
    let small: String = cube_in_cube()
        .lines()
        .map(|l| if let Some(r) = l.strip_prefix("v ") {
            let c: Vec<f64> = r.split(' ').map(|x| x.parse().unwrap()).collect();
            format!("v {} {} {}\n", c[0] * 1e-3, c[1] * 1e-3, c[2] * 1e-3)
        } else {
            format!("{l}\n")
        })
        .collect();
    let q = fixture("v1b_eps_small.obj", &small);
    let j = vis_json(&[&q]);
    assert_eq!(j["hidden_share"]["hidden"][0]["faces"], 12);
}

#[test]
fn visibility_dirs_and_views_are_capped() {
    // S5: --dirs and the --views list are capped at 4096 with a one-line error naming the cap (and the file)
    let cube = fixture("v1b_cap_cube.obj", CUBE);
    fails_with(&run(&[&"visibility", &cube, &"--dirs", &"100000000"]), "at most 4096");
    fails_with(&run(&[&"visibility", &cube, &"--dirs", &"4098"]), "at most 4096");
    fails_with(&run(&[&"visibility", &cube, &"--dirs", &"4097", &"--cone", &"z,60"]), "at most 4096");
    let body = format!("[{}]", vec!["[0,0,1]"; 4097].join(","));
    let v = fixture("v1b_cap_views.json", &body);
    let o = run(&[&"visibility", &cube, &"--views", &v]);
    fails_with(&o, "v1b_cap_views.json");
    fails_with(&o, "4096");
    let j = vis_json(&[&cube, &"--dirs", &"4096"]);
    assert_eq!(j["directions"], 4096);
    // review nit: a negative --seed is a one-line error, not clap's multi-line "unexpected argument"
    fails_with(&run(&[&"visibility", &cube, &"--seed", &"-1"]), "--seed");
}

// ---- FYM-T20: non-UTF-8 paths, non-finite numerics, -o == input, IO errors name the path, T15e review ----

fn run_in(cwd: &Path, args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fymesher"));
    c.current_dir(cwd);
    for a in args {
        c.arg(a.as_ref());
    }
    c.output().unwrap()
}

/// `dir()/<prefix>\xff<suffix>`: a file name that is not valid UTF-8.
#[cfg(unix)]
fn non_utf8(prefix: &str, suffix: &str) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    let mut b = prefix.as_bytes().to_vec();
    b.push(0xff);
    b.extend_from_slice(suffix.as_bytes());
    dir().join(std::ffi::OsStr::from_bytes(&b))
}

/// Exit 0 or 2 (never a panic); on 2 the listed outputs must not exist; on 0 stdout is one JSON object.
fn no_panic(tag: &str, o: &Output, outputs: &[&Path]) -> Option<serde_json::Value> {
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(matches!(o.status.code(), Some(0) | Some(2)), "{tag}: exit {:?}: {err}", o.status.code());
    assert!(!err.contains("internal error") && !err.contains("panicked"), "{tag}: {err}");
    if o.status.code() == Some(2) {
        for p in outputs {
            assert!(!p.exists(), "{tag}: {p:?} written before the error");
        }
        None
    } else {
        Some(serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{tag}: stdout JSON: {e}")))
    }
}

#[cfg(unix)]
#[test]
fn non_utf8_paths_never_panic() {
    let bad = non_utf8("t20_bad", ".obj");
    std::fs::write(&bad, CUBE).unwrap();
    let lossy = bad.to_string_lossy().to_string();
    // info: exit 0, the JSON names the path lossily
    let v = no_panic("info", &run(&[&"info", &bad]), &[]).expect("info must succeed");
    assert_eq!(v["input"].as_str(), Some(lossy.as_str()));
    let dump = non_utf8("t20_dump", ".json");
    let _ = std::fs::remove_file(&dump);
    no_panic("features", &run(&[&"features", &bad, &"--dump", &dump]), &[&dump]).expect("features must succeed");
    let (co, cr) = (non_utf8("t20_clean", ".obj"), non_utf8("t20_clean_rep", ".json"));
    no_panic("clean", &run(&[&"clean", &bad, &"-o", &co, &"--report", &cr]), &[&co, &cr]).expect("clean must succeed");
    assert!(co.exists() && cr.exists());
    let dco = non_utf8("t20_dec", ".obj");
    no_panic("decimate", &run(&[&"decimate", &bad, &"-o", &dco, &"--target-faces", &"8", &"--allow-volume-loss"]), &[&dco]).expect("decimate must succeed");
    let ro = non_utf8("t20_rem", ".obj");
    let v = no_panic("remesh", &run(&[&"remesh", &bad, &"-o", &ro, &"--target-faces", &"50"]), &[&ro]).expect("remesh must succeed");
    assert_eq!(v["output"].as_str(), Some(ro.to_string_lossy().as_ref()));
    assert!(ro.exists());
    let qd = non_utf8("t20_qdir", "");
    let _ = std::fs::remove_dir_all(&qd);
    no_panic("quad", &run(&[&"quad", &bad, &"--out", &qd, &"--budgets", &"50"]), &[&qd]).expect("quad must succeed");
    let qd2 = non_utf8("t20_qdir2", "");
    let _ = std::fs::remove_dir_all(&qd2);
    no_panic("remesh quad", &run(&[&"remesh", &bad, &"-o", &qd2, &"--mode", &"quad", &"--target-faces", &"50"]), &[&qd2])
        .expect("remesh --mode quad must succeed");
    let fd = non_utf8("t20_fdir", "");
    let _ = std::fs::remove_dir_all(&fd);
    no_panic("field", &run(&[&"field", &bad, &"--out", &fd]), &[&fd]);
    let g = non_utf8("t20_guides", ".json");
    std::fs::write(&g, "{\"version\": 1}").unwrap();
    no_panic("validate-guides", &run(&[&"validate-guides", &g]), &[]).expect("validate-guides must succeed");
    let (qm, surf) = (qd.join("lod0_quads_v01.obj"), qd.join("work_v01.glb"));
    no_panic("guide-check", &run(&[&"guide-check", &qm, &"--guides", &g, &"--surface", &surf, &"--s0", &"0.2"]), &[]);
    no_panic("score", &run(&[&"score", &bad, &bad]), &[]).expect("score must succeed");
    no_panic("dist", &run(&[&"dist", &bad, &bad, &"--samples", &"200"]), &[]).expect("dist must succeed");
    no_panic("mirror-asym", &run(&[&"mirror-asym", &bad, &"--samples", &"200"]), &[]).expect("mirror-asym must succeed");
    // guide-check with a non-UTF-8 --guides and --report (+ --lod)
    let rep = non_utf8("t20t_qrep", ".json");
    std::fs::copy(qd.join("quad_report.json"), &rep).unwrap();
    no_panic("guide-check --report", &run(&[&"guide-check", &qm, &"--guides", &g, &"--surface", &surf, &"--s0", &"0.2", &"--report", &rep,
        &"--lod", &"0"]), &[]).expect("guide-check --report must succeed");
    // visibility: non-UTF-8 input, -o, --scores, --glb and --views (the outputs were written before the panic, T20t)
    let (vo, vs, vg, vv) = (non_utf8("t20t_vis", ".obj"), non_utf8("t20t_vis_s", ".json"), non_utf8("t20t_vis_g", ".glb"),
                            non_utf8("t20t_vis_v", ".json"));
    for f in [&vo, &vs, &vg] {
        let _ = std::fs::remove_file(f);
    }
    std::fs::write(&vv, "[[0, 0, 1], [1, 0, 0]]").unwrap();
    let v = no_panic("visibility", &run(&[&"visibility", &bad, &"-o", &vo, &"--scores", &vs, &"--glb", &vg]), &[&vo, &vs, &vg])
        .expect("visibility must succeed");
    assert_eq!(v["input"].as_str(), Some(lossy.as_str()));
    for (k, p) in [("output", &vo), ("scores", &vs), ("glb", &vg)] {
        assert_eq!(v[k].as_str(), Some(p.to_string_lossy().as_ref()), "{k}");
        assert!(p.exists(), "{k}");
    }
    let sc: serde_json::Value = serde_json::from_slice(&std::fs::read(&vs).unwrap()).unwrap();
    assert_eq!(sc["input"].as_str(), Some(lossy.as_str()));
    no_panic("visibility --views", &run(&[&"visibility", &bad, &"--views", &vv]), &[]).expect("visibility --views must succeed");
    // bench stores its paths as JSON strings: a non-UTF-8 config or --out is refused (exit 2), never a panic
    let bc = non_utf8("t20t_bench", ".json");
    std::fs::write(&bc, "{}").unwrap();
    let r = run(&[&"bench", &bc, &"--dry-run"]);
    fails_with(&r, "must be valid UTF-8");
    assert_eq!(r.status.code(), Some(2));
    let bo = non_utf8("t20t_bench_out", "");
    let r = run(&[&"bench", &dir().join("t20t_bench_cfg_missing.json"), &"--out", &bo]);
    fails_with(&r, "must be valid UTF-8");
    assert!(!bo.exists());
    // a non-UTF-8 name that does not exist: exit 2 with the lossy name in the message
    let missing = non_utf8("t20_missing", ".obj");
    fails_with(&run(&[&"info", &missing]), "not found");
    fails_with(&run(&[&"info", &missing]), "\u{FFFD}");
}

#[test]
fn non_finite_numeric_flags_rejected() {
    let cube = fixture("t20_nf_cube.obj", CUBE);
    let o = dir().join("t20_nf_o.obj");
    let q = dir().join("t20_nf_q");
    let g = fixture("t20_nf_guides.json", "{\"version\": 1}");
    let _ = std::fs::remove_file(&o);
    let cases: Vec<(Vec<&dyn AsRef<std::ffi::OsStr>>, &str)> = vec![
        (vec![&"info", &cube, &"--weld", &"inf"], "--weld must be finite"),
        (vec![&"info", &cube, &"--weld", &"nan"], "--weld must be finite"),
        (vec![&"info", &cube, &"--weld=-inf"], "--weld must be finite"),
        (vec![&"info", &cube, &"--weld", &"-inf"], "--weld must be finite"),
        (vec![&"score", &cube, &cube, &"--weld", &"NaN"], "--weld must be finite"),
        (vec![&"features", &cube, &"--angle=nan"], "--angle must be a finite number in 0..=180"),
        (vec![&"features", &cube, &"--angle", &"-5"], "--angle must be a finite number in 0..=180"),
        (vec![&"features", &cube, &"--angle", &"181"], "--angle must be a finite number in 0..=180"),
        (vec![&"features", &cube, &"--weld", &"inf"], "--weld must be finite"),
        (vec![&"field", &cube, &"--out", &q, &"--feature-angle", &"inf"], "--feature-angle must be a finite number in 0..=180"),
        (vec![&"field", &cube, &"--out", &q, &"--weld", &"nan"], "--weld must be finite"),
        (vec![&"field", &cube, &"--out", &q, &"--parallel-nms", &"inf"], "--parallel-nms must be finite"),
        (vec![&"decimate", &cube, &"-o", &o, &"--target-faces", &"6", &"--crease-deg", &"nan"], "--crease-deg must be a finite number in 0..=180"),
        (vec![&"decimate", &cube, &"-o", &o, &"--target-faces", &"6", &"--crease-weight", &"inf"], "--crease-weight must be finite"),
        (vec![&"remesh", &cube, &"-o", &o, &"--target-faces", &"50", &"--feature-angle", &"nan"], "--feature-angle must be a finite number in 0..=180"),
        (vec![&"remesh", &cube, &"-o", &o, &"--target-faces", &"50", &"--weld", &"inf"], "--weld must be finite"),
        (vec![&"remesh", &cube, &"-o", &o, &"--target-edge", &"inf"], "target-edge"),
        (vec![&"remesh", &cube, &"-o", &o, &"--target-rel", &"nan"], "target-rel"),
        (vec![&"guide-check", &cube, &"--guides", &g, &"--surface", &cube, &"--s0", &"nan"], "--s0"),
        // s0 is an edge length: <= 0 (also -0 and 1e-400, which parse to 0) is refused by the parser
        (vec![&"guide-check", &cube, &"--guides", &g, &"--surface", &cube, &"--s0", &"-5"], "for '--s0 <S0>'"),
        (vec![&"guide-check", &cube, &"--guides", &g, &"--surface", &cube, &"--s0=-5"], "must be a finite number > 0"),
        (vec![&"guide-check", &cube, &"--guides", &g, &"--surface", &cube, &"--s0", &"0"], "for '--s0 <S0>'"),
        (vec![&"guide-check", &cube, &"--guides", &g, &"--surface", &cube, &"--s0", &"-0"], "for '--s0 <S0>'"),
        (vec![&"guide-check", &cube, &"--guides", &g, &"--surface", &cube, &"--s0", &"1e-400"], "for '--s0 <S0>'"),
        (vec![&"mirror-asym", &cube, &"--offset", &"inf"], "--offset must be finite"),
    ];
    for (a, needle) in cases {
        let r = run(&a);
        fails_with(&r, needle);
        assert_eq!(r.status.code(), Some(2), "{needle}");
        assert!(!o.exists() && !q.exists(), "{needle}: output written");
    }
    // finite negative values in the space form reach the parser (no clap 'unexpected argument')
    let r = run(&[&"mirror-asym", &cube, &"--offset", &"-0.5", &"--samples", &"200"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    for a in ["0", "180", "35.5"] {
        let r = run(&[&"features", &cube, &"--angle", &a]);
        assert!(r.status.success(), "--angle {a}: {}", String::from_utf8_lossy(&r.stderr));
    }
}

#[test]
fn absurd_weld_collapse_is_the_error() {
    let cube = fixture("t20_w_cube.obj", CUBE);
    let o = dir().join("t20_w_o.obj");
    let _ = std::fs::remove_file(&o);
    let r = run(&[&"remesh", &cube, &"-o", &o, &"--weld", &"1e300", &"--target-faces", &"50"]);
    fails_with(&r, "--weld 1e300 collapsed the mesh to 0 faces");
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(!err.contains("exceeds the input face count") && !err.contains("target_edge"), "{err}");
    assert!(!o.exists());
    for sub in ["info", "features"] {
        fails_with(&run(&[&sub, &cube, &"--weld", &"1e300"]), "collapsed the mesh to 0 faces");
    }
}

#[test]
fn huge_coordinates() {
    // beyond the f32 range (no glTF / Blender scene can hold them): rejected with a clear message
    let huge = fixture("t20_huge.obj", "v 0 0 0\nv 1e308 0 0\nv 0 1e308 0\nf 1 2 3\n");
    fails_with(&run(&[&"info", &huge]), "f32 range");
    let o = dir().join("t20_huge_o.obj");
    let _ = std::fs::remove_file(&o);
    fails_with(&run(&[&"remesh", &huge, &"-o", &o, &"--target-faces", &"10"]), "f32 range");
    assert!(!o.exists());
    // large but inside f32: accepted, finite area and bbox
    let big = fixture("t20_big.obj", "v 0 0 0\nv 1e30 0 0\nv 0 1e30 0\nf 1 2 3\n");
    let r = run(&[&"info", &big]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert!(v["area"].as_f64().is_some_and(|a| a.is_finite() && a > 0.0), "{v}");
    assert!(v["bbox_diag"].as_f64().is_some_and(|a| a.is_finite() && a > 0.0), "{v}");
}

#[cfg(unix)]
#[test]
fn output_equal_to_input_refused() {
    let base = dir().join("t20_same");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let inp = base.join("x.obj");
    std::fs::write(&inp, CUBE).unwrap();
    std::os::unix::fs::symlink(&inp, base.join("link.obj")).unwrap();
    std::fs::hard_link(&inp, base.join("hard.obj")).unwrap();
    let needle = "output path is the input file";
    for out in ["x.obj", "./x.obj", "link.obj", "hard.obj", "../t20_same/x.obj"] {
        let cases: Vec<Vec<&dyn AsRef<std::ffi::OsStr>>> = vec![
            vec![&"decimate", &"x.obj", &"-o", &out, &"--target-faces", &"6"],
            vec![&"remesh", &"x.obj", &"-o", &out, &"--target-faces", &"50"],
            vec![&"clean", &"x.obj", &"-o", &out],
            vec![&"clean", &"x.obj", &"-o", &"c_out.obj", &"--report", &out],
            vec![&"features", &"x.obj", &"--dump", &out],
        ];
        for a in cases {
            let r = run_in(&base, &a);
            fails_with(&r, needle);
            assert_eq!(r.status.code(), Some(2));
            assert_eq!(std::fs::read_to_string(&inp).unwrap(), CUBE, "input changed (-o {out})");
            assert!(!base.join("c_out.obj").exists(), "clean wrote its mesh before refusing the report path");
        }
    }
    // quad: an input that sits in --out under a name the run writes
    let q = base.join("q");
    std::fs::create_dir_all(&q).unwrap();
    std::fs::write(q.join("lod0_quads_v01.obj"), CUBE).unwrap();
    let r = run(&[&"quad", &q.join("lod0_quads_v01.obj"), &"--out", &q, &"--budgets", &"50"]);
    fails_with(&r, needle);
    assert_eq!(std::fs::read_to_string(q.join("lod0_quads_v01.obj")).unwrap(), CUBE);
    assert!(!q.join("quad_report.json").exists());
    // different file with the same content: allowed
    std::fs::write(base.join("y.obj"), CUBE).unwrap();
    assert!(run_in(&base, &[&"decimate", &"x.obj", &"-o", &"y.obj", &"--target-faces", &"6", &"--allow-volume-loss"]).status.success());
}

#[cfg(unix)]
#[test]
fn io_errors_name_the_path() {
    let cube = fixture("t20_io_cube.obj", CUBE);
    let ro = dir().join("t20_readonly");
    let _ = std::fs::create_dir_all(&ro);
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
    let writable = std::fs::write(ro.join("probe"), "x").is_ok(); // root ignores the mode
    if !writable {
        for (a, p) in [
            (vec!["remesh", "-o", "r.obj", "--target-faces", "50"], ro.join("r.obj")),
            (vec!["decimate", "-o", "d.glb", "--target-faces", "6", "--allow-volume-loss"], ro.join("d.glb")),
            (vec!["clean", "-o", "c.obj"], ro.join("c.obj")),
        ] {
            let mut args: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&a[0], &cube, &a[1]];
            args.push(&p);
            for x in &a[3..] {
                args.push(x);
            }
            let r = run(&args);
            fails_with(&r, &format!("'{}'", p.display()));
            fails_with(&r, "Permission denied");
        }
        let qd = ro.join("q");
        fails_with(&run(&[&"quad", &cube, &"--out", &qd, &"--budgets", &"50"]), &format!("'{}'", qd.display()));
    }
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
    // missing file read without the exists pre-check (guide-check mesh)
    let g = fixture("t20_io_guides.json", "{\"version\": 1}");
    let missing = dir().join("t20_io_missing_quads.obj");
    fails_with(&run(&[&"guide-check", &missing, &"--guides", &g, &"--surface", &cube, &"--s0", &"0.2"]),
               &format!("'{}'", missing.display()));
    // quad --out under a file: the message names the directory it could not create
    let f = fixture("t20_io_afile", "keep me");
    let sub = f.join("sub");
    fails_with(&run(&[&"quad", &cube, &"--out", &sub, &"--budgets", &"50"]), &format!("'{}'", sub.display()));
}

#[test]
fn numeric_flag_followed_by_a_flag_names_it() {
    let soup = fixture("t20_s1_soup.obj", &cube_soup());
    let x = dir().join("t20_s1_x.obj");
    let _ = std::fs::remove_file(&x);
    let cases: Vec<(Vec<&dyn AsRef<std::ffi::OsStr>>, &str, &str)> = vec![
        (vec![&"remesh", &soup, &"--target-faces", &"100", &"--weld", &"-o", &x], "--weld", "-o"),
        (vec![&"info", &soup, &"--weld", &"-o", &x], "--weld", "-o"),
        (vec![&"features", &soup, &"--weld", &"--angle", &"30"], "--weld", "--angle"),
        (vec![&"features", &soup, &"--angle", &"--weld", &"0"], "--angle", "--weld"),
        (vec![&"remesh", &soup, &"--target-faces", &"--weld", &"-o", &x], "--target-faces", "--weld"),
    ];
    for (a, flag, next) in cases {
        let r = run(&a);
        fails_with(&r, flag);
        fails_with(&r, next);
        assert_eq!(r.status.code(), Some(2));
        assert!(!x.exists());
    }
}

#[cfg(unix)]
#[test]
fn quad_output_symlink_to_existing_dir_accepted() {
    let cube = fixture("t20_sl_cube.obj", CUBE);
    let real = dir().join("t20_sl_real");
    let link = dir().join("t20_sl_link");
    let _ = std::fs::remove_dir_all(&real);
    let _ = std::fs::remove_file(&link);
    std::fs::create_dir_all(&real).unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let r = run(&[&"quad", &cube, &"--out", &link, &"--budgets", &"50"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(real.join("quad_report.json").exists());
    let r = run(&[&"remesh", &cube, &"-o", &link, &"--mode", &"quad", &"--target-faces", &"50"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
fn remesh_mode_help_says_quad_layout_once() {
    let h = String::from_utf8_lossy(&run(&[&"remesh", &"--help"]).stdout).to_string();
    let b = flag_help(&h, "--mode");
    assert_eq!(b.matches("lod0_").count(), 1, "{b}");
    assert!(b.contains("one LOD") && b.contains("--target-faces"), "{b}");
}

// ---- FYM-T20r: refuse lists = what the run writes; s0 range; guide inputs and --report vs -o ----

fn icosphere() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj")
}

fn ok(tag: &str, o: &Output) {
    assert!(o.status.success(), "{tag}: rc {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
}

/// FYM-BH1: written but above its face budget: exit 4 and `budget_missed: true` on stdout.
fn over_budget(tag: &str, o: &Output) {
    assert_eq!(o.status.code(), Some(4), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
    let j: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(j["budget_missed"], true, "{tag}: {j}");
}

#[test]
fn field_reuses_its_work_glb_without_predecimate() {
    let fx = dir().join("t20r_fx");
    let _ = std::fs::remove_dir_all(&fx);
    ok("field --predecimate", &run(&[&"field", &icosphere(), &"-o", &fx, &"--predecimate", &"600"]));
    let work = fx.join("work.glb");
    let before = std::fs::read(&work).unwrap();
    // the API.md working-copy flow: without --predecimate field writes no work.glb, so its own input is not in the way
    ok("field fx/work.glb", &run(&[&"field", &work, &"-o", &fx, &"--weld=-1"]));
    assert_eq!(std::fs::read(&work).unwrap(), before, "work.glb changed");
    // with --predecimate the run writes work.glb: refused before anything is written
    std::fs::remove_file(fx.join("field_report.json")).unwrap();
    let r = run(&[&"field", &work, &"-o", &fx, &"--predecimate", &"600"]);
    fails_with(&r, "output path is the input file");
    assert_eq!(r.status.code(), Some(2));
    assert_eq!(std::fs::read(&work).unwrap(), before, "work.glb changed");
    assert!(!fx.join("field_report.json").exists(), "field wrote before refusing");
}

#[test]
fn quad_route_a_input_under_raw_accepted() {
    let qr = dir().join("t20r_qr");
    let _ = std::fs::remove_dir_all(&qr);
    std::fs::create_dir_all(qr.join("raw")).unwrap();
    let inp = qr.join("raw").join("lod0_quads_v01.obj");
    std::fs::write(&inp, CUBE).unwrap();
    // route A never writes <out>/raw/
    ok("quad route-a", &run(&[&"quad", &inp, &"--out", &qr, &"--budgets", &"50"]));
    ok("remesh --mode quad", &run(&[&"remesh", &inp, &"-o", &qr, &"--mode", &"quad", &"--target-faces", &"50"]));
    assert_eq!(std::fs::read_to_string(&inp).unwrap(), CUBE);
    assert!(qr.join("quad_report.json").exists() && !qr.join("raw").join("quad_report.json").exists());
    // route B without --work does write raw/: refused there (route B is in the default build)
    if cfg!(feature = "route-b") {
        fails_with(&run(&[&"quad", &inp, &"--out", &qr, &"--budgets", &"50", &"--backend", &"route-b"]), "output path is the input file");
        assert_eq!(std::fs::read_to_string(&inp).unwrap(), CUBE);
    }
}

#[test]
fn guide_inputs_are_never_overwritten() {
    let base = dir().join("t20r_guides");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("fd")).unwrap();
    let cube = fixture("t20r_g_cube.obj", CUBE);
    let gtxt = "{\"version\": 1}";
    let needle = "output path is the input file";
    // features: --dump == --guides
    let g = base.join("g.json");
    std::fs::write(&g, gtxt).unwrap();
    fails_with(&run(&[&"features", &cube, &"--guides", &g, &"--dump", &g]), needle);
    assert_eq!(std::fs::read_to_string(&g).unwrap(), gtxt);
    // field: --guides is a file the run writes into --out
    let fg = base.join("fd").join("features.json");
    std::fs::write(&fg, gtxt).unwrap();
    let r = run(&[&"field", &icosphere(), &"-o", &base.join("fd"), &"--guides", &fg]);
    fails_with(&r, needle);
    assert_eq!(std::fs::read_to_string(&fg).unwrap(), gtxt);
    assert!(!base.join("fd").join("field_report.json").exists());
    // remesh (tri): -o == --guides
    let go = base.join("g.obj");
    std::fs::write(&go, gtxt).unwrap();
    fails_with(&run(&[&"remesh", &cube, &"-o", &go, &"--guides", &go, &"--target-faces", &"50"]), needle);
    assert_eq!(std::fs::read_to_string(&go).unwrap(), gtxt);
}

#[test]
fn clean_report_equal_to_output_refused() {
    let base = dir().join("t20r_clean");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("sub")).unwrap();
    std::fs::write(base.join("x.obj"), CUBE).unwrap();
    // neither exists yet, then an existing -o file: always refused, nothing written
    for rep in ["c.obj", "./c.obj", "sub/../c.obj"] {
        let r = run_in(&base, &[&"clean", &"x.obj", &"-o", &"c.obj", &"--report", &rep]);
        fails_with(&r, "--report");
        fails_with(&r, "-o");
        assert_eq!(r.status.code(), Some(2));
        assert!(!base.join("c.obj").exists(), "clean wrote with --report {rep}");
    }
    std::fs::write(base.join("c.obj"), "keep").unwrap();
    fails_with(&run_in(&base, &[&"clean", &"x.obj", &"-o", &"c.obj", &"--report", &"c.obj"]), "--report");
    assert_eq!(std::fs::read_to_string(base.join("c.obj")).unwrap(), "keep");
    ok("clean distinct report", &run_in(&base, &[&"clean", &"x.obj", &"-o", &"c.obj", &"--report", &"c.json"]));
}

#[test]
fn guide_check_s0_out_of_range_is_an_error() {
    let q = dir().join("t20r_s0q");
    let _ = std::fs::remove_dir_all(&q);
    ok("quad", &run(&[&"quad", &icosphere(), &"--out", &q, &"--budgets", &"300"]));
    let g = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/guides/barrel_v01.json");
    let (m, s) = (q.join("lod0_quads_v01.obj"), q.join("work_v01.glb"));
    // 1e300 panicked (index out of bounds); 1e-7 aborted on a 3.4 GB allocation. 1e7 is just above the upper bound
    // (diag 3.46 x 1e6); the values below the lower bound stay just under it (3.46e-4) so a run without the check
    // costs seconds, not gigabytes.
    for s0 in ["1e300", "1e7", "3.4e-4", "1.7e-4"] {
        let r = run(&[&"guide-check", &m, &"--guides", &g, &"--surface", &s, &"--s0", &s0]);
        fails_with(&r, &format!("--s0 {s0}"));
        assert_eq!(r.status.code(), Some(2), "--s0 {s0}");
        assert_eq!(String::from_utf8_lossy(&r.stderr).lines().count(), 1, "--s0 {s0}: one stderr line");
    }
    // the documented value still works
    ok("guide-check --s0 0.02", &run(&[&"guide-check", &m, &"--guides", &g, &"--surface", &s, &"--s0", &"0.02"]));
}

#[test]
fn malformed_number_is_not_called_a_flag() {
    let cube = fixture("t20r_n1_cube.obj", CUBE);
    for v in ["-1,5", "-.5x", "-1e"] {
        let r = run(&[&"info", &cube, &"--weld", &v]);
        fails_with(&r, &format!("--weld expects a number, got '{v}'"));
        assert!(!String::from_utf8_lossy(&r.stderr).contains("got the flag"), "{v}");
    }
    // flag-looking tokens are still named as flags
    for v in ["-o", "-x.obj", "--angle"] {
        fails_with(&run(&[&"features", &cube, &"--weld", &v, &"x"]), &format!("got the flag '{v}'"));
    }
}

// ---- FYM-T20s: guide-check accepts a quad run's own s0; dangling-symlink --report; outputs never an ignored input ----

/// examples/guides/make_cylinder.py (radius 0.3, z in [-0.5, 0.5], 48 x 24): the mesh barrel_v01.json fits.
fn cylinder() -> String {
    let (n, m, r) = (48usize, 24usize, 0.3f64);
    let mut s = String::new();
    for j in 0..=m {
        let z = -0.5 + j as f64 / m as f64;
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            s.push_str(&format!("v {} {} {}\n", r * a.cos(), r * a.sin(), z));
        }
    }
    s.push_str("v 0 0 -0.5\nv 0 0 0.5\n");
    let (bot, top) = ((m + 1) * n + 1, (m + 1) * n + 2); // 1-based
    for j in 0..m {
        for i in 0..n {
            let (a, b) = (j * n + i + 1, j * n + (i + 1) % n + 1);
            s.push_str(&format!("f {a} {b} {}\nf {a} {} {}\n", b + n, b + n, a + n));
        }
    }
    for i in 0..n {
        let i2 = (i + 1) % n;
        s.push_str(&format!("f {bot} {} {}\nf {top} {} {}\n", i2 + 1, i + 1, m * n + i + 1, m * n + i2 + 1));
    }
    s
}

/// A pleated cylinder (radius 0.3 / 0.1 alternating, z in [-0.5, 0.5], 96 x 24): the barrel's bounding box with several
/// times its area, so that a budget with a non-empty LOD0 still has an s0 above the bbox diagonal.
fn pleated_cylinder() -> String {
    let (n, m) = (96usize, 24usize);
    let mut s = String::new();
    for j in 0..=m {
        let z = -0.5 + j as f64 / m as f64;
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            let r = if i % 2 == 0 { 0.3 } else { 0.1 };
            s.push_str(&format!("v {} {} {}\n", r * a.cos(), r * a.sin(), z));
        }
    }
    s.push_str("v 0 0 -0.5\nv 0 0 0.5\n");
    let (bot, top) = ((m + 1) * n + 1, (m + 1) * n + 2); // 1-based
    for j in 0..m {
        for i in 0..n {
            let (a, b) = (j * n + i + 1, j * n + (i + 1) % n + 1);
            s.push_str(&format!("f {a} {b} {}\nf {a} {} {}\n", b + n, b + n, a + n));
        }
    }
    for i in 0..n {
        let i2 = (i + 1) % n;
        s.push_str(&format!("f {bot} {} {}\nf {top} {} {}\n", i2 + 1, i + 1, m * n + i + 1, m * n + i2 + 1));
    }
    s
}

#[test]
fn guide_check_accepts_the_s0_of_a_tiny_budget_quad_run() {
    let cyl = fixture("t20s_pleated.obj", &pleated_cylinder());
    let g = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/guides/barrel_v01.json");
    let q = dir().join("t20s_qb1");
    let _ = std::fs::remove_dir_all(&q);
    ok("quad --budgets 12 --guides", &run(&[&"quad", &cyl, &"--out", &q, &"--budgets", &"12", &"--guides", &g]));
    let rep = q.join("quad_report.json");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&rep).unwrap()).unwrap();
    let s0 = v["report"]["guides"]["s0"].as_f64().unwrap();
    let diag = (0.6f64 * 0.6 + 0.6 * 0.6 + 1.0).sqrt();
    assert!(s0 > diag, "the case needs an s0 above the bbox diagonal: s0 {s0}, diag {diag}");
    // the documented recipe (docs/STATUS.md, API.md): guide-check with the run's own s0, on LOD0 itself
    let (m, surf, s0s) = (q.join("lod0_quads_v01.obj"), q.join("work_v01.glb"), format!("{s0}"));
    let faces = std::fs::read_to_string(&m).unwrap().lines().filter(|l| l.starts_with("f ")).count();
    assert!(faces > 0, "LOD0 has no faces");
    ok("guide-check run s0", &run(&[&"guide-check", &m, &"--guides", &g, &"--surface", &surf, &"--s0", &s0s]));
    let o = run(&[&"guide-check", &m, &"--guides", &g, &"--surface", &surf, &"--s0", &s0s, &"--report", &rep, &"--lod", &"0"]);
    ok("guide-check run s0 --report --lod 0", &o);
}

#[test]
fn dart_feature_stroke_is_still_imprinted() {
    // AGY-FIX243b (review GLM-FIX243-imprint-cornersr-check finding 1): a closed thin dart loop with two sharp
    // corners (143/37/143/37 deg) must remain imprinted (main: imprint_extract verts=18, guide-check lod0 exists=true
    // verts=11 near=14; here corners sit at dist 0.0 so the extracted cycle is 16 verts and guide-check lod0 still
    // reaches exists=true verts=11) instead of being lost when general anchors near the corners are filtered out.
    let cyl = fixture("fix243b_cyl.obj", &cylinder());
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/guides/barrel_v01.json");
    let mut g: serde_json::Value = serde_json::from_slice(&std::fs::read(&src).unwrap()).unwrap();
    g.as_object_mut().unwrap().remove("symmetry");
    for s in g["strokes"].as_array_mut().unwrap() {
        if s["id"] == "s_rim_top" {
            s["points"] = serde_json::json!([[0.3, 0.0, 0.5], [0.0, 0.1, 0.5], [-0.3, 0.0, 0.5], [0.0, -0.1, 0.5]]);
        }
    }
    let dart = fixture("fix243b_dart_nosym.json", &serde_json::to_string_pretty(&g).unwrap());
    let q = dir().join("fix243b_dart_q");
    let _ = std::fs::remove_dir_all(&q);
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .env("RAYON_NUM_THREADS", "1")
        .args(["quad"])
        .arg(&cyl)
        .args(["-o"])
        .arg(&q)
        .args(["--budgets", "800,300", "--guides"])
        .arg(&dart)
        .output()
        .unwrap();
    ok("quad dart nosym", &o);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(q.join("quad_report.json")).unwrap()).unwrap();
    let imp = v["report"]["guides"]["imprint_extract"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["id"] == "s_rim_top")
        .expect("s_rim_top in imprint_extract");
    assert_eq!(imp["found"], true, "imprint_extract lost s_rim_top: {imp}");
    assert!(imp["verts"].as_u64().unwrap() >= 16, "imprint_extract verts too low: {imp}");
    let s0s = format!("{}", v["report"]["guides"]["s0"].as_f64().unwrap());
    let lod0 = q.join("lod0_quads_v01.obj");
    let gc = run(&[&"guide-check", &lod0, &"--guides", &dart, &"--surface", &q.join("work_v01.glb"), &"--s0", &s0s]);
    ok("guide-check dart lod0", &gc);
    let gcv: serde_json::Value = serde_json::from_slice(&gc.stdout).unwrap();
    let fc = gcv["check"]["feature_strokes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["id"] == "s_rim_top")
        .expect("s_rim_top in feature_strokes");
    assert_eq!(fc["exists"], true, "guide-check lod0 lost s_rim_top: {fc}");
    assert!(fc["verts"].as_u64().unwrap() >= 11, "guide-check lod0 verts too low: {fc}");
    // Both sharp corners (143 deg) stay placed at distance 0 on lod0 (not rolled back).
    let verts: Vec<[f64; 3]> = std::fs::read_to_string(&lod0)
        .unwrap()
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            if it.next()? != "v" { return None; }
            Some([it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?])
        })
        .collect();
    for c in [[0.3, 0.0, 0.5], [-0.3, 0.0, 0.5]] {
        let d = verts.iter().map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()).fold(f64::INFINITY, f64::min);
        assert!(d < 1e-6, "sharp corner {c:?} missing on lod0: nearest vertex dist {d}");
    }
}

#[cfg(unix)]
#[test]
fn clean_report_dangling_symlink_to_output_refused() {
    let base = dir().join("t20s_dangling");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("sub")).unwrap();
    std::fs::write(base.join("x.obj"), CUBE).unwrap();
    // dl.json -> c.obj (relative), abs.json -> <base>/c.obj, sub/up.json -> ../c.obj, chain.json -> dl.json: all dangling
    std::os::unix::fs::symlink("c.obj", base.join("dl.json")).unwrap();
    std::os::unix::fs::symlink(base.join("c.obj"), base.join("abs.json")).unwrap();
    std::os::unix::fs::symlink("../c.obj", base.join("sub").join("up.json")).unwrap();
    std::os::unix::fs::symlink("dl.json", base.join("chain.json")).unwrap();
    for rep in ["dl.json", "abs.json", "sub/up.json", "chain.json"] {
        let r = run_in(&base, &[&"clean", &"x.obj", &"-o", &"c.obj", &"--report", &rep]);
        fails_with(&r, "--report");
        assert_eq!(r.status.code(), Some(2), "--report {rep}");
        assert!(!base.join("c.obj").exists(), "clean wrote with --report {rep}");
    }
    // FYM-T38v lead decision (a): a dangling symlink as an output path is refused too (nothing written)
    std::os::unix::fs::symlink("r.json", base.join("other.json")).unwrap();
    let r = run_in(&base, &[&"clean", &"x.obj", &"-o", &"c.obj", &"--report", &"other.json"]);
    fails_with(&r, "refusing to follow symlink");
    assert_eq!(r.status.code(), Some(2));
    assert!(!base.join("r.json").exists(), "dangling --report target was created");
    assert!(!base.join("c.obj").exists(), "clean wrote -o when --report was a dangling symlink");
}

#[test]
fn remesh_route_b_never_overwrites_its_unused_guides() {
    if !cfg!(feature = "route-b") {
        return;
    }
    let q = dir().join("t20s_rb");
    let _ = std::fs::remove_dir_all(&q);
    std::fs::create_dir_all(&q).unwrap();
    let gtxt = "{\"version\": 1}";
    let g = q.join("quad_report.json");
    std::fs::write(&g, gtxt).unwrap();
    let r = run(&[&"remesh", &icosphere(), &"-o", &q, &"--mode", &"quad", &"--target-faces", &"300", &"--backend", &"route-b",
                  &"--guides", &g]);
    fails_with(&r, "output path is the input file");
    assert_eq!(r.status.code(), Some(2));
    assert_eq!(std::fs::read_to_string(&g).unwrap(), gtxt);
}

/// guide-check reads its quads OBJ itself (polygons): every face index is checked like the core loader (tobj) does.
#[test]
fn guide_check_bad_obj_face_indices_are_errors() {
    let g = fixture("t20t_fi_guides.json", "{\"version\": 1}");
    let surf = fixture("t20t_fi_surf.obj", CUBE);
    let tri = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
    let cases = [
        ("range", format!("{tri}f 1 2 9\n"), "line 4: face index 9 is out of range 1..=3"),
        ("zero", format!("{tri}f 0 1 2\n"), "line 4: face index 0 is invalid"),
        ("relative", format!("{tri}f 1 -4 2\n"), "line 4: face index -4 is out of range (3 vertices before this line)"),
        ("relative_early", format!("v 0 0 0\nf 1 -1 -2\n{tri}"), "line 2: face index -2 is out of range (1 vertices before this line)"),
        ("noverts", "f 1 2 3\n".to_string(), "line 1: face index 1 is out of range 1..=0"),
        ("u32", format!("{tri}f 1 2 4294967296\n"), "line 4: face index 4294967296 is out of range"),
        ("u32p1", format!("{tri}f 1 2 4294967297\n"), "line 4: face index 4294967297 is out of range"),
        ("i64", format!("{tri}f 1 2 99999999999999999999\n"), "line 4: face index '99999999999999999999' is not an integer"),
        ("i64min", format!("{tri}f 1 2 -9223372036854775808\n"), "line 4: face index -9223372036854775808 is out of range (3 vertices before this line)"),
        ("i64max", format!("{tri}f 1 2 9223372036854775807\n"), "line 4: face index 9223372036854775807 is out of range"),
        ("two", format!("{tri}f 1 2\n"), "line 4: a face needs at least 3 vertices, got 2"),
        ("garbage", format!("{tri}f 1 2 x/1\n"), "line 4: face index 'x' is not an integer"),
    ];
    for (tag, body, needle) in cases {
        let m = fixture(&format!("t20t_fi_{tag}.obj"), &body);
        let r = run(&[&"guide-check", &m, &"--guides", &g, &"--surface", &surf, &"--s0", &"0.2"]);
        fails_with(&r, needle);
        fails_with(&r, &format!("'{}'", m.display()));
        assert_eq!(r.status.code(), Some(2), "{tag}");
        assert_eq!(String::from_utf8_lossy(&r.stderr).lines().count(), 1, "{tag}: one stderr line");
    }
    // relative indices (-1 = the last vertex so far) and forward references load like the core loader:
    // the same check as the absolute form
    let check = |body: &str, tag: &str| -> serde_json::Value {
        let m = fixture(&format!("t20t_fi_ok_{tag}.obj"), body);
        let r = run(&[&"guide-check", &m, &"--guides", &g, &"--surface", &surf, &"--s0", &"0.2"]);
        ok(tag, &r);
        let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        v["check"].clone()
    };
    let tri = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
    assert_eq!(check(&format!("{tri}f 1 -1 2\n"), "rel1"), check(&format!("{tri}f 1 3 2\n"), "abs1"));
    let abs = check(CUBE, "abs");
    let rel: String = CUBE.lines().map(|l| match l.strip_prefix("f ") {
        Some(f) => format!("f {}\n", f.split(' ').map(|i| (i.parse::<i64>().unwrap() - 9).to_string()).collect::<Vec<_>>().join(" ")),
        None => format!("{l}\n"),
    }).collect();
    assert_eq!(check(&rel, "rel"), abs);
    let fwd: String = CUBE.lines().filter(|l| l.starts_with("f ")).chain(CUBE.lines().filter(|l| l.starts_with("v ")))
        .map(|l| format!("{l}\n")).collect();
    assert_eq!(check(&fwd, "fwd"), abs);
}

#[test]
fn guide_check_empty_mesh_is_refused_and_lod_needs_a_report() {
    let g = fixture("t20t_e_guides.json", "{\"version\": 1}");
    let surf = fixture("t20t_e_surf.obj", CUBE);
    let base: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"--guides", &g, &"--surface", &surf, &"--s0", &"0.2"];
    // FYM-FIX342: these were rc 0 with a warning (for the empty LOD a tiny quad budget wrote; `quad` refuses to write
    // one since FYM-FIX302, with guides too since FYM-FIX344), and the JSON said every exact loop exists
    for (tag, body) in [("empty", ""), ("vonly", "v 0 0 0\nv 1 0 0\nv 0 1 0\n")] {
        let m = fixture(&format!("t20t_e_{tag}.obj"), body);
        let mut a: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"guide-check", &m];
        a.extend(base.iter().copied());
        let r = run(&a);
        fails_with(&r, &format!("'{}' has no ", m.display()));
        assert_eq!(r.status.code(), Some(2), "{tag}");
        assert!(!String::from_utf8_lossy(&r.stdout).contains("exact_loops_all_exist"), "{tag}");
    }
    let cube = fixture("t20t_e_cube.obj", CUBE);
    let mut a: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"guide-check", &cube];
    a.extend(base.iter().copied());
    a.extend([&"--lod" as &dyn AsRef<std::ffi::OsStr>, &"7"]);
    let r = run(&a);
    fails_with(&r, "--lod 7 needs --report");
    assert_eq!(r.status.code(), Some(2));
    let rep = fixture("t20t_e_rep.json", r#"{"report": {"lods": [{"guides": {"released": []}}, {"guides": {"released": []}}]}}"#);
    for (k, want) in [("1", None), ("2", Some("--lod 2: --report")), ("99", Some("has 2 LODs"))] {
        let mut a: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"guide-check", &cube];
        a.extend(base.iter().copied());
        a.extend([&"--report" as &dyn AsRef<std::ffi::OsStr>, &rep, &"--lod", &k]);
        let r = run(&a);
        match want {
            None => ok(k, &r),
            Some(n) => {
                fails_with(&r, n);
                assert_eq!(r.status.code(), Some(2), "--lod {k}");
            }
        }
    }
}

/// An output that names a missing input is a missing input (`not found`), not an overwrite refusal, in every command.
#[test]
fn missing_input_named_as_output_is_not_found() {
    let base = dir().join("t20t_miss");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let cases: Vec<Vec<&dyn AsRef<std::ffi::OsStr>>> = vec![
        vec![&"decimate", &"m.obj", &"-o", &"m.obj", &"--target-faces", &"6"],
        vec![&"remesh", &"m.obj", &"-o", &"./m.obj", &"--target-faces", &"50"],
        vec![&"clean", &"m.obj", &"-o", &"m.obj"],
        vec![&"features", &"m.obj", &"--dump", &"m.obj"],
        vec![&"visibility", &"m.obj", &"-o", &"m.obj"],
        vec![&"visibility", &"m.obj", &"--scores", &"m.obj"],
        vec![&"visibility", &"m.obj", &"--glb", &"m.glb"],
        vec![&"visibility", &"m.glb", &"--glb", &"./m.glb"],
    ];
    for a in cases {
        let r = run_in(&base, &a);
        fails_with(&r, "not found");
        assert_eq!(r.status.code(), Some(2), "{:?}", a.iter().map(|x| x.as_ref().to_string_lossy().to_string()).collect::<Vec<_>>());
        assert!(!base.join("m.obj").exists() && !base.join("m.glb").exists());
    }
}

/// Two files on different devices may share an inode number: not the same file, so not refused (dev + inode, not
/// the inode alone). Two tmpfs mounts count inodes up from a small number each, so the lower one is advanced until
/// both match ($TMPDIR is a disk file system whose inode numbers no tmpfs reaches).
#[cfg(unix)]
#[test]
fn same_inode_on_another_device_is_not_refused() {
    use std::os::unix::fs::MetadataExt;
    let uid = std::fs::metadata("/proc/self").map(|m| m.uid()).unwrap_or(0);
    let run_dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("/run/user/{uid}")));
    let roots = [PathBuf::from("/dev/shm"), run_dir];
    let tag = format!("fym_t20t_ino_{}", std::process::id());
    let usable = roots.iter().all(|r| std::fs::write(r.join(&tag), "").is_ok());
    let devs: Vec<u64> = roots.iter().filter_map(|r| std::fs::metadata(r.join(&tag)).ok().map(|m| m.dev())).collect();
    for r in &roots {
        let _ = std::fs::remove_file(r.join(&tag));
    }
    if !usable || devs.len() != 2 || devs[0] == devs[1] {
        eprintln!("SKIP same_inode_on_another_device_is_not_refused: needs /dev/shm and {:?} writable on two devices", roots[1]);
        return;
    }
    // a: the input (a mesh), b: the output; advance whichever has the lower inode number before each command
    // (`io::atomic_write` replaces `b` via sibling temp + rename so a cancelled run never leaves a half-written
    // pre-existing file; re-matching before each run ensures every subcommand is tested at equal inode numbers).
    let (a, b) = (roots[0].join(format!("{tag}_in.obj")), roots[1].join(format!("{tag}_out.obj")));
    std::fs::write(&a, CUBE).unwrap();
    std::fs::write(&b, "").unwrap();
    let ino = |p: &Path| std::fs::metadata(p).unwrap().ino();
    let align_inodes = || -> bool {
        for _ in 0..200_000 {
            let (ia, ib) = (ino(&a), ino(&b));
            if ia == ib {
                return true;
            }
            let (p, keep) = if ia < ib { (&a, std::fs::read(&a).unwrap()) } else { (&b, std::fs::read(&b).unwrap()) };
            std::fs::remove_file(p).unwrap();
            std::fs::write(p, keep).unwrap();
        }
        false
    };
    let cmds: [&[&dyn AsRef<std::ffi::OsStr>]; 3] = [
        &[&"clean", &a, &"-o", &b],
        &[&"decimate", &a, &"-o", &b, &"--target-faces", &"6", &"--allow-volume-loss"],
        &[&"visibility", &a, &"-o", &b],
    ];
    for (i, cmd) in cmds.iter().enumerate() {
        if !align_inodes() {
            let _ = (std::fs::remove_file(&a), std::fs::remove_file(&b));
            eprintln!("SKIP same_inode_on_another_device_is_not_refused: no inode match within 200000 files");
            return;
        }
        assert_ne!(std::fs::metadata(&a).unwrap().dev(), std::fs::metadata(&b).unwrap().dev());
        assert_eq!(ino(&a), ino(&b));
        let r = run(cmd);
        ok(&format!("same inode, other device #{i}"), &r);
    }
    let _ = (std::fs::remove_file(&a), std::fs::remove_file(&b));
}

/// FYM-T18s: GLB bytes for a one-triangle glTF (3 f32 VEC3 positions + 3 u32 indices), JSON edited by `f`.
fn tri_glb(f: &dyn Fn(&mut serde_json::Value)) -> Vec<u8> {
    let mut bin = Vec::new();
    for x in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&x.to_le_bytes());
    }
    for i in [0u32, 1, 2] {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    bin.extend_from_slice(&[1, 0, 0, 0]); // sparse index [1] at 48 (used by the view-less sparse case)
    bin.extend_from_slice(&[0; 12]); // sparse value at 52
    let mut js = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 12},
                        {"buffer": 0, "byteOffset": 48, "byteLength": 4}, {"buffer": 0, "byteOffset": 52, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                      {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}]
    });
    f(&mut js);
    let mut j = serde_json::to_vec(&js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + 8 + j.len() + 8 + bin.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&j);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

#[test]
fn hostile_gltf_files_exit_2_with_one_line() {
    // one representative per class that crashed (101 / 134) or loaded garbage (0) before T18s; the full table is
    // crates/fymesher-core/tests/io_malformed.rs::hostile_cases
    use serde_json::json;
    let viewless = |count: u64| {
        move |j: &mut serde_json::Value| {
            j["accessors"].as_array_mut().unwrap().push(json!({"componentType": 5126, "count": count, "type": "VEC3",
                "min": [0, 0, 0], "max": [1, 1, 0],
                "sparse": {"count": 1, "indices": {"bufferView": 2, "componentType": 5121}, "values": {"bufferView": 3}}}));
            j["meshes"][0]["primitives"][0] = json!({"attributes": {"POSITION": 2}});
        }
    };
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        ("sparse_nobase_2p40", tri_glb(&viewless(1 << 40)), "has no bufferView and count 1099511627776"),
        ("sparse_nobase_u64max", tri_glb(&viewless(u64::MAX)), "has no bufferView and count"),
        ("idx_float", tri_glb(&|j| j["accessors"][1]["componentType"] = json!(5126)), "index accessor 1 is FLOAT SCALAR"),
        ("idx_vec3", tri_glb(&|j| j["accessors"][1]["type"] = json!("VEC3")), "index accessor 1 is UNSIGNED_INT VEC3"),
        ("pos_u16", tri_glb(&|j| j["accessors"][0]["componentType"] = json!(5123)), "POSITION accessor 0 is UNSIGNED_SHORT VEC3"),
        ("pos_acc_oor", tri_glb(&|j| j["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = json!(99)), "names accessor 99"),
        ("node_cycle", tri_glb(&|j| j["nodes"] = json!([{"mesh": 0, "children": [0]}])), "child of node 0"),
        ("stride_8", tri_glb(&|j| j["bufferViews"][0]["byteStride"] = json!(8)), "byteStride 8 < element size 12"),
        ("strip", tri_glb(&|j| j["meshes"][0]["primitives"][0]["mode"] = json!(5)), "mode TRIANGLE_STRIP"),
        ("uri_dev_zero", tri_glb(&|j| j["buffers"][0]["uri"] = json!("file:///dev/zero")), "buffer 0 uri 'file:///dev/zero' refused: scheme"),
        // FYM-T25: buffer URIs stay inside the glTF file's directory
        ("uri_abs", tri_glb(&|j| j["buffers"][0]["uri"] = json!("/etc/passwd")), "buffer 0 uri '/etc/passwd' refused: absolute path"),
        ("uri_dotdot_pct", tri_glb(&|j| j["buffers"][0]["uri"] = json!("%2e%2e/x.bin")), "buffer 0 uri '%2e%2e/x.bin' refused: '..' component"),
        ("glb_len_lie", {
            let mut v = tri_glb(&|_| {});
            v[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
            v
        }, "GLB header length 4294967295"),
    ];
    for (name, bytes, want) in cases {
        let p = dir().join(format!("hostile_{name}.glb"));
        std::fs::write(&p, bytes).unwrap();
        let o = run(&[&"info", &p]);
        fails_with(&o, want);
        assert_eq!(o.status.code(), Some(2), "{name}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(String::from_utf8_lossy(&o.stderr).contains(&format!("hostile_{name}.glb")), "{name}: names the file");
    }
    // the base fixture itself is valid
    let p = dir().join("hostile_base_ok.glb");
    std::fs::write(&p, tri_glb(&|_| {})).unwrap();
    assert!(run(&[&"info", &p]).status.success());
}

/// FYM-T18t MUST-1: scene-root amplification. Each file is ~0.2-3 MB and makes a naive loader hold millions of mesh
/// instances; under a 2 GB address-space limit every one must exit 2 with one line (T18s aborted, exit 134).
/// Needs `timeout` (coreutils) and `prlimit` (util-linux), as on the CI runner.
#[test]
fn gltf_scene_amplification_exits_2_under_memory_limit() {
    use serde_json::json;
    // node 0 has `kids` children, each instancing mesh 0 (`mode` 0 = POINTS, None = the triangle)
    let amp = |kids: u32, mode: Option<u32>, scenes: serde_json::Value, default_scene: bool| {
        tri_glb(&move |j| {
            if let Some(m) = mode {
                j["meshes"][0]["primitives"][0]["mode"] = json!(m);
            }
            let mut nodes = vec![json!({"children": (1..=kids).collect::<Vec<u32>>()})];
            nodes.extend((0..kids).map(|_| json!({"mesh": 0})));
            j["nodes"] = serde_json::Value::Array(nodes);
            j["scenes"] = scenes.clone();
            if !default_scene {
                j.as_object_mut().unwrap().remove("scene");
            }
        })
    };
    let one_scene = |reps: usize| json!([{"nodes": vec![0; reps]}]);
    let many_scenes = |n: usize| serde_json::Value::Array((0..n).map(|_| json!({"nodes": [0]})).collect());
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        // duplicate roots in one scene: Err before any walk work (spec: uniqueItems)
        ("amp_points_root_x65k_255", amp(255, Some(0), one_scene(1 << 16), true), "lists node 0 more than once"),
        ("amp_points_root_x1M", amp(15, Some(0), one_scene(1 << 20), true), "lists node 0 more than once"),
        ("amp_tris_root_x1M", amp(15, None, one_scene(1 << 20), true), "lists node 0 more than once"),
        // valid sharing: 65536 scenes (all walked) list the same root; 16.7 M visits. POINTS: nothing is kept per
        // visit, so it ends in "no faces"; TRIANGLES: the instance list / output reserve fails cleanly ("cannot allocate")
        ("amp_points_scenes_65k_255", amp(255, Some(0), many_scenes(1 << 16), false), "has no faces"),
        ("amp_tris_scenes_65k_255", amp(255, None, many_scenes(1 << 16), false), "cannot allocate memory"),
    ];
    for (name, bytes, want) in cases {
        let p = dir().join(format!("{name}.glb"));
        std::fs::write(&p, bytes).unwrap();
        let t = std::time::Instant::now();
        let o = Command::new("timeout")
            // the 600 s limit is a hang guard only (exit 124 would mean a hang), not a speed assertion: a loaded debug run must pass
            .args(["600", "prlimit", "--as=2000000000"])
            .arg(env!("CARGO_BIN_EXE_fymesher"))
            .arg("info")
            .arg(&p)
            .output()
            .expect("timeout + prlimit must be installed");
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(2), "{name}: exit {:?} after {:?}: {err}", o.status.code(), t.elapsed());
        fails_with(&o, want);
    }
}

// ---- FYM-T23: count and size flags are bounded (D3 P2-1); out of bound = exit 2, one line, before any allocation ----

/// `fymesher <args>` under `timeout 20` + a 2 GB address-space cap: an unbounded flag shows as an abort (134) or a
/// timeout (124), never as a hung or swapping test.
fn run_capped(args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["20", "prlimit", "--as=2000000000"]).arg(env!("CARGO_BIN_EXE_fymesher"));
    for a in args {
        c.arg(a.as_ref());
    }
    c.output().expect("timeout + prlimit must be installed")
}

/// Exit 2 with one `fymesher:` line that contains every needle (the flag, the value, the bound).
fn bound_error(tag: &str, o: &Output, needles: &[&str]) {
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{tag}: exit {:?}: {err}", o.status.code());
    for n in needles {
        fails_with(o, n);
    }
}

/// FYM-STR3: one table for the one-shot "bad input -> exit 2, one `fymesher:` line naming the problem" cases that used to
/// be 28 separate `#[test]`s (missing / unsupported / empty / degenerate / NaN inputs, bad flag values, bad JSON, bad
/// output paths, the T23 bounds). Every invocation and every needle is kept; a case can also demand that nothing was
/// written, that a file is unchanged, or that a phrase is absent from stderr.
struct Bad {
    tag: String,
    capped: bool,
    args: Vec<std::ffi::OsString>,
    needles: Vec<String>,
    absent: Vec<PathBuf>,
    unchanged: Vec<(PathBuf, String)>,
    forbid: Vec<&'static str>,
}

fn bad(tag: &str, capped: bool, args: &[&dyn AsRef<std::ffi::OsStr>], needles: &[&str]) -> Bad {
    Bad {
        tag: tag.into(),
        capped,
        args: args.iter().map(|a| a.as_ref().to_os_string()).collect(),
        needles: needles.iter().map(|n| n.to_string()).collect(),
        absent: vec![],
        unchanged: vec![],
        forbid: vec![],
    }
}

impl Bad {
    fn absent(mut self, p: &Path) -> Self {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_dir_all(p);
        self.absent.push(p.to_path_buf());
        self
    }
}

fn bad_input_cases() -> Vec<Bad> {
    let mut v: Vec<Bad> = Vec::new();
    let cube = fixture("bad_cases_cube.obj", CUBE);
    let ico = icosphere();
    let dx = |n: &str| dir().join(format!("bad_cases_{n}"));

    // ---- unreadable / malformed input ----
    let missing = dir().join("missing_input_does_not_exist.obj");
    for cmd in ["info", "features"] {
        v.push(bad(&format!("missing {cmd}"), false, &[&cmd, &missing], &["not found"]));
    }
    v.push(bad("missing score", false, &[&"score", &missing, &cube], &["not found"]));
    let txt = fixture("unsupported_extension_a.txt", "hello");
    v.push(bad("unsupported ext", false, &[&"info", &txt], &["unsupported"]));
    v.push(bad("unsupported ext lists .obj", false, &[&"info", &txt], &[".obj"]));
    let empty = fixture("empty_mesh_empty.obj", "");
    let eo = dx("empty_o.obj");
    v.push(bad("empty info", false, &[&"info", &empty], &["no faces"]));
    v.push(bad("empty remesh", false, &[&"remesh", &empty, &"-o", &eo, &"--target-faces", &"50"], &["no faces"]));
    v.push(bad("empty clean", false, &[&"clean", &empty, &"-o", &eo], &["no faces"]));
    let degen = fixture("degenerate_mesh_degen.obj", "v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n");
    v.push(bad("degenerate", false, &[&"info", &degen], &["degenerate"]));
    let nan = fixture("nan_input_nan.obj", "v 0 0 0\nv nan 0 0\nv 0 1 0\nf 1 2 3\n");
    let no = dx("nan_o.obj");
    v.push(bad("nan info", false, &[&"info", &nan], &["NaN"]));
    v.push(bad("nan features", false, &[&"features", &nan], &["NaN"]));
    v.push(bad("nan clean", false, &[&"clean", &nan, &"-o", &no], &["NaN"]));
    // three triangles share edge 1-2; the default path refuses such input (FYM-RM1f: only --guarded repairs it), and
    // --guarded --no-repair keeps the refusal (rm1_remesh_guarded_repairs_nonmanifold_input_the_default_and_no_repair_refuse)
    let nm = fixture("remesh_nm.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 -1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 2 5\n");
    let nmo = dir().join("remesh_nm_out.obj");
    let mut c = bad("remesh refuses a non-manifold edge (--no-repair)", false, &[&"remesh", &nm, &"-o", &nmo, &"--target-faces", &"20", &"--no-repair"], &["fymesher clean", "1 non-manifold edge "]).absent(&nmo);
    c.forbid.push("exceeds the input face count");
    v.push(c);

    // ---- bad flag values ----
    let o = dx("o.obj");
    v.push(bad("remesh target-faces 0", false, &[&"remesh", &cube, &"-o", &o, &"--target-faces", &"0"], &["target-faces"]));
    v.push(bad("remesh target-faces -5", false, &[&"remesh", &cube, &"-o", &o, &"--target-faces", &"-5"], &["target-faces"]));
    v.push(bad("decimate target-faces 0", false, &[&"decimate", &cube, &"-o", &o, &"--target-faces", &"0"], &["target-faces"]));
    let qo = dx("qo");
    v.push(bad("quad budgets 0", false, &[&"quad", &cube, &"-o", &qo, &"--budgets", &"0"], &["budgets"]));
    v.push(bad("quad budgets x", false, &[&"quad", &cube, &"-o", &qo, &"--budgets", &"x"], &["budgets"]));
    v.push(bad("remesh target-edge -1", false, &[&"remesh", &cube, &"-o", &o, &"--target-edge", &"-1"], &["target-edge"]));
    v.push(bad("remesh target-edge 0", false, &[&"remesh", &cube, &"-o", &o, &"--target-edge", &"0"], &["target-edge"]));
    v.push(bad("mirror-asym axis w", false, &[&"mirror-asym", &cube, &"--axis", &"w"], &["x|y|z"]));

    // ---- bad JSON ----
    let g = fixture("bad_guides_json_bad_guides.json", "{bad");
    v.push(bad("remesh bad guides", false, &[&"remesh", &cube, &"-o", &o, &"--target-faces", &"50", &"--guides", &g], &["guides"]));
    v.push(bad("validate-guides bad json", false, &[&"validate-guides", &g], &["guides"]));
    v.push(bad("validate-guides missing", false, &[&"validate-guides", &dir().join("bad_guides_json_nope.json")], &["not found"]));
    v.push(bad("clean bad --params", false, &[&"clean", &cube, &"-o", &o, &"--params", &"{oops"], &["--params"]));

    // ---- bad output paths ----
    let nodir = dir().join("output_dir_missing_no_such_dir").join("o.obj");
    v.push(bad("remesh output dir missing", false, &[&"remesh", &cube, &"-o", &nodir, &"--target-faces", &"50"], &["output directory"]));
    v.push(bad("decimate output dir missing", false, &[&"decimate", &cube, &"-o", &nodir, &"--target-faces", &"4"], &["output directory"]));
    v.push(bad("clean output dir missing", false, &[&"clean", &cube, &"-o", &nodir], &["output directory"]));
    let xyz = dx("o.xyz");
    v.push(bad("unsupported output extension", false, &[&"remesh", &cube, &"-o", &xyz, &"--target-faces", &"50"], &["unsupported"]));
    #[cfg(unix)]
    {
        let l = dir().join("t20_dangling");
        let _ = std::fs::remove_file(&l);
        std::os::unix::fs::symlink(dir().join("t20_nowhere"), &l).unwrap();
        let mut c = bad("quad output is a dangling symlink", false, &[&"quad", &cube, &"--out", &l, &"--budgets", &"50"], &[&format!("quad mode writes a directory: {} is not a directory", l.display())]);
        c.forbid.push("is a file");
        v.push(c);
    }
    let vtxt = r#"{"views": [[0, 0, 1]]}"#;
    let views = fixture("t20s_vis_views.json", vtxt);
    let mut c = bad("visibility --scores is the --views file", false, &[&"visibility", &cube, &"--views", &views, &"--scores", &views], &["is the --views file"]);
    c.unchanged.push((views, vtxt.into()));
    v.push(c);

    // ---- FYM-T23: count and size flags are bounded (exit 2, one line, before any allocation; capped run) ----
    for val in ["99999999999", "50000001", "9223372036854775807", "99999999999999999999999"] {
        v.push(bad("dist --samples", true, &[&"dist", &ico, &ico, &"--samples", &val], &["--samples", val, "above the maximum 50000000"]));
    }
    v.push(bad("mirror-asym --samples", true, &[&"mirror-asym", &ico, &"--samples", &"1000000000"], &["--samples 1000000000", "above the maximum 50000000", "5e7 is ~3 GB"]));
    let tf = dx("t23_tf.obj");
    v.push(bad("remesh --target-faces", true, &[&"remesh", &ico, &"-o", &tf, &"--target-faces", &"4000000000"], &["--target-faces 4000000000", "above the maximum 10000000 faces", "1280 faces"]).absent(&tf));
    v.push(bad("remesh --target-edge", true, &[&"remesh", &ico, &"-o", &dx("t23_te.obj"), &"--target-edge", &"1e-9"], &["--target-edge 1e-9", "below the minimum", "10000000 faces"]));
    v.push(bad("remesh --target-rel", true, &[&"remesh", &ico, &"-o", &dx("t23_tr.obj"), &"--target-rel", &"1e-12"], &["--target-rel 1e-12", "below the minimum", "bounding-box diagonal"]));
    v.push(bad("remesh --iterations", true, &[&"remesh", &ico, &"-o", &dx("t23_it.obj"), &"--iterations", &"4000000000"], &["--iterations 4000000000", "above the maximum 1000"]));
    v.push(bad("remesh --budget-iterations", true, &[&"remesh", &ico, &"-o", &dx("t23_bi.obj"), &"--target-faces", &"300", &"--budget-iterations", &"4000000000"], &["--budget-iterations 4000000000", "above the maximum 1000"]));
    let q = dx("t23_qb");
    v.push(bad("quad --budgets", true, &[&"quad", &ico, &"--out", &q, &"--budgets", &"500,4000000000"], &["--budgets 4000000000", "above the maximum 10000000 faces"]).absent(&q));
    v.push(bad("remesh --mode quad --target-faces", true, &[&"remesh", &ico, &"-o", &q, &"--mode", &"quad", &"--target-faces", &"4000000000"], &["--target-faces 4000000000", "above the maximum 10000000 faces"]).absent(&q));
    let f = dx("t23_field");
    v.push(bad("field --thin-bands", true, &[&"field", &ico, &"-o", &f, &"--thin-bands", &"4000000000"], &["--thin-bands 4000000000", "above the maximum 1000"]).absent(&f));
    v.push(bad("features --params rings", true, &[&"features", &ico, &"--mode", &"voting", &"--params", &r#"{"rings":100000000}"#], &["--params: rings 100000000", "above the maximum 32"]));
    v.push(bad("field --feature-params rings", true, &[&"field", &ico, &"-o", &dx("t23_field_rings"), &"--feature-params", &r#"{"rings":100000000}"#], &["--feature-params: rings 100000000", "above the maximum 32"]));
    v.push(bad("features --params rings 33", true, &[&"features", &ico, &"--mode", &"voting", &"--params", &r#"{"rings":33}"#], &["--params: rings 33", "above the maximum 32"]));
    v.push(bad("samples 0", false, &[&"dist", &ico, &ico, &"--samples", &"0"], &["--samples must be a positive integer (>= 1), got '0'"]));
    v.push(bad("samples 1.5", false, &[&"dist", &ico, &ico, &"--samples", &"1.5"], &["--samples expects an integer, got '1.5'"]));
    v.push(bad("iterations -1", false, &[&"remesh", &ico, &"-o", &dx("t23_neg.obj"), &"--iterations", &"-1"], &["--iterations must be an integer >= 0, got '-1'"]));
    let ql = dx("t23r_qlist");
    let _ = std::fs::remove_dir_all(&ql);
    v.push(bad("quad --budgets x17", true, &[&"quad", &ico, &"--out", &ql, &"--budgets", &vec!["500"; 17].join(",")], &["--budgets", "17 LODs, at most 16"]).absent(&ql));
    v.push(bad("quad --budgets x1000", true, &[&"quad", &ico, &"--out", &ql, &"--budgets", &vec!["500"; 1000].join(",")], &["1000 LODs, at most 16"]).absent(&ql));
    // the default remesh edge (--target-rel 0.01) on a big-area, small-diagonal input is refused like a typed one:
    // 2000 stacked unit squares 5e-4 apart (area 2000, bounding-box diagonal ~ 1.7) ask for ~1.5e7 faces
    let mut s = String::new();
    for k in 0..2000 {
        let z = k as f64 * 5e-4;
        s += &format!("v 0 0 {z}\nv 1 0 {z}\nv 1 1 {z}\nv 0 1 {z}\n");
    }
    for k in 0..2000 {
        let b = k * 4;
        s += &format!("f {} {} {}\nf {} {} {}\n", b + 1, b + 2, b + 3, b + 1, b + 3, b + 4);
    }
    let sheets = fixture("t23r_sheets.obj", &s);
    let so = dx("t23r_sheets_out.obj");
    v.push(bad("remesh default edge", true, &[&"remesh", &sheets, &"-o", &so], &["the default --target-rel 0.01", "below the minimum", "pass --target-edge"]).absent(&so));
    v
}

#[test]
fn cli_invalid_inputs_exit_2_with_one_line_error() {
    for c in bad_input_cases() {
        let refs: Vec<&dyn AsRef<std::ffi::OsStr>> = c.args.iter().map(|a| a as &dyn AsRef<std::ffi::OsStr>).collect();
        let o = if c.capped { run_capped(&refs) } else { run(&refs) };
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        assert_eq!(o.status.code(), Some(2), "{}: exit {:?}: {err}", c.tag, o.status.code());
        for n in &c.needles {
            fails_with(&o, n);
        }
        for f in &c.forbid {
            assert!(!err.contains(f), "{}: stderr must not contain {f:?}: {err}", c.tag);
        }
        for p in &c.absent {
            assert!(!p.exists(), "{}: nothing may be written, but {} exists", c.tag, p.display());
        }
        for (p, body) in &c.unchanged {
            assert_eq!(&std::fs::read_to_string(p).unwrap(), body, "{}: {} was modified", c.tag, p.display());
        }
    }
}

/// Counts inside JSON params (T23b): one case per params struct / flag; exit 2, one line naming the flag and the field.
#[test]
fn t23r_json_param_counts_bounded() {
    let ico = icosphere();
    let o = dir().join("t23r_p.obj");
    let od = dir().join("t23r_pd");
    let od_field = dir().join("t23r_pdf"); // `field` makes its output directory before it reads --params (not new)
    let _ = std::fs::remove_dir_all(&od);
    let _ = std::fs::remove_dir_all(&od_field);
    let g = fixture("t23r_guides.json", "{\"version\": 1}");
    #[allow(clippy::type_complexity)]
    let cases: Vec<(Vec<&dyn AsRef<std::ffi::OsStr>>, &[&str])> = vec![
        (vec![&"clean", &ico, &"-o", &o, &"--params", &r#"{"k1":4000000000}"#], &["--params: k1 4000000000", "above the maximum 4096"]),
        (vec![&"clean", &ico, &"-o", &o, &"--params", &r#"{"seal_big_dirs":4000000000}"#], &["seal_big_dirs 4000000000"]),
        (vec![&"clean", &ico, &"-o", &o, &"--params", &r#"{"seal_dp_max":4000000000}"#], &["seal_dp_max 4000000000"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"relax_iters":4000000000}"#], &["--params: relax_iters 4000000000", "above the maximum 1000"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"field":{"eig_iters":4000000000}}"#], &["field.eig_iters 4000000000"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"close":{"max_cells_axis":100000}}"#], &["close.max_cells_axis 100000"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"scale_ladder":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]}"#], &["scale_ladder has 65 entries"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--backend", &"route-b", &"--rb-params", &r#"{"repair_rounds":4000000000}"#], &["--rb-params: repair_rounds 4000000000", "above the maximum 1000"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--backend", &"route-b", &"--rb-params", &r#"{"guard_samples":4000000000}"#], &["--rb-params: guard_samples 4000000000"]),
        (vec![&"field", &ico, &"-o", &od_field, &"--params", &r#"{"eig_iters":4000000000}"#], &["--params: eig_iters 4000000000"]),
        (vec![&"decimate", &ico, &"-o", &o, &"--target-faces", &"300", &"--work", &r#"{"fair_params":{"iters":4000000000}}"#], &["--work: fair_params.iters 4000000000"]),
        (vec![&"guide-check", &ico, &"--guides", &g, &"--surface", &ico, &"--s0", &"0.2", &"--params", &r#"{"symmetry_asym_samples":4000000000}"#], &["--params: symmetry_asym_samples 4000000000", "above the maximum 50000000"]),
        (vec![&"features", &ico, &"--mode", &"voting", &"--params", &r#"{"rings":33}"#], &["--params: rings 33"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"close":{"max_close":1000}}"#], &["close.max_close 1000", "above the maximum 16"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"close":{"min_close":1000000}}"#], &["close.min_close 1000000"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"refit":{"rounds":301}}"#], &["refit.rounds 301", "above the maximum 300"]),
        (vec![&"clean", &ico, &"-o", &o, &"--params", &r#"{"min_escapes":2}"#], &["--params: min_escapes 2", "above the maximum 1"]),
        (vec![&"clean", &ico, &"-o", &o, &"--params", &r#"{"k1":0}"#], &["--params: k1 0", "below the minimum 1"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"close":{"max_cells_axis":0}}"#], &["close.max_cells_axis 0", "below the minimum 1"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"scale_ladder":[]}"#], &["scale_ladder is empty", "at least 1 entry"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"scale_ladder":[1.0,0.0]}"#], &["scale_ladder has the entry 0.0", "1e-6 <= abs(entry) <= 1e6"]),
        (vec![&"quad", &ico, &"--out", &od, &"--budgets", &"300", &"--params", &r#"{"scale_ladder":[1e-310]}"#], &["scale_ladder has the entry", "1e-6 <= abs(entry) <= 1e6"]),
    ];
    for (args, needles) in cases {
        let r = run_capped(&args);
        bound_error(&format!("{:?}", args.iter().map(|a| a.as_ref().to_string_lossy().to_string()).collect::<Vec<_>>()), &r, needles);
    }
    assert!(!od.exists(), "no output directory is created");
}

/// The bench spec file: dist_samples and the budgets list are bounded (checked at load, before any prop).
#[test]
fn t23r_bench_spec_bounded() {
    let spec = |extra: &str, budgets: &str| {
        fixture(
            "t23r_bench.json",
            &format!(r#"{{"version":1,"out_dir":"t23r_bench_out"{extra},"props":[{{"id":"c","short":"c","class":"hard","clean_high":"c.glb","budgets":{budgets}}}]}}"#),
        )
    };
    let o = run_capped(&[&"bench", &spec(r#","dist_samples":99999999999"#, "[100]"), &"--dry-run"]);
    bound_error("bench dist_samples", &o, &["dist_samples 99999999999", "above the maximum 50000000"]);
    let o = run_capped(&[&"bench", &spec("", &format!("[{}]", vec!["100"; 17].join(","))), &"--dry-run"]);
    bound_error("bench budgets x17", &o, &["prop c: 17 budgets", "at most 16"]);
    ok("bench at the bounds", &run_capped(&[&"bench", &spec(r#","dist_samples":50000000"#, &format!("[{}]", vec!["100"; 16].join(","))), &"--dry-run"]));
}

/// Run `fymesher <args>` under a 6 GB address-space cap and a 600 s wall-clock timeout.
/// The 600 s timeout is a hang guard, NOT a speed assertion: debug binaries executing at-the-bound
/// workloads (e.g. 5e7 samples) can exceed 120 s when the host is heavily loaded (load avg > 35).
fn run_at_bound(args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["600", "prlimit", "--as=6000000000"]).arg(env!("CARGO_BIN_EXE_fymesher"));
    for a in args {
        c.arg(a.as_ref());
    }
    c.output().expect("timeout + prlimit must be installed")
}

/// At the limit (`MAX_SAMPLES = 5e7` on `dist`): the size bound itself is accepted and finishes under the 6 GB cap.
#[test]
#[ignore = "nightly at-the-bound 5e7 sample run (~34s; rejection and in-range checks stay in the gate)"]
fn t23r_at_the_bound_dist_samples_accepted() {
    let ico = icosphere();
    ok("dist --samples 5e7", &run_at_bound(&[&"dist", &ico, &ico, &"--samples", &"50000000"]));
}

/// At the limit (`MAX_SAMPLES = 5e7` on `mirror-asym`): the size bound itself is accepted and finishes under 6 GB.
#[test]
#[ignore = "nightly at-the-bound 5e7 sample run (~32s; rejection and in-range checks stay in the gate)"]
fn t23r_at_the_bound_mirror_asym_samples_accepted() {
    let ico = icosphere();
    ok("mirror-asym --samples 5e7", &run_at_bound(&[&"mirror-asym", &ico, &"--samples", &"50000000"]));
}

/// At the limit (`MAX_LODS = 16` on `quad --budgets`): 16 LODs accepted and terminate under the 6 GB cap (small
/// fixture since the bound under test is the LOD count, not mesh size).
#[test]
fn t23r_at_the_bound_quad_16_lods_accepted() {
    let cube = fixture("t23r_bound_quad16_cube.obj", CUBE);
    let q = dir().join("t23r_q16");
    let _ = std::fs::remove_dir_all(&q);
    ok(
        "quad 16 LODs",
        &run_at_bound(&[&"quad", &cube, &"--out", &q, &"--budgets", &"80,76,72,68,64,60,56,52,48,44,40,36,32,28,24,20"]),
    );
}

/// At the limit (`refit.rounds = 300`, `close.max_cells_axis = 1`, `scale_ladder = [1.0]`): bounds accepted and
/// terminate (small fixture since these bounds are pass/grid limits, not mesh size).
#[test]
fn t23r_at_the_bound_quad_params_accepted() {
    let cube = fixture("t23r_bound_quadp_cube.obj", CUBE);
    let q1 = dir().join("t23s_q");
    let _ = std::fs::remove_dir_all(&q1);
    ok(
        "quad refit.rounds 300, max_cells_axis 1 (close always), scale_ladder [1]",
        &run_at_bound(&[
            &"quad",
            &cube,
            &"--out",
            &q1,
            &"--budgets",
            &"24",
            &"--params",
            &r#"{"refit":{"rounds":300},"close":{"mode":"always","max_cells_axis":1},"scale_ladder":[1.0]}"#,
        ]),
    );
}

/// At the limit (`clean` lower/upper bounds `k1 = 1`, `min_escapes = 0` and `1`): accepted and terminate.
#[test]
fn t23r_at_the_bound_clean_params_accepted() {
    let cube = fixture("t23r_bound_clean_cube.obj", CUBE);
    let oc = dir().join("t23s_clean.obj");
    ok("clean k1 1, min_escapes 0", &run_at_bound(&[&"clean", &cube, &"-o", &oc, &"--params", &r#"{"k1":1,"min_escapes":0}"#]));
    ok("clean min_escapes 1", &run_at_bound(&[&"clean", &cube, &"-o", &oc, &"--params", &r#"{"min_escapes":1}"#]));
}

/// At the limit (`decimate --work` `fair_params.iters = 1000`, `cluster_hops = 1000`): accepted and terminate.
#[test]
fn t23r_at_the_bound_decimate_work_accepted() {
    let cube = fixture("t23r_bound_dec_cube.obj", CUBE);
    let o = dir().join("t23r_dec.obj");
    ok(
        "decimate --work at bounds",
        &run_at_bound(&[&"decimate", &cube, &"-o", &o, &"--target-faces", &"8", &"--work", &r#"{"fair_params":{"iters":1000},"cluster_hops":1000}"#]),
    );
}

/// In-range values run as before (exit 0, the value reaches the run): the bounds only reject.
#[test]
fn t23_in_range_values_unchanged() {
    let ico = icosphere();
    let js = |o: &Output| -> serde_json::Value { serde_json::from_slice(&o.stdout).unwrap() };
    let o = run_capped(&[&"dist", &ico, &ico, &"--samples", &"1000"]);
    ok("dist --samples 1000", &o);
    assert_eq!(js(&o)["samples"], 1000);
    let o = run_capped(&[&"mirror-asym", &ico, &"--samples", &"1000"]);
    ok("mirror-asym --samples 1000", &o);
    let r = dir().join("t23_ok.obj");
    let o = run_capped(&[&"remesh", &ico, &"-o", &r, &"--target-faces", &"300", &"--iterations", &"0", &"--budget-iterations", &"0"]);
    over_budget("remesh --iterations 0", &o); // accepted (not refused); 0 iterations keep 1280 faces > 300 x 1.1
    assert_eq!(js(&o)["budget_runs"].as_array().unwrap().len(), 1);
    let o = run_capped(&[&"remesh", &ico, &"-o", &r, &"--target-faces", &"300", &"--budget-iterations", &"1000"]);
    ok("remesh --budget-iterations 1000", &o);
    let o = run_capped(&[&"remesh", &ico, &"-o", &r, &"--target-rel", &"0.2", &"--iterations", &"1000"]);
    ok("remesh --iterations 1000", &o);
    let f = dir().join("t23_field_ok");
    let _ = std::fs::remove_dir_all(&f);
    ok("field --thin-bands 1000", &run_capped(&[&"field", &ico, &"-o", &f, &"--thin-bands", &"1000"]));
    let o = run_capped(&[&"features", &ico, &"--mode", &"voting", &"--params", &r#"{"rings":4}"#]);
    ok("features rings 4", &o);
}

/// Long flags of one subcommand's `--help` (`-o, --output <OUTPUT>` -> `--output`), without --help / --version, and
/// the long name of its `-o` short flag when it has one.
fn help_flags(sub: &str) -> (std::collections::BTreeSet<String>, Option<String>) {
    let h = String::from_utf8_lossy(&run(&[&sub, &"--help"]).stdout).to_string();
    let (mut flags, mut o) = (std::collections::BTreeSet::new(), None);
    for l in h.lines() {
        let t = l.trim_start();
        if !(t.starts_with('-') && l.len() - t.len() <= 6) {
            continue;
        }
        let long = t.split([' ', ',', '=']).find(|w| w.starts_with("--")).map(str::to_string);
        // `--progress` is the global option of every subcommand (FYM-P1): one comment line in the synopsis, like --help
        if let Some(f) = long.filter(|f| f != "--help" && f != "--version" && f != "--progress") {
            if t.starts_with("-o,") {
                o = Some(f.clone());
            }
            flags.insert(f);
        }
    }
    (flags, o)
}

/// docs/API.md section 2's synopsis block lists exactly the subcommands of the CLI and, per subcommand, exactly the
/// long flags of its `--help` (`-o` counts as its long name); FYM-T23 (D3: stale `--lods` / `--recipe`, `render-views`).
#[test]
fn api_md_synopsis_matches_help() {
    let api = include_str!("../../../docs/API.md");
    let sec = &api[api.find("## 2. CLI: `fymesher`").expect("API.md section 2")..];
    let start = sec.find("\n```\nfymesher ").expect("synopsis block") + 5;
    let block = &sec[start..start + sec[start..].find("\n```").expect("end of synopsis block")];
    let mut syn: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    let mut cur = String::new();
    for l in block.lines() {
        if l.trim_start().starts_with("//") {
            continue;
        }
        let mut words = l.split_whitespace().peekable();
        if l.starts_with("fymesher ") {
            words.next();
            cur = words.next().unwrap().to_string();
            assert!(!syn.contains_key(&cur), "API.md lists {cur} twice");
            syn.insert(cur.clone(), Vec::new());
        }
        for w in words {
            let w = w.trim_start_matches(['[', '(']);
            if w.starts_with("--") || w == "-o" {
                let f: String = w.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
                syn.get_mut(&cur).expect("flag before the first subcommand").push(f);
            }
        }
    }
    let mut decl = declared_subcommands();
    decl.sort();
    assert_eq!(syn.keys().cloned().collect::<Vec<_>>(), decl, "API.md synopsis subcommands != the CLI's");
    for (sub, words) in &syn {
        let (help, o) = help_flags(sub);
        let doc: std::collections::BTreeSet<String> =
            words.iter().map(|w| if w == "-o" { o.clone().unwrap_or_else(|| "-o (no such short flag)".into()) } else { w.clone() }).collect();
        assert_eq!(doc, help, "API.md synopsis of `{sub}` (left) != `fymesher {sub} --help` (right)");
    }
}

/// A tiny guide resample step is floored at 1e-5 x the working copy's diagonal (resample_rel 1e-12 aborted at 6 GB).
#[test]
fn t23r_guide_resample_step_floored() {
    let cyl = fixture("t23r_cyl.obj", &cylinder());
    let g = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/guides/barrel_v01.json");
    let mut c = Command::new("timeout");
    c.args(["120", "prlimit", "--as=6000000000"]).arg(env!("CARGO_BIN_EXE_fymesher"));
    c.args(["guide-check".as_ref(), cyl.as_os_str(), "--guides".as_ref(), g.as_os_str(), "--surface".as_ref(), cyl.as_os_str()]);
    c.args(["--s0", "0.05", "--params", r#"{"resample_rel":1e-12}"#]);
    ok("guide-check resample_rel 1e-12", &c.output().unwrap());
}

#[test]
fn t32_r3_json_params_bounds_checked_before_mesh_load() {
    let nope_obj = dir().join("t32_r3_NOPE.obj");
    let nope_glb = dir().join("t32_r3_NOPE.glb");
    let nope_json = dir().join("t32_r3_NOPE.json");
    let out_obj = dir().join("t32_r3_unused.obj");
    let out_field = dir().join("t32_r3_unused_field_dir");
    let _ = std::fs::remove_file(&out_obj);
    let _ = std::fs::remove_dir_all(&out_field);

    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, Vec<&dyn AsRef<std::ffi::OsStr>>, &[&str])> = vec![
        (
            "clean --params",
            vec![&"clean", &nope_obj, &"-o", &out_obj, &"--params", &r#"{"k1":4097}"#],
            &["--params: k1 4097", "above the maximum 4096"],
        ),
        (
            "features --mode voting --params",
            vec![&"features", &nope_obj, &"--mode", &"voting", &"--params", &r#"{"rings":33}"#],
            &["--params: rings 33", "above the maximum 32"],
        ),
        (
            "features --params default mode",
            vec![&"features", &nope_obj, &"--params", &r#"{"rings":33}"#],
            &["--params: rings 33", "above the maximum 32"],
        ),
        (
            "field --params",
            vec![&"field", &nope_obj, &"-o", &out_field, &"--params", &r#"{"eig_iters":1001}"#],
            &["--params: eig_iters 1001", "above the maximum 1000"],
        ),
        (
            "field --feature-params",
            vec![&"field", &nope_obj, &"-o", &out_field, &"--feature-params", &r#"{"rings":33}"#],
            &["--feature-params: rings 33", "above the maximum 32"],
        ),
        (
            "decimate --work",
            vec![&"decimate", &nope_obj, &"-o", &out_obj, &"--target-faces", &"100", &"--work", &r#"{"cluster_hops":1001}"#],
            &["--work: cluster_hops 1001", "above the maximum 1000"],
        ),
        (
            "guide-check --params",
            vec![
                &"guide-check",
                &nope_obj,
                &"--guides",
                &nope_json,
                &"--surface",
                &nope_glb,
                &"--s0",
                &"0.05",
                &"--params",
                &r#"{"symmetry_asym_samples":50000001}"#,
            ],
            &["--params: symmetry_asym_samples 50000001", "above the maximum 50000000"],
        ),
    ];

    for (tag, args, needles) in cases {
        let r = run_capped(&args);
        bound_error(tag, &r, needles);
        let err = String::from_utf8_lossy(&r.stderr);
        assert!(!err.contains("not found"), "{tag}: checked after file load instead of before: {err}");
    }
    assert!(!out_obj.exists());
    assert!(!out_field.exists(), "field must not create -o when --params / --feature-params fails bounds check");
}

#[cfg(unix)]
#[test]
fn t32_r4_every_file_arg_rejects_fifo_at_once_under_timeout_20() {
    let sub = dir().join(format!("t32_r4_fifo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sub);
    std::fs::create_dir_all(&sub).unwrap();

    let fifo_obj = sub.join("pipe.obj");
    let fifo_glb = sub.join("pipe.glb");
    let fifo_json = sub.join("pipe.json");
    for p in [&fifo_obj, &fifo_glb, &fifo_json] {
        assert!(Command::new("mkfifo").arg(p).status().unwrap().success(), "mkfifo {}", p.display());
    }
    let sock_obj = sub.join("sock.obj");
    let _listener = {
        use std::os::fd::AsRawFd;
        // Under lane_lease.sh, CARGO_TARGET_TMPDIR exceeds Unix SUN_LEN (108 bytes); bind via /proc/self/fd on Linux.
        let sub_dir = std::fs::File::open(&sub).unwrap();
        let proc_sock = PathBuf::from(format!("/proc/self/fd/{}/sock.obj", sub_dir.as_raw_fd()));
        std::os::unix::net::UnixListener::bind(&proc_sock)
            .or_else(|_| std::os::unix::net::UnixListener::bind(&sock_obj))
            .unwrap()
    };

    let cube = sub.join("cube.obj");
    std::fs::write(&cube, CUBE).unwrap();
    let guides = sub.join("guides.json");
    std::fs::write(&guides, r#"{"version": 1}"#).unwrap();
    let out_obj = sub.join("unused_out.obj");
    let out_dir = sub.join("unused_out_dir");
    let set_guides = r#"check.guides={"version":1}"#;

    #[allow(clippy::type_complexity)]
    let mut cases: Vec<(&str, Vec<&dyn AsRef<std::ffi::OsStr>>)> = vec![
        ("info input", vec![&"info", &fifo_obj]),
        ("features input", vec![&"features", &fifo_obj]),
        ("features --guides", vec![&"features", &cube, &"--guides", &fifo_json]),
        ("field input", vec![&"field", &fifo_obj, &"-o", &out_dir]),
        ("field --guides", vec![&"field", &cube, &"-o", &out_dir, &"--guides", &fifo_json]),
        ("decimate input", vec![&"decimate", &fifo_obj, &"-o", &out_obj, &"--target-faces", &"10"]),
        ("decimate --weights", vec![&"decimate", &cube, &"-o", &out_obj, &"--target-faces", &"10", &"--weights", &fifo_json]),
        ("remesh input", vec![&"remesh", &fifo_obj, &"-o", &out_obj, &"--target-faces", &"10"]),
        ("remesh --guides", vec![&"remesh", &cube, &"-o", &out_obj, &"--target-faces", &"10", &"--guides", &fifo_json]),
        (
            "remesh quad route-a --guides",
            vec![&"remesh", &cube, &"-o", &out_dir, &"--mode", &"quad", &"--backend", &"route-a", &"--target-faces", &"10", &"--guides", &fifo_json],
        ),
        (
            "remesh quad route-b --guides",
            vec![&"remesh", &cube, &"-o", &out_dir, &"--mode", &"quad", &"--backend", &"route-b", &"--target-faces", &"10", &"--guides", &fifo_json],
        ),
        ("quad input", vec![&"quad", &fifo_obj, &"-o", &out_dir, &"--budgets", &"20"]),
        ("quad --work", vec![&"quad", &cube, &"-o", &out_dir, &"--budgets", &"20", &"--work", &fifo_glb]),
        ("quad --guides", vec![&"quad", &cube, &"-o", &out_dir, &"--budgets", &"20", &"--guides", &fifo_json]),
        ("guide-check mesh.obj", vec![&"guide-check", &fifo_obj, &"--guides", &guides, &"--surface", &cube, &"--s0", &"0.1"]),
        ("guide-check mesh.glb", vec![&"guide-check", &fifo_glb, &"--guides", &guides, &"--surface", &cube, &"--s0", &"0.1"]),
        ("guide-check --guides", vec![&"guide-check", &cube, &"--guides", &fifo_json, &"--surface", &cube, &"--s0", &"0.1"]),
        ("guide-check --surface", vec![&"guide-check", &cube, &"--guides", &guides, &"--surface", &fifo_glb, &"--s0", &"0.1"]),
        (
            "guide-check --report",
            vec![&"guide-check", &cube, &"--guides", &guides, &"--surface", &cube, &"--s0", &"0.1", &"--report", &fifo_json],
        ),
        ("dist reference", vec![&"dist", &fifo_obj, &cube]),
        ("dist candidate", vec![&"dist", &cube, &fifo_obj]),
        ("dist --cand-bench-frame", vec![&"dist", &cube, &cube, &"--cand-bench-frame", &fifo_json]),
        ("score reference", vec![&"score", &fifo_obj, &cube]),
        ("score candidate", vec![&"score", &cube, &fifo_obj]),
        ("clean input", vec![&"clean", &fifo_obj, &"-o", &out_obj]),
        ("visibility input", vec![&"visibility", &fifo_obj]),
        ("visibility --views", vec![&"visibility", &cube, &"--views", &fifo_json]),
        ("validate-guides", vec![&"validate-guides", &fifo_json]),
        ("mirror-asym mesh", vec![&"mirror-asym", &fifo_obj]),
        ("voxel input", vec![&"voxel", &fifo_obj, &"-o", &out_obj, &"--faces", &"20"]),
        ("bench config", vec![&"bench", &fifo_json, &"--dry-run"]),
        ("run recipe", vec![&"run", &fifo_json, &cube, &"-o", &out_dir]),
        ("run input", vec![&"run", &"builtin:info", &fifo_obj, &"-o", &out_dir]),
        ("run --candidate tri", vec![&"run", &"builtin:score", &cube, &"-o", &out_dir, &"--candidate", &fifo_obj]),
        (
            "run --candidate poly",
            vec![
                &"run",
                &"builtin:guide-check",
                &cube,
                &"-o",
                &out_dir,
                &"--candidate",
                &fifo_obj,
                &"--set",
                &set_guides,
                &"--set",
                &"check.s0=0.1",
            ],
        ),
        ("info socket", vec![&"info", &sock_obj]),
    ];
    let dev_null = Path::new("/dev/null");
    if std::fs::metadata(dev_null).is_ok_and(|m| !m.is_file()) {
        cases.push(("info /dev/null", vec![&"info", &dev_null]));
    }

    for (tag, args) in &cases {
        let o = run_capped(args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(2), "[{tag}] expected exit 2 (not hang/124), got {:?}; stderr={err}", o.status.code());
        fails_with(&o, "is not a regular file");
        assert_eq!(err.trim_end().lines().count(), 1, "[{tag}] expected 1 stderr line, got: {err}");
    }
    let _ = std::fs::remove_dir_all(&sub);
}

#[test]
fn decimate_weights_applies_face_weights_locked_and_creases() {
    let sub = dir().join(format!("r4b_weights_ok_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sub);
    std::fs::create_dir_all(&sub).unwrap();

    // Two concentric icospheres: outer (r=1.0, weight 1.0) and inner (r=0.9, weight 0.01).
    let o = fymesher_core::primitives::icosphere(1.0, 2);
    let nf_one = o.n_faces();
    let nv_one = o.n_verts() as u32;
    let mut pos = o.positions.clone();
    pos.extend(o.positions.iter().map(|p| [p[0] * 0.9, p[1] * 0.9, p[2] * 0.9]));
    let mut tris = o.triangles.clone();
    tris.extend(o.triangles.iter().map(|t| [t[0] + nv_one, t[1] + nv_one, t[2] + nv_one]));
    let mesh = fymesher_core::TriMesh::new(pos, tris);
    let in_obj = sub.join("ds.obj");
    fymesher_core::io::save_obj(&in_obj, &mesh).unwrap();

    let mut fw = vec![1.0f32; nf_one];
    fw.extend(vec![0.01f32; nf_one]);
    let w_file = sub.join("fw.json");
    std::fs::write(&w_file, serde_json::to_string(&serde_json::json!({"face_weights": fw})).unwrap()).unwrap();
    let out_w = sub.join("out_w.obj");
    let out_p = sub.join("out_p.obj");
    ok("decimate plain", &run_capped(&[&"decimate", &in_obj, &"-o", &out_p, &"--target-faces", &"200"]));
    ok("decimate --weights face_weights", &run_capped(&[&"decimate", &in_obj, &"-o", &out_w, &"--target-faces", &"200", &"--weights", &w_file]));
    let mp = fymesher_core::io::load(&out_p).unwrap();
    let mw = fymesher_core::io::load(&out_w).unwrap();
    let outer_share = |m: &fymesher_core::TriMesh| -> usize {
        m.triangles.iter().filter(|t| {
            let c = (0..3).fold([0.0; 3], |a, k| [a[0] + m.positions[t[k] as usize][0], a[1] + m.positions[t[k] as usize][1], a[2] + m.positions[t[k] as usize][2]]);
            let r = ((c[0] / 3.0).powi(2) + (c[1] / 3.0).powi(2) + (c[2] / 3.0).powi(2)).sqrt();
            r > 0.95
        }).count()
    };
    assert!(outer_share(&mw) > outer_share(&mp), "weighted outer {} <= plain {}", outer_share(&mw), outer_share(&mp));

    // Locked vertices + custom crease_edges on single icosphere (GLB preserves exact 0..nv-1 vertex order).
    let single_glb = sub.join("ico.glb");
    fymesher_core::io::save_glb(&single_glb, &o).unwrap();
    let mut locked = vec![false; o.n_verts()];
    locked[0] = true;
    locked[1] = true;
    let p0 = o.positions[0];
    let p1 = o.positions[1];
    let lk_file = sub.join("lk.json");
    let e0 = [o.triangles[0][0], o.triangles[0][1]];
    std::fs::write(&lk_file, serde_json::to_string(&serde_json::json!({"locked": locked, "crease_edges": [e0]})).unwrap()).unwrap();
    let out_lk = sub.join("out_lk.glb");
    let out_run = run_capped(&[&"decimate", &single_glb, &"-o", &out_lk, &"--target-faces", &"100", &"--weights", &lk_file]);
    ok("decimate --weights locked+creases", &out_run);
    let j: serde_json::Value = serde_json::from_slice(&out_run.stdout).unwrap();
    assert_eq!(j["stats"]["crease_edges"].as_u64().unwrap(), 1);
    let mlk = fymesher_core::io::load(&out_lk).unwrap();
    let has_pt = |target: [f64; 3]| mlk.positions.iter().any(|p| ((p[0] - target[0]).powi(2) + (p[1] - target[1]).powi(2) + (p[2] - target[2]).powi(2)).sqrt() < 1e-5);
    assert!(has_pt(p0) && has_pt(p1), "locked vertices must survive untouched");
    let _ = std::fs::remove_dir_all(&sub);
}

#[test]
fn decimate_weights_typed_errors_and_bounds() {
    let sub = dir().join(format!("r4b_weights_err_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sub);
    std::fs::create_dir_all(&sub).unwrap();

    let cube = sub.join("cube.obj");
    std::fs::write(&cube, CUBE).unwrap();
    let out_obj = sub.join("out.obj");

    let bad_len = sub.join("bad_len.json");
    std::fs::write(&bad_len, r#"{"face_weights":[1.0, 2.0]}"#).unwrap();
    let bad_neg = sub.join("bad_neg.json");
    std::fs::write(&bad_neg, r#"{"face_weights":[1,1,1,1,1,1,1,1,1,1,1,-0.5]}"#).unwrap();
    let bad_lk = sub.join("bad_lk.json");
    std::fs::write(&bad_lk, r#"{"locked":[true]}"#).unwrap();
    let bad_ce = sub.join("bad_ce.json");
    std::fs::write(&bad_ce, r#"{"crease_edges":[[0, 999]]}"#).unwrap();
    let bad_key = sub.join("bad_key.json");
    std::fs::write(&bad_key, r#"{"unknown_field": 1}"#).unwrap();
    let missing_w = sub.join("missing.json");

    let cases: Vec<(&str, &Path, &str)> = vec![
        ("bad_len", &bad_len, "face_weights length"),
        ("bad_neg", &bad_neg, "must be finite and >= 0"),
        ("bad_lk", &bad_lk, "locked length"),
        ("bad_ce", &bad_ce, "crease_edges[0]"),
        ("bad_key", &bad_key, "invalid JSON"),
        ("missing", &missing_w, "not found"),
    ];
    for (tag, wf, needle) in cases {
        let o = run_capped(&[&"decimate", &cube, &"-o", &out_obj, &"--target-faces", &"6", &"--weights", &wf]);
        assert_eq!(o.status.code(), Some(2), "[{tag}] stderr={}", String::from_utf8_lossy(&o.stderr));
        fails_with(&o, needle);
        assert!(!out_obj.exists(), "[{tag}] must not create output on error");
    }
    // Overwrite check: -o equal to --weights is refused.
    let valid_w = sub.join("valid_w.obj");
    std::fs::write(&valid_w, r#"{"face_weights":[1,1,1,1,1,1,1,1,1,1,1,1]}"#).unwrap();
    let o_ow = run_capped(&[&"decimate", &cube, &"-o", &valid_w, &"--target-faces", &"6", &"--weights", &valid_w]);
    assert_eq!(o_ow.status.code(), Some(2));
    fails_with(&o_ow, "output path is the input file");
    // Conflicts with --work.
    let o_cf = run_capped(&[&"decimate", &cube, &"-o", &out_obj, &"--target-faces", &"6", &"--work", &"{}", &"--weights", &valid_w]);
    assert_eq!(o_cf.status.code(), Some(2));
    let _ = std::fs::remove_dir_all(&sub);
}

/// FYM-X2: `decimate --controls`: locked vertices and an `inf` edge reach the decimator (ids = the GLB's vertex order,
/// which the loader keeps), the JSON reports the controls, an unreachable budget exits 4 with the reason (FYM-BH1; was
/// the stalled-above-budget exit 0) and every malformed file is a typed error (exit 2, no output written).
#[test]
fn decimate_controls_file_locks_reports_and_rejects() {
    let sub = dir().join(format!("x2_controls_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sub);
    std::fs::create_dir_all(&sub).unwrap();
    let o = fymesher_core::primitives::icosphere(1.0, 3);
    let glb = sub.join("ico.glb");
    fymesher_core::io::save_glb(&glb, &o).unwrap();
    let (a, b) = (o.triangles[0][0], o.triangles[0][1]);
    let ctl = sub.join("ctl.json");
    std::fs::write(&ctl, serde_json::to_string(&serde_json::json!({"version": 1, "locked_vertices": [3, 500], "edge_cost": [[a, b, "inf"]]})).unwrap()).unwrap();
    let out = sub.join("out.glb");
    let r = run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60", &"--controls", &ctl]);
    ok("decimate --controls", &r);
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["controls"]["locked_vertices"], serde_json::json!(2), "{j}");
    assert_eq!(j["controls"]["inf_edges_out"], serde_json::json!(1), "{j}");
    assert_eq!(j["controls"]["budget_reached"], serde_json::json!(true), "{j}");
    assert_eq!(j["pinch_vertices_split"], serde_json::json!(0));
    let d = fymesher_core::io::load(&out).unwrap();
    for v in [3usize, 500] {
        let p = o.positions[v];
        assert!(d.positions.iter().any(|q| (0..3).all(|k| (q[k] - p[k]).abs() < 1e-6)), "locked vertex {v} lost");
    }
    // without --controls the JSON has no "controls" key (default output unchanged)
    let r0 = run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60"]);
    ok("decimate plain", &r0);
    assert!(serde_json::from_slice::<serde_json::Value>(&r0.stdout).unwrap().get("controls").is_none());
    // unreachable budget: everything locked -> exit 4 (FYM-BH1; was 0), faces_out > target, reason on stderr and in the JSON
    let all = sub.join("all.json");
    let ids: Vec<usize> = (0..o.n_verts()).collect();
    std::fs::write(&all, serde_json::to_string(&serde_json::json!({"version": 1, "locked_vertices": ids})).unwrap()).unwrap();
    // FYM-DC1: the lower bound holds only without topology-changing stall recovery (now on by default), so it is
    // checked with `--stall-recovery off`; with the default it is null (decimate_controls::ControlReport doc)
    let r = run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60", &"--controls", &all, &"--stall-recovery", &"off"]);
    over_budget("decimate --controls all locked", &r);
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["stats"]["faces_out"], serde_json::json!(o.n_faces()));
    assert_eq!(j["controls"]["budget_reached"], serde_json::json!(false));
    assert_eq!(j["controls"]["lower_bound_faces"], serde_json::json!(o.n_faces()));
    // FYM-DC1 + FYM-BH1: with the default stall recovery the all-locked run still writes 1280 faces for a budget of 60
    // (nothing can collapse), so BH1's rule applies: exit 4 with `budget_missed` (main's DC1 expected exit 0 here)
    let rd = run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60", &"--controls", &all]);
    over_budget("decimate --controls all locked (default stall recovery)", &rd);
    let jd: serde_json::Value = serde_json::from_slice(&rd.stdout).unwrap();
    assert_eq!(jd["stats"]["faces_out"], serde_json::json!(o.n_faces()), "{jd}");
    assert_eq!(jd["controls"]["budget_reached"], serde_json::json!(false), "{jd}");
    assert!(jd["controls"]["lower_bound_faces"].is_null(), "{jd}");
    assert_eq!(jd["budget_check"]["missed"][0]["budget"], serde_json::json!(60), "{jd}");
    assert!(String::from_utf8_lossy(&rd.stderr).contains("target_faces 60 not reached"), "{}", String::from_utf8_lossy(&rd.stderr));
    // --weights and --controls together: both apply
    let w = sub.join("w.json");
    std::fs::write(&w, serde_json::to_string(&serde_json::json!({"face_weights": vec![1.0; o.n_faces()]})).unwrap()).unwrap();
    ok("decimate --weights --controls", &run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60", &"--weights", &w, &"--controls", &ctl]));
    // rejections
    let _ = std::fs::remove_file(&out);
    let cases: Vec<(&str, String, &str)> = vec![
        ("version", r#"{"version":2}"#.into(), "version 2 is not supported"),
        ("range", r#"{"version":1,"locked_vertices":[642]}"#.into(), "locked_vertices[0] = 642 is out of range for 642 vertices"),
        ("negative", format!(r#"{{"version":1,"edge_cost":[[{a},{b},-1]]}}"#), "must be finite and >= 0"),
        ("non-edge", r#"{"version":1,"edge_cost":[[0,641,2.0]]}"#.into(), "is not an edge of the mesh"),
        ("nan string", format!(r#"{{"version":1,"edge_cost":[[{a},{b},"NaN"]]}}"#), "is not a number or \"inf\""),
        ("curve tol", format!(r#"{{"version":1,"protected_curves":[{{"vertices":[{a},{b}]}}]}}"#), "curve_tol is required"),
        ("unknown", r#"{"version":1,"lock":[1]}"#.into(), "unknown field `lock`"),
        ("not json", "nope".into(), "invalid JSON"),
    ];
    for (tag, doc, needle) in cases {
        let f = sub.join(format!("bad_{}.json", tag.replace(' ', "_")));
        std::fs::write(&f, doc).unwrap();
        let r = run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60", &"--controls", &f]);
        assert_eq!(r.status.code(), Some(2), "[{tag}] stderr={}", String::from_utf8_lossy(&r.stderr));
        fails_with(&r, needle);
        fails_with(&r, "--controls");
        assert!(!out.exists(), "[{tag}] output written on error");
    }
    let r = run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60", &"--controls", &sub.join("missing.json")]);
    assert_eq!(r.status.code(), Some(2));
    fails_with(&r, "not found");
    let r = run_capped(&[&"decimate", &glb, &"-o", &out, &"--target-faces", &"60", &"--work", &"{}", &"--controls", &ctl]);
    assert_eq!(r.status.code(), Some(2));
    let ctl_obj = sub.join("ctl_alias.obj"); // an output extension, so only the overwrite check can refuse it
    std::fs::copy(&ctl, &ctl_obj).unwrap();
    let r = run_capped(&[&"decimate", &glb, &"-o", &ctl_obj, &"--target-faces", &"60", &"--controls", &ctl_obj]);
    assert_eq!(r.status.code(), Some(2));
    fails_with(&r, "output path is the input file");
    let _ = std::fs::remove_dir_all(&sub);
}

/// GLM-R1 d-1 + missing `--weights` OBJ CLI test: both `decimate --weights` (`locked`, `crease_edges`) and
/// `decimate --controls` (`locked_vertices`, `edge_cost`, `protected_curves`) index the input FILE's 0-based vertex
/// order (OBJ `v` line order; glTF/GLB concatenated `POSITION` accessor order), mapping exact-duplicate welded
/// vertices to their surviving vertex and rejecting unreferenced vertices with exit 2.
#[test]
fn decimate_weights_and_controls_use_file_vertex_order_on_obj_and_glb() {
    let sub = dir().join(format!("x2v_d1_order_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sub);
    std::fs::create_dir_all(&sub).unwrap();

    let has_pt = |m: &fymesher_core::TriMesh, p: [f64; 3]| -> bool {
        m.positions.iter().any(|q| (0..3).all(|k| (q[k] - p[k]).abs() < 1e-5))
    };

    // 1. Exact GLM-R1 d-1 reproducer OBJ: faces first use 1-based vertices 4,2,6,8,3,1,5,7.
    // File vertex 3 (1-based v #4) is (3, 0, 0). In tobj loaded order, index 3 is (3, 1, 0) instead!
    let order_obj = sub.join("order.obj");
    std::fs::write(
        &order_obj,
        "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 3 0 0\nv 0 1 0\nv 1 1 0\nv 2 1 0\nv 3 1 0\n\
         f 4 2 6\nf 4 6 8\nf 3 1 5\nf 3 5 7\n",
    )
    .unwrap();

    // --weights: locking file vertex 3 (1-based 4 = (3,0,0)) must keep (3,0,0)!
    let w_lk3 = sub.join("w_lk3.json");
    std::fs::write(&w_lk3, r#"{"locked":[false,false,false,true,false,false,false,false]}"#).unwrap();
    let out_w = sub.join("out_w_lk3.obj");
    let r = run_capped(&[&"decimate", &order_obj, &"-o", &out_w, &"--target-faces", &"2", &"--weights", &w_lk3]);
    ok("decimate --weights order.obj lock v4", &r);
    let mw = fymesher_core::io::load(&out_w).unwrap();
    assert!(has_pt(&mw, [3.0, 0.0, 0.0]), "d-1: --weights failed to lock OBJ v#4 (3,0,0): {:?}", mw.positions);

    // --controls: locking file vertex 3 must also keep (3,0,0), and inf edge [3, 1] keeps (3,0)-(1,0)!
    let c_lk3 = sub.join("c_lk3.json");
    std::fs::write(&c_lk3, r#"{"version":1,"locked_vertices":[3],"edge_cost":[[3,1,"inf"]]}"#).unwrap();
    let out_c = sub.join("out_c_lk3.obj");
    let r = run_capped(&[&"decimate", &order_obj, &"-o", &out_c, &"--target-faces", &"2", &"--controls", &c_lk3]);
    ok("decimate --controls order.obj lock v4", &r);
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["controls"]["inf_edges_out"], serde_json::json!(1), "{j}");
    let mc = fymesher_core::io::load(&out_c).unwrap();
    assert!(has_pt(&mc, [3.0, 0.0, 0.0]), "d-1: --controls failed to lock OBJ v#4 (3,0,0): {:?}", mc.positions);

    // --weights: crease_edges on OBJ in file order ([3, 5] = 1-based 4-6, the interior diagonal of the right quad;
    // in loaded order this is [0, 2], so wrong numbering would yield 0 creases) + face_weights on OBJ
    let w_ce = sub.join("w_ce.json");
    std::fs::write(&w_ce, r#"{"face_weights":[1.0,1.0,0.1,0.1],"crease_edges":[[3,5]]}"#).unwrap();
    let out_ce = sub.join("out_ce.obj");
    let r = run_capped(&[&"decimate", &order_obj, &"-o", &out_ce, &"--target-faces", &"2", &"--weights", &w_ce]);
    ok("decimate --weights order.obj crease_edges+face_weights", &r);
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["stats"]["crease_edges"], serde_json::json!(1), "{j}");

    // 2. OBJ with an unreferenced `v` line in the middle + exact-duplicate `v` lines (welded by weld(0.0)) +
    // homogeneous w coordinate + negative face index:
    //   v#0 (0,0,0), v#1 (99,99,99) UNREFERENCED, v#2 (1,0,0), v#3 (2,0,0), v#4 (6,0,0, w=2 -> 3,0,0),
    //   v#5 (0,1,0), v#6 (1,1,0), v#7 (2,1,0), v#8 (3,1,0), v#9 (3,0,0) EXACT DUPLICATE OF v#4!
    let tricky_obj = sub.join("tricky.obj");
    std::fs::write(
        &tricky_obj,
        "v 0 0 0\nv 99 99 99\nv 1 0 0\nv 2 0 0\nv 6 0 0 2\n\
         v 0 1 0\nv 1 1 0\nv 2 1 0\nv 3 1 0\nv 3 0 0\n\
         f 5 3 7\nf -1 7 9\nf 4 1 6\nf 4 6 8\n",
    )
    .unwrap();
    // Locking welded duplicate file vertex 9 (= (3,0,0), welded into v#4) via --controls AND --weights succeeds!
    let c_dup = sub.join("c_dup.json");
    std::fs::write(&c_dup, r#"{"version":1,"locked_vertices":[9]}"#).unwrap();
    let out_dup = sub.join("out_dup.obj");
    ok("controls welded dup OBJ", &run_capped(&[&"decimate", &tricky_obj, &"-o", &out_dup, &"--target-faces", &"2", &"--controls", &c_dup]));
    let md = fymesher_core::io::load(&out_dup).unwrap();
    assert!(has_pt(&md, [3.0, 0.0, 0.0]), "welded duplicate v#9 did not lock surviving (3,0,0): {:?}", md.positions);

    // --weights locked mask has length n_file=10, with false at unreferenced v#1 and true at welded dup v#9 -> ok!
    let w_dup = sub.join("w_dup.json");
    std::fs::write(&w_dup, r#"{"locked":[false,false,false,false,false,false,false,false,false,true]}"#).unwrap();
    let out_wdup = sub.join("out_wdup.obj");
    ok("weights welded dup OBJ", &run_capped(&[&"decimate", &tricky_obj, &"-o", &out_wdup, &"--target-faces", &"2", &"--weights", &w_dup]));
    let mwd = fymesher_core::io::load(&out_wdup).unwrap();
    assert!(has_pt(&mwd, [3.0, 0.0, 0.0]), "weights welded dup v#9 did not lock surviving (3,0,0)");

    // Locking unreferenced file vertex 1 -> exit 2, no output written (both --controls and --weights)
    let out_bad = sub.join("out_bad.obj");
    let c_unref = sub.join("c_unref.json");
    std::fs::write(&c_unref, r#"{"version":1,"locked_vertices":[1]}"#).unwrap();
    let r = run_capped(&[&"decimate", &tricky_obj, &"-o", &out_bad, &"--target-faces", &"2", &"--controls", &c_unref]);
    assert_eq!(r.status.code(), Some(2));
    fails_with(&r, "not referenced by any face");
    assert!(!out_bad.exists());

    let w_unref = sub.join("w_unref.json");
    std::fs::write(&w_unref, r#"{"locked":[false,true,false,false,false,false,false,false,false,false]}"#).unwrap();
    let r = run_capped(&[&"decimate", &tricky_obj, &"-o", &out_bad, &"--target-faces", &"2", &"--weights", &w_unref]);
    assert_eq!(r.status.code(), Some(2));
    fails_with(&r, "not referenced by any face");
    assert!(!out_bad.exists());

    // Edge between two file vertices that weld to the same position (v#4 and v#9) -> exit 2
    let c_same = sub.join("c_same.json");
    std::fs::write(&c_same, r#"{"version":1,"edge_cost":[[4,9,2.0]]}"#).unwrap();
    let r = run_capped(&[&"decimate", &tricky_obj, &"-o", &out_bad, &"--target-faces", &"2", &"--controls", &c_same]);
    assert_eq!(r.status.code(), Some(2));
    fails_with(&r, "weld to the same position");
    assert!(!out_bad.exists());

    // 3. GLB with an unreferenced vertex AND an exact-duplicate welded vertex (UV-seam split) in POSITION accessor:
    let mut ico = fymesher_core::primitives::icosphere(1.0, 2);
    let orig_nv = ico.n_verts() as u32;
    let target_pt = ico.positions[7];
    // Append an unreferenced vertex at `orig_nv` and a duplicate of vertex 7 at `orig_nv + 1` referenced by face 0
    ico.positions.push([99.0, 99.0, 99.0]); // unreferenced
    ico.positions.push(target_pt); // duplicate of vertex 7
    let f_with_7 = ico.triangles.iter().position(|t| t.contains(&7)).unwrap();
    for x in ico.triangles[f_with_7].iter_mut() {
        if *x == 7 {
            *x = orig_nv + 1;
        }
    }
    let dup_glb = sub.join("dup.glb");
    fymesher_core::io::save_glb(&dup_glb, &ico).unwrap();
    // Locking file vertex `orig_nv + 1` (the duplicate that welds into 7) keeps `target_pt`!
    let c_gdup = sub.join("c_gdup.json");
    std::fs::write(&c_gdup, format!(r#"{{"version":1,"locked_vertices":[{}]}}"#, orig_nv + 1)).unwrap();
    let out_gdup = sub.join("out_gdup.glb");
    ok("controls welded dup GLB", &run_capped(&[&"decimate", &dup_glb, &"-o", &out_gdup, &"--target-faces", &"40", &"--controls", &c_gdup]));
    let mg = fymesher_core::io::load(&out_gdup).unwrap();
    assert!(has_pt(&mg, target_pt), "GLB welded dup vertex did not protect surviving vertex");
    // Locking unreferenced GLB vertex `orig_nv` -> exit 2
    let c_gunref = sub.join("c_gunref.json");
    std::fs::write(&c_gunref, format!(r#"{{"version":1,"locked_vertices":[{orig_nv}]}}"#)).unwrap();
    let r = run_capped(&[&"decimate", &dup_glb, &"-o", &out_bad, &"--target-faces", &"40", &"--controls", &c_gunref]);
    assert_eq!(r.status.code(), Some(2));
    fails_with(&r, "not referenced by any face");
    assert!(!out_bad.exists());

    let _ = std::fs::remove_dir_all(&sub);
}

// ---------------------------------------------------------------------------------------------------------------------
// FYM-RM1: `remesh --target-faces N --guarded` reaches N where the default stalls above it (and exits 4 there, FYM-BH1);
// with --guarded non-manifold input is repaired first and `--no-repair` keeps the refusal (exit 2); without --guarded
// such input is refused as before RM1 (FYM-RM1f).
// ---------------------------------------------------------------------------------------------------------------------

/// FYM-D2's budget stress input as OBJ text: a noisy icosphere (5,120 faces, every vertex scaled by 1 +- 0.03) plus
/// 20 sub-resolution crumbs (icospheres of 20 faces), and optionally one fin triangle on a sphere edge (1 non-manifold
/// edge).
fn rm1_noisy_multipart_obj(fin: bool) -> String {
    use fymesher_core::primitives::icosphere;
    let mut m = icosphere(1.0, 4);
    for (i, p) in m.positions.iter_mut().enumerate() {
        let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let s = 1.0 + 0.03 * (((h >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0);
        *p = [p[0] * s, p[1] * s, p[2] * s];
    }
    for k in 0..20 {
        let crumb = icosphere(0.005, 0);
        let off = m.positions.len() as u32;
        m.positions.extend(crumb.positions.iter().map(|p| [p[0] + 2.0 + 0.05 * k as f64, p[1], p[2]]));
        m.triangles.extend(crumb.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    if fin {
        let [a, b, _] = m.triangles[0];
        let (pa, pb) = (m.positions[a as usize], m.positions[b as usize]);
        m.positions.push([(pa[0] + pb[0]) * 0.75, (pa[1] + pb[1]) * 0.75, (pa[2] + pb[2]) * 0.75]);
        let c = (m.positions.len() - 1) as u32;
        m.triangles.push([a, b, c]);
    }
    let mut s = String::new();
    for p in &m.positions {
        s.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
    }
    for t in &m.triangles {
        s.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
    }
    s
}

#[test]
fn rm1_remesh_guarded_lands_within_10pct_where_the_default_stalls() {
    let p = fixture("rm1_noisy_multipart.obj", &rm1_noisy_multipart_obj(false));
    let o = dir().join("rm1_budget_out.obj");
    let _ = std::fs::remove_file(&o);
    let out = run(&[&"remesh", &p, &"-o", &o, &"--target-faces", &"300", &"--guarded"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout JSON");
    let f = v["topology"]["faces"].as_u64().unwrap();
    assert!((270..=330).contains(&f), "--guarded: {f} faces for --target-faces 300 (want within 10 %)");
    assert_eq!(v["pipeline"], "guarded-budget", "{v}");
    assert_eq!(v["components_retired"].as_u64(), Some(20), "{v}");
    assert_eq!(v["topology"]["nonmanifold_edges"].as_u64(), Some(0), "{v}");
    // With re-runs disabled (--budget-iterations 0), the unguarded legacy remesher still stalls far above the budget
    // (exits 4 with no new members).
    let o2 = dir().join("rm1_budget_default_out.obj");
    let _ = std::fs::remove_file(&o2);
    let out2 = run(&[&"remesh", &p, &"-o", &o2, &"--target-faces", &"300", &"--budget-iterations", &"0"]);
    // FYM-BH1: the written miss exits 4 (output written, budget_missed in the report)
    assert_eq!(out2.status.code(), Some(4), "{}", String::from_utf8_lossy(&out2.stderr));
    assert!(o2.exists());
    let v2: serde_json::Value = serde_json::from_slice(&out2.stdout).expect("stdout JSON");
    assert_eq!(v2["budget_missed"], true, "{v2}");
    let f2 = v2["topology"]["faces"].as_u64().unwrap();
    assert!(f2 > 330, "default --budget-iterations 0: {f2} faces (the unguarded remesher stalls above 300 here)");
    assert!(
        v2.get("pipeline").is_none()
            && v2.get("repair").is_none()
            && v2.get("qem_trimmed").is_none()
            && v2.get("budget_recovery").is_none(),
        "{v2}"
    );
    // AGY-FIX283: without --guarded at default settings, the legacy loop still runs first and recovers after missing
    // budget (exit 0, budget_recovery recorded, --guarded pipeline/repair keys stay absent)
    let o2r = dir().join("rm1_budget_default_recovered.obj");
    let _ = std::fs::remove_file(&o2r);
    let out2r = run(&[&"remesh", &p, &"-o", &o2r, &"--target-faces", &"300"]);
    assert_eq!(out2r.status.code(), Some(0), "{}", String::from_utf8_lossy(&out2r.stderr));
    let v2r: serde_json::Value = serde_json::from_slice(&out2r.stdout).expect("stdout JSON");
    let f2r = v2r["topology"]["faces"].as_u64().unwrap();
    assert!((270..=330).contains(&f2r), "default recovered: {f2r} faces for --target-faces 300");
    assert_eq!(v2r["budget_recovery"]["adopted"], true, "{v2r}");
    assert_eq!(v2r["budget_recovery"]["components_retired"], 20, "{v2r}");
    assert!(v2r.get("pipeline").is_none() && v2r.get("repair").is_none(), "{v2r}");
    // --guarded is the face-budget remesh: without --target-faces it is refused
    let out3 = run(&[&"remesh", &p, &"-o", &o2, &"--target-rel", &"0.05", &"--guarded"]);
    fails_with(&out3, "--guarded needs --target-faces");
}

#[test]
fn rm1_remesh_guarded_repairs_nonmanifold_input_the_default_and_no_repair_refuse() {
    let p = fixture("rm1_fin.obj", &rm1_noisy_multipart_obj(true));
    let o = dir().join("rm1_fin_out.obj");
    let _ = std::fs::remove_file(&o);
    let out = run(&[&"remesh", &p, &"-o", &o, &"--target-faces", &"300", &"--guarded"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(o.exists());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout JSON");
    assert!(v["repair"]["nonmanifold_edges_found"].as_u64().unwrap() >= 1, "{v}");
    assert_eq!(v["topology"]["nonmanifold_edges"].as_u64(), Some(0), "{v}");
    let f = v["topology"]["faces"].as_u64().unwrap();
    assert!((270..=330).contains(&f), "{f} faces for --target-faces 300");
    // FYM-RM1f: the default (unguarded) remesher keeps the pre-RM1 refusal, nothing written
    let o3 = dir().join("rm1_fin_rel_out.obj");
    let _ = std::fs::remove_file(&o3);
    let out3 = run(&[&"remesh", &p, &"-o", &o3, &"--target-rel", &"0.05"]);
    assert_eq!(out3.status.code(), Some(2));
    fails_with(&out3, "run fymesher clean first");
    assert!(!o3.exists(), "no output may be written");
    // --no-repair: the pre-RM1 refusal, nothing written
    let o2 = dir().join("rm1_fin_norepair_out.obj");
    let _ = std::fs::remove_file(&o2);
    let out2 = run(&[&"remesh", &p, &"-o", &o2, &"--target-faces", &"300", &"--guarded", &"--no-repair"]);
    assert_eq!(out2.status.code(), Some(2));
    fails_with(&out2, "run fymesher clean first");
    assert!(!o2.exists(), "no output may be written");
}

/// A closed thin torus (R = 1, r = 0.05, 160 x 12 quads split in two) as OBJ text: at a small budget the tube is thinner
/// than the budget's edge, so the guarded remesh stalls above N and the final QEM trim has to run.
fn rm1_thin_torus_obj() -> String {
    let (nu, nv) = (160usize, 12usize);
    let mut s = String::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (std::f64::consts::TAU * i as f64 / nu as f64, std::f64::consts::TAU * j as f64 / nv as f64);
            let w = 1.0 + 0.05 * v.cos();
            s.push_str(&format!("v {} {} {}\n", w * u.cos(), w * u.sin(), 0.05 * v.sin()));
        }
    }
    for i in 0..nu {
        for j in 0..nv {
            let (a, b) = (i * nv + j + 1, ((i + 1) % nu) * nv + j + 1);
            let (c, d) = (((i + 1) % nu) * nv + (j + 1) % nv + 1, i * nv + (j + 1) % nv + 1);
            s.push_str(&format!("f {a} {b} {c}\nf {a} {c} {d}\n"));
        }
    }
    s
}

#[test]
fn rm1_remesh_guarded_runs_the_qem_trim_when_the_controller_stalls_above_n() {
    let p = fixture("rm1_thin_torus.obj", &rm1_thin_torus_obj());
    let o = dir().join("rm1_thin_torus_out.obj");
    let _ = std::fs::remove_file(&o);
    let out = run(&[&"remesh", &p, &"-o", &o, &"--target-faces", &"40", &"--guarded"]);
    // RM1 + FYM-BH1 (found by FYM-RM1f on the merged branch): the trim stops above 44 faces here (the link condition
    // keeps the thin tube), so the written miss exits 4 with budget_missed; the trim still ran
    assert_eq!(out.status.code(), Some(4), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(o.exists());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("stdout JSON");
    assert_eq!(v["budget_missed"], true, "{v}");
    assert_eq!(v["qem_trimmed"], true, "{v}");
    let runs = v["budget_runs"].as_array().unwrap();
    let f = v["topology"]["faces"].as_u64().unwrap();
    assert_eq!(runs.last().unwrap()[1].as_u64(), Some(f), "the trim is the last budget run: {v}");
    let before = runs[runs.len() - 2][1].as_u64().unwrap();
    assert!(f < before, "the QEM trim must remove faces: {before} -> {f}");
    assert_eq!(v["topology"]["nonmanifold_edges"].as_u64(), Some(0), "{v}");
}

/// FYM-FIX260: `info` reports the faces the weld drops (`topology.dropped_degenerate_faces`, omitted when 0).
#[test]
fn info_reports_dropped_degenerate_faces() {
    let d = std::env::temp_dir().join(format!("fym_fix260_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let tet = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 3\n";
    let info = |name: &str, extra: &str, weld: &str| {
        let p = d.join(name);
        std::fs::write(&p, format!("{tet}{extra}")).unwrap();
        let o = run(&[&"info", &p, &"--weld", &weld]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice::<serde_json::Value>(&o.stdout).unwrap()["topology"].clone()
    };
    let dropped = |t: &serde_json::Value| t.get("dropped_degenerate_faces").map(|v| v.as_u64().unwrap());
    let clean = info("clean.obj", "", "0");
    assert_eq!(dropped(&clean), None, "{clean}");
    for (name, extra, weld, n) in [
        ("repeat3.obj", "f 1 2 1 3\n", "0", 2), // a quad: both of its fan triangles repeat a vertex
        ("repeat2.obj", "f 1 2 2\n", "0", 1),
        ("both.obj", "f 1 2 1 3\nf 1 2 2\n", "0", 3),
        ("collapse.obj", "v 0 0 0.000001\nf 1 5 2\n", "0.001", 1), // dropped only by the tolerance weld
    ] {
        let t = info(name, extra, weld);
        assert_eq!(dropped(&t), Some(n), "{name}: {t}");
        assert_eq!(t["degenerate_faces"], 0, "{name}: counts the welded mesh");
    }
    std::fs::remove_dir_all(&d).ok();
}
