//! FYM-F1: the fixes for the third-model review of 2026-12-15 that are visible at the CLI.
//! - LC3: every subcommand that writes a mesh runs the WATERTIGHT RULE post-condition (`watertight_check`, exit 3,
//!   `--allow-open`); a table over `fymesher --help` fails when a new subcommand is not classified.
//! - LA1-2: `visibility` does not use a pre-pass result that is not clean (falls back to the input mesh).
//! - LA3-1: a closed stderr does not turn a healthy run into exit 101.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::{io, TriMesh};
use serde_json::Value;

type V3 = [f64; 3];

/// The CLI under test; `FYMESHER_BIN` pins a copied binary (the shared cargo target dir can be rewritten mid-test).
fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_f1_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cli_env(args: &[String], env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(bin());
    c.args(args).stdin(Stdio::null());
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().expect("spawn fymesher")
}

fn json_of(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("stdout is not JSON ({e}): {}\nstderr: {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    })
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// Subcommands that write a mesh, each run on `i` into its own directory under `root`:
/// (name, args, the written mesh files to load back).
fn writers(i: &Path, root: &Path) -> Vec<(&'static str, Vec<String>, Vec<PathBuf>)> {
    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|x| x.to_string()).collect()
    }
    let i = s(i);
    let d = |k: usize| {
        let d = root.join(format!("w{k}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    };
    let (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9) = (d(0), d(1), d(2), d(3), d(4), d(5), d(6), d(7), d(8), d(9));
    let d10 = d(10);
    // FYM-BK6: bake refuses --high and --low naming one file, so --low is a copy of the input
    let low10 = d10.join(format!("low.{}", std::path::Path::new(&i).extension().and_then(|e| e.to_str()).unwrap_or("obj")));
    if std::path::Path::new(&i).exists() {
        std::fs::copy(&i, &low10).unwrap();
    }
    let low10 = s(&low10);
    vec![
        ("decimate", v(&["decimate", &i, "-o", &s(&d0.join("o.obj")), "--target-faces", "300"]), vec![d0.join("o.obj")]),
        ("remesh", v(&["remesh", &i, "-o", &s(&d1.join("o.obj")), "--target-faces", "600"]), vec![d1.join("o.obj")]),
        // FYM-STR2 (FYM-AOA2 D): quad and run list their real output files (they passed `vec![]`)
        ("quad", v(&["quad", &i, "--out", &s(&d2.join("q")), "--budgets", "600"]), vec![d2.join("q").join("lod0_v01.glb")]),
        ("clean", v(&["clean", &i, "-o", &s(&d3.join("o.obj"))]), vec![d3.join("o.obj")]),
        ("visibility", v(&["visibility", &i, "-o", &s(&d4.join("o.obj"))]), vec![d4.join("o.obj")]),
        ("visibility", v(&["visibility", &i, "--glb", &s(&d5.join("v.glb"))]), vec![d5.join("v.glb")]),
        ("voxel", v(&["voxel", &i, "-o", &s(&d6.join("o.glb")), "--cell", "0.1", "--no-project"]), vec![d6.join("o.glb")]),
        ("uv", v(&["uv", &i, "-o", &s(&d7.join("o.obj"))]), vec![d7.join("o.obj")]),
        ("field", v(&["field", &i, "--out", &s(&d8.join("f")), "--predecimate", "600"]), vec![d8.join("f").join("work.glb")]),
        ("run", v(&["run", "builtin:decimate", &i, "-o", &s(&d9.join("r"))]), vec![d9.join("r").join("out.glb")]),
        // FYM-BK3v: bake writes low_baked.glb (the --low mesh with UVs and the baked material)
        (
            "bake",
            v(&["bake", "--high", &i, "--low", &low10, "-o", &s(&d10.join("b")), "--size", "64", "--maps", "normal", "--auto-unwrap"]),
            vec![d10.join("b").join("low_baked.glb")],
        ),
    ]
}

/// Subcommands that write no mesh, or one that is open by design, with the reason.
const NOT_WRITERS: &[(&str, &str)] = &[
    ("info", "report only"),
    ("diagnose", "--mark writes the defect neighbourhoods only: a selection of faces, open by design, not a result mesh"),
    ("features", "--dump writes feature edges as JSON"),
    ("guide-check", "report only"),
    ("dist", "report only"),
    ("score", "report only"),
    ("validate-guides", "report only"),
    ("mirror-asym", "report only"),
    ("bench-score", "report only"),
    ("bench", "benchmark harness over a spec of props and arms: its per-arm meshes are measurement artefacts (FYM-F1 open question)"),
    ("modules", "lists modules"),
    ("recipes", "lists recipes"),
    ("help", "help text"),
];

fn subcommands() -> Vec<String> {
    let o = cli_env(&["--help".to_string()], &[]);
    let t = String::from_utf8_lossy(&o.stdout).to_string();
    let mut in_cmds = false;
    let mut names = Vec::new();
    for l in t.lines() {
        if l.trim_end() == "Commands:" {
            in_cmds = true;
            continue;
        }
        if in_cmds {
            if !l.starts_with("  ") {
                break;
            }
            if let Some(n) = l.split_whitespace().next() {
                if !l.starts_with("   ") {
                    names.push(n.to_string());
                }
            }
        }
    }
    assert!(names.len() > 10, "could not read the subcommand list: {t}");
    names
}

#[test]
fn f1_every_subcommand_is_classified_as_mesh_writer_or_not() {
    let root = test_dir("classify");
    let w: Vec<&str> = writers(&root.join("in.obj"), &root).iter().map(|x| x.0).collect();
    let n: HashMap<&str, &str> = NOT_WRITERS.iter().copied().collect();
    let found = subcommands();
    // FYM-F3 (LD1-N2): the reverse direction: every classified name must be parsed out of `--help`, so a help format
    // change that shrinks the parsed list cannot vacate the guarantee ("help" is clap's own entry)
    for k in w.iter().chain(n.keys()) {
        assert!(found.iter().any(|c| c == k), "classified subcommand `{k}` was not found in `--help` (parser broken?): {found:?}");
    }
    for c in found {
        assert!(
            w.contains(&c.as_str()) || n.contains_key(c.as_str()),
            "subcommand `{c}` is new: add it to writers() (with the WATERTIGHT RULE post-condition wired) or to NOT_WRITERS with the reason"
        );
    }
}

/// FYM-STR2 E9: the face count a writer's JSON report gives for the file it wrote (`args` tells the two visibility
/// rows apart only by output; both report `faces`).
fn reported_faces(name: &str, j: &Value) -> Option<u64> {
    let p = match name {
        "decimate" | "remesh" | "voxel" => "/topology/faces",
        "quad" => "/lods/0/tris",
        "clean" => "/tris_out",
        "visibility" | "uv" | "field" => "/faces",
        "run" => "/faces_out",
        "bake" => "/low_faces",
        _ => return None,
    };
    j.pointer(p).and_then(Value::as_u64)
}

/// Without the hook: every mesh writer reports `watertight_check`, exits 3 exactly when it opened the closed input,
/// and a file it calls watertight loads back watertight. FYM-STR2 E9: the report's face count equals the face count
/// of the written file, for every writer (a report that describes another mesh than the file is caught here).
#[test]
fn f1_every_mesh_writer_reports_the_watertight_check() {
    let root = test_dir("wt_all");
    let inp = root.join("in.obj");
    io::save(&inp, &icosphere(1.0, 3)).unwrap();
    for (name, args, files) in writers(&inp, &root) {
        let o = cli_env(&args, &[]);
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        assert!(matches!(o.status.code(), Some(0) | Some(3)), "{args:?}: exit {:?}: {err}", o.status.code());
        let j = json_of(&o);
        let w = &j["watertight_check"];
        assert!(w.is_object(), "{args:?}: no watertight_check in the JSON: {j}");
        assert_eq!(w["input_watertight"], true, "{args:?}: {w}");
        assert_eq!(o.status.code() == Some(3), w["opened"].as_bool().unwrap(), "{args:?}: exit vs opened: {w} {err}");
        assert!(!files.is_empty(), "{args:?}: every writer row lists the mesh it writes");
        for p in files {
            assert!(p.exists(), "{args:?}: {} not written", p.display());
            let m: TriMesh = io::load(&p).unwrap();
            if w["watertight"] == true {
                assert!(topo_summary(&m).watertight, "{args:?}: {} reported watertight but is not", p.display());
            }
            let rf = reported_faces(name, &j).unwrap_or_else(|| panic!("{args:?}: no face count in the report: {j}"));
            assert_eq!(rf, m.n_faces() as u64, "{args:?}: the report's face count is not the file's ({})", p.display());
        }
    }
}

/// With the debug hook that reports every checked output as open: every mesh writer exits 3 (the file is written),
/// and `--allow-open` turns that into exit 0. A writer that skips the check exits 0 here.
#[test]
#[cfg_attr(not(debug_assertions), ignore = "uses FYMESHER_DEBUG_TEST_FORCE_OPEN, compiled only under cfg(debug_assertions)")]
fn f1_every_mesh_writer_exits_3_when_its_output_is_forced_open() {
    let root = test_dir("wt_forced");
    let inp = root.join("in.obj");
    io::save(&inp, &icosphere(1.0, 3)).unwrap();
    let env = [("FYMESHER_DEBUG_TEST_FORCE_OPEN", "1")];
    let allow_root = root.join("allow");
    let allow = writers(&inp, &allow_root);
    for ((_, args, files), (_, mut args2, _)) in writers(&inp, &root).into_iter().zip(allow) {
        let o = cli_env(&args, &env);
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        assert_eq!(o.status.code(), Some(3), "{args:?}: a forced-open output must exit 3 (is the check wired?): {err}");
        let w = &json_of(&o)["watertight_check"];
        assert_eq!((w["opened"].as_bool(), w["allow_open"].as_bool()), (Some(true), Some(false)), "{args:?}: {w}");
        for p in &files {
            assert!(p.exists(), "{args:?}: the output is written also on exit 3: {}", p.display());
        }
        args2.push("--allow-open".into());
        let o = cli_env(&args2, &env);
        assert_eq!(o.status.code(), Some(0), "{args2:?}: {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(json_of(&o)["watertight_check"]["allow_open"], true, "{args2:?}");
    }
}

/// FYM-F3 (LD1-N1): `quad` writes `work_v01.glb` too, and that mesh goes through the same check as every LOD:
/// forced open, the checked count is the LODs plus the working copy (2 for one budget), and with `--work` (no
/// working copy written) it is the LODs alone.
#[test]
#[cfg_attr(not(debug_assertions), ignore = "uses FYMESHER_DEBUG_TEST_FORCE_OPEN, compiled only under cfg(debug_assertions)")]
fn f3_quad_checks_the_working_copy_it_writes() {
    let root = test_dir("f3_quad_work");
    let inp = root.join("in.obj");
    io::save(&inp, &icosphere(1.0, 3)).unwrap();
    let env = [("FYMESHER_DEBUG_TEST_FORCE_OPEN", "1")];
    let args = |out: &str| -> Vec<String> { ["quad", inp.to_str().unwrap(), "--out", out, "--budgets", "600", "--allow-open"].map(String::from).to_vec() };
    let o1 = root.join("q1");
    let o = cli_env(&args(o1.to_str().unwrap()), &env);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(json_of(&o)["watertight_check"]["meshes_checked"], 2, "1 LOD + work_v01.glb");
    let o2 = root.join("q2");
    let mut a = args(o2.to_str().unwrap());
    a.extend(["--work".into(), o1.join("work_v01.glb").to_str().unwrap().into()]);
    let o = cli_env(&a, &env);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(json_of(&o)["watertight_check"]["meshes_checked"], 1, "--work: no working copy is written, only the LOD");
}

// ------------------------------------------------------------------------------------------- LA1-2 visibility

/// The n x n split unit cube (outward), exact shared vertices.
fn split_cube(n: usize) -> TriMesh {
    split_hex([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.], [0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]], n)
}

/// A hexahedron (corners: bit0 = x, bit1 = y, bit2 = z) with each side split n x n (bilinear), outward faces.
fn split_hex(corners: [V3; 8], n: usize) -> TriMesh {
    let quad_faces: [[usize; 4]; 6] = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let mut pos: Vec<V3> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut map: HashMap<[i64; 3], u32> = HashMap::new();
    for q in quad_faces {
        let (p00, p10, p11, p01) = (corners[q[0]], corners[q[1]], corners[q[2]], corners[q[3]]);
        let mut id = |p: V3, pos: &mut Vec<V3>| -> u32 {
            let k = [(p[0] * 1e12).round() as i64, (p[1] * 1e12).round() as i64, (p[2] * 1e12).round() as i64];
            *map.entry(k).or_insert_with(|| {
                pos.push(p);
                (pos.len() - 1) as u32
            })
        };
        let at = |i: usize, j: usize| -> V3 {
            let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
            std::array::from_fn(|k| (1.0 - u) * (1.0 - v) * p00[k] + u * (1.0 - v) * p10[k] + u * v * p11[k] + (1.0 - u) * v * p01[k])
        };
        for j in 0..n {
            for i in 0..n {
                let (a, b, c, d) = (id(at(i, j), &mut pos), id(at(i + 1, j), &mut pos), id(at(i + 1, j + 1), &mut pos), id(at(i, j + 1), &mut pos));
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
    }
    TriMesh::new(pos, tris)
}

/// The FYM-P5v weld-check fixture (core prepass.rs `p5v_weld_check_repairs_coincident_cell_representatives`): two
/// mirror V-ridge frustums whose cell representatives coincide on the grid plane x = 0.80 at cell size 0.40 (no
/// crease split, clamp box = the cell, as in that test), so without the weld check the reduced mesh has non-manifold
/// edges although the input is watertight.
fn mirror_frustums() -> TriMesh {
    let mut m = split_cube(2);
    for p in &mut m.positions {
        *p = [p[0] * 0.02, p[1] * 0.02, p[2] * 0.02];
    }
    let left = split_hex(
        [[0.05, 0.05, 0.05], [0.79, 0.58, 0.45], [0.05, 1.15, 0.05], [0.79, 0.62, 0.45], [0.05, 0.05, 1.55], [0.79, 0.58, 1.15], [0.05, 1.15, 1.55], [0.79, 0.62, 1.15]],
        24,
    );
    let off = m.positions.len() as u32;
    m.positions.extend_from_slice(&left.positions);
    m.triangles.extend(left.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let off = m.positions.len() as u32;
    m.positions.extend(left.positions.iter().map(|p| [1.60 - p[0], p[1], p[2]]));
    m.triangles.extend(left.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
    m
}

#[test]
fn f1_visibility_falls_back_to_the_input_when_the_prepass_result_is_not_clean() {
    let d = test_dir("vis_fallback");
    let inp = d.join("in.obj");
    let m = mirror_frustums();
    assert!(topo_summary(&m).watertight);
    io::save(&inp, &m).unwrap();
    let n_in = m.n_faces();
    let base = |extra: &[&str]| -> Vec<String> {
        let mut a: Vec<String> = ["visibility", &s(&inp), "--dirs", "16", "--prepass", "on", "--prepass-faces", "1", "--prepass-cell-size", "0.4", "--prepass-crease-deg", "0", "--prepass-clamp", "1"]
            .iter()
            .map(|x| x.to_string())
            .collect();
        a.extend(extra.iter().map(|x| x.to_string()));
        a
    };
    // clean pre-pass (weld check on): the reduced mesh is used, as before
    let o = cli_env(&base(&[]), &[]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    assert_eq!(j["prepass"]["ran"], true, "{j}");
    assert!(j["prepass"].get("fallback").is_none(), "{j}");
    assert!((j["faces"].as_u64().unwrap() as usize) < n_in, "{j}");
    // not clean (weld check off: non-manifold ridge edges): the summary comes from the input mesh, one stderr note
    let o = cli_env(&base(&["--prepass-no-weld-check"]), &[]);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(0), "{err}");
    let j = json_of(&o);
    assert_eq!(j["prepass"]["ran"], true, "{j}");
    assert!(j["prepass"]["fallback"].as_str().is_some_and(|w| w.contains("non-manifold")), "{j}");
    assert_eq!(j["faces"].as_u64().unwrap() as usize, n_in, "{j}");
    assert!(err.contains("not clean"), "{err}");
    // the same summary as the direct path
    let direct: Vec<String> = ["visibility", &s(&inp), "--dirs", "16", "--prepass", "off"].iter().map(|x| x.to_string()).collect();
    let od = cli_env(&direct, &[]);
    assert_eq!(json_of(&od)["hidden_share"], j["hidden_share"]);
    // per-face outputs refer to the input faces
    let sc = d.join("scores.json");
    let o = cli_env(&base(&["--prepass-no-weld-check", "--scores", &s(&sc)]), &[]);
    assert_eq!(o.status.code(), Some(0));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&sc).unwrap()).unwrap();
    assert_eq!(doc["face_order"], "input", "{doc}");
    assert_eq!(doc["faces"].as_u64().unwrap() as usize, n_in);
}

// ------------------------------------------------------------------------------------------- LA3-1 stderr

#[test]
fn f1_closed_stderr_keeps_the_real_exit_code() {
    let d = test_dir("stderr");
    let inp = d.join("in.obj");
    io::save(&inp, &icosphere(1.0, 4)).unwrap();
    let args = |out: &str| -> Vec<String> {
        ["decimate", &s(&inp), "-o", &s(&d.join(out)), "--target-faces", "300", "--prepass", "on", "--prepass-faces", "2000"]
            .iter()
            .map(|x| x.to_string())
            .collect()
    };
    // reference run: stderr read normally; the pre-pass note is a stderr line of a healthy run
    let o = cli_env(&args("a.obj"), &[]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("pre-pass reduced"));
    // the reader of stderr is gone before the first line (`2>&1 | head -c 0`): every stderr write hits EPIPE
    let mut child = Command::new(bin())
        .args(args("b.obj"))
        .env("FYMESHER_DEBUG_TEST_STALL_MS", "300")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    let o = child.wait_with_output().unwrap();
    assert_eq!(o.status.code(), Some(0), "a closed stderr changed the exit code; stdout: {}", String::from_utf8_lossy(&o.stdout));
    let j = json_of(&o);
    assert_eq!(j["watertight_check"]["watertight"], true, "{j}");
    assert!(d.join("b.obj").exists());
}
