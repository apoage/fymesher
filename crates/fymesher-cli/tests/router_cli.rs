//! FYM-L1b-3: CLI integration tests for `fymesher modules`, `fymesher recipes` and `fymesher run`:
//! - module listing (`modules`, `modules --json`, `--kind`, `--class`);
//! - recipe listing (`recipes`, `recipes --json`);
//! - determinism (`RAYON_NUM_THREADS=1` vs `16` byte-identical output files and normalized `run.json`);
//! - hostile recipes & invocations (>= 20 cases: one-line `fymesher: ...` stderr + exit 2, never 101 / 134, inputs
//!   untouched).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

const CUBE_OBJ: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("router_cli_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

fn run_cli_threads(args: &[&str], threads: usize) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(args)
        .env("RAYON_NUM_THREADS", threads.to_string())
        .output()
        .unwrap()
}

fn strip_volatile(v: &mut Value) {
    const VOL: &[&str] = &[
        "seconds",
        "peak_rss_mb",
        "seconds_total",
        "seconds_constraints",
        "seconds_assemble",
        "seconds_factor",
        "seconds_solve",
        "seconds_smooth",
        "seconds_position",
        "seconds_extract",
        "seconds_field",
        "seconds_work",
        "seconds_features",
        "seconds_predecimate",
        "load_seconds",
        "solve_seconds",
        "timing",
    ];
    match v {
        Value::Object(m) => {
            for (k, val) in m.iter_mut() {
                if VOL.contains(&k.as_str()) {
                    *val = Value::Null;
                } else {
                    strip_volatile(val);
                }
            }
        }
        Value::Array(a) => {
            for x in a {
                strip_volatile(x);
            }
        }
        _ => {}
    }
}

fn assert_hostile_exit_2(case_name: &str, out: &Output, needle: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let code = out.status.code();
    assert_eq!(code, Some(2), "[{case_name}] expected exit 2, got {code:?}; stderr={stderr:?}; stdout={stdout:?}");
    assert_ne!(code, Some(101), "[{case_name}] panicked");
    assert_ne!(code, Some(134), "[{case_name}] aborted");
    assert!(
        !stderr.contains("panicked") && !stderr.contains("RUST_BACKTRACE") && !stderr.contains("stack backtrace"),
        "[{case_name}] panic noise on stderr: {stderr}"
    );
    assert!(
        !stderr.contains("Os {") && !stderr.contains("Error {"),
        "[{case_name}] Rust Debug dump on stderr: {stderr}"
    );
    let non_empty: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(non_empty.len(), 1, "[{case_name}] stderr must be strictly ONE line, got: {stderr:?}");
    assert!(non_empty[0].starts_with("fymesher: "), "[{case_name}] stderr must start with 'fymesher: ': {stderr:?}");
    assert!(
        non_empty[0].contains(needle),
        "[{case_name}] expected {needle:?} in stderr line {:?}",
        non_empty[0]
    );
}

#[test]
fn modules_and_recipes_subcommands_list_contracts_and_filter() {
    // the CLI's registry: builtin, plus quad.quadriflow with --features quadriflow (FYM-QF2)
    #[cfg(not(feature = "quadriflow"))]
    let reg = fymesher_core::Registry::builtin();
    #[cfg(feature = "quadriflow")]
    let reg = fymesher_core::Registry::builtin()
        .with(&fymesher_quadriflow::MODULES)
        .with_io(&[], &fymesher_quadriflow::WRITERS);
    let expected_ids: Vec<&str> = reg.iter().map(|m| m.info().id).collect();
    let expected_mod_count = expected_ids.len();
    assert!(expected_mod_count > 0);
    let expected_tr: Vec<&str> = reg
        .iter()
        .filter(|m| m.info().kind == fymesher_core::module::ModuleKind::Transform)
        .map(|m| m.info().id)
        .collect();
    let expected_ds: Vec<&str> = reg
        .iter()
        .filter(|m| m.info().classes.contains(&fymesher_core::module::ProblemClass::DoubleShellGenerated))
        .map(|m| m.info().id)
        .collect();
    let expected_rec_count = fymesher_core::router::builtin_recipes().len();
    assert!(expected_rec_count > 0);

    // 1. `fymesher modules --json`: silent stderr, full sorted JSON on stdout
    let o = run_cli(&["modules", "--json"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(o.stderr.is_empty(), "modules --json must keep stderr empty: {}", String::from_utf8_lossy(&o.stderr));
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    let mods = j["modules"].as_array().unwrap();
    assert_eq!(mods.len(), expected_mod_count);
    assert_eq!(j["count"], expected_mod_count);
    let ids: Vec<&str> = mods.iter().map(|m| m["id"].as_str().unwrap()).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(ids, sorted);
    assert_eq!(ids, expected_ids);
    for m in mods {
        for k in ["id", "version", "kind", "classes", "licence", "connectivity", "determinism", "cost", "params", "inputs", "provides"] {
            assert!(m.get(k).is_some(), "module {} lacks key {k}", m["id"]);
        }
    }
    assert_eq!(j["loaders"].as_array().unwrap().len(), reg.loaders().count());
    assert_eq!(j["writers"].as_array().unwrap().len(), reg.writers().count());

    // 2. `fymesher modules` without `--json`: prints human summary on stderr and JSON on stdout
    let o_human = run_cli(&["modules"]);
    assert!(o_human.status.success());
    assert!(String::from_utf8_lossy(&o_human.stderr).contains("clean.t210"));
    let j_human: Value = serde_json::from_slice(&o_human.stdout).unwrap();
    assert_eq!(j_human["count"], expected_mod_count);

    // 3. `--kind` and `--class` filters
    let o_tr = run_cli(&["modules", "--json", "--kind", "transform"]);
    assert!(o_tr.status.success());
    let j_tr: Value = serde_json::from_slice(&o_tr.stdout).unwrap();
    let tr_ids: Vec<&str> = j_tr["modules"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(tr_ids, expected_tr);
    for required in [
        "clean.t210",
        "cull.crumbs",
        "cull.hidden_components",
        "decimate.qem",
        "decimate.qem_multipart",
        "decimate.qem_vis",
        "decimate.work",
        "quad.route_a",
        "remesh.tri",
        "topo.drop_hidden",
        "topo.split_pinch",
        "voxel.remesh",
    ] {
        assert!(tr_ids.contains(&required), "missing transform module {required}");
    }

    let o_ds = run_cli(&["modules", "--json", "--class", "double-shell-generated"]);
    assert!(o_ds.status.success());
    let j_ds: Value = serde_json::from_slice(&o_ds.stdout).unwrap();
    let ds_ids: Vec<&str> = j_ds["modules"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ds_ids, expected_ds);
    for required in [
        "analysis.visibility",
        "clean.t210",
        "cull.hidden_components",
        "decimate.qem_multipart",
        "decimate.qem_vis",
        "topo.drop_hidden",
        "voxel.remesh",
    ] {
        assert!(ds_ids.contains(&required), "missing double-shell-generated module {required}");
    }

    // 4. `fymesher recipes --json` and `fymesher recipes`
    let o_rec = run_cli(&["recipes", "--json"]);
    assert!(o_rec.status.success());
    assert!(o_rec.stderr.is_empty());
    let j_rec: Value = serde_json::from_slice(&o_rec.stdout).unwrap();
    assert_eq!(j_rec["recipes"].as_array().unwrap().len(), expected_rec_count);
    assert_eq!(j_rec["count"], expected_rec_count);
    let rec_ids: Vec<&str> = j_rec["recipes"].as_array().unwrap().iter().map(|r| r["id"].as_str().unwrap()).collect();
    assert!(
        rec_ids.contains(&"clean")
            && rec_ids.contains(&"decimate")
            && rec_ids.contains(&"decimate-vis")
            && rec_ids.contains(&"game-multipart")
            && rec_ids.contains(&"visibility")
            && rec_ids.contains(&"remesh")
            && rec_ids.contains(&"remesh-budget")
            && rec_ids.contains(&"field")
            && rec_ids.contains(&"field-predec")
            && rec_ids.contains(&"quad")
    );

    let o_rec_h = run_cli(&["recipes"]);
    assert!(o_rec_h.status.success());
    assert!(String::from_utf8_lossy(&o_rec_h.stderr).contains("builtin:clean"));
}

#[test]
fn run_determinism_1_vs_16_threads_byte_identical() {
    let d = test_dir("det_1_16");
    let mesh_path = d.join("dshell.glb");
    let outer = fymesher_core::primitives::icosphere(1.0, 3);
    let inner = fymesher_core::primitives::icosphere(0.95, 3);
    let mut combined = outer.clone();
    let off = combined.positions.len() as u32;
    combined.positions.extend_from_slice(&inner.positions);
    combined.triangles.extend(inner.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    fymesher_core::io::save_glb(&mesh_path, &combined).unwrap();

    // Multi-step pipeline exercising clean -> voting features -> QEM decimate (bound to creases) -> visibility -> info
    // + surface, scores, visibility_glb and features saves.
    let pipeline_path = d.join("pipeline.json");
    std::fs::write(
        &pipeline_path,
        r#"{
            "recipe": 1,
            "id": "full-linear-det",
            "budget": { "tris": 320 },
            "load": { "weld": { "mode": "raw" } },
            "steps": [
                { "do": "run", "id": "clean", "module": "clean.t210", "params": { "passes": 2 } },
                { "do": "run", "id": "feat", "module": "features.voting" },
                { "do": "save", "path": "features.json", "what": "features" },
                { "do": "run", "id": "dec", "module": "decimate.qem", "params": { "target_faces": "$budget.tris" }, "inputs": { "creases": "feat" } },
                { "do": "run", "id": "vis", "module": "analysis.visibility", "params": { "dirs": 32 } },
                { "do": "save", "path": "scores.json", "what": "scores" },
                { "do": "save", "path": "vis.glb", "what": "visibility_glb" },
                { "do": "save", "path": "out.glb" },
                { "do": "run", "id": "info", "module": "metric.info" }
            ]
        }"#,
    )
    .unwrap();

    let o1 = d.join("t1");
    let o16 = d.join("t16");
    let r1 = run_cli_threads(
        &["run", pipeline_path.to_str().unwrap(), mesh_path.to_str().unwrap(), "-o", o1.to_str().unwrap(), "--provenance", "generated"],
        1,
    );
    assert!(r1.status.success(), "1 thread failed: {}", String::from_utf8_lossy(&r1.stderr));
    let r16 = run_cli_threads(
        &["run", pipeline_path.to_str().unwrap(), mesh_path.to_str().unwrap(), "-o", o16.to_str().unwrap(), "--provenance", "generated"],
        16,
    );
    assert!(r16.status.success(), "16 threads failed: {}", String::from_utf8_lossy(&r16.stderr));

    for rel in ["out.glb", "vis.glb", "scores.json", "features.json"] {
        let b1 = std::fs::read(o1.join(rel)).unwrap();
        let b16 = std::fs::read(o16.join(rel)).unwrap();
        assert_eq!(b1, b16, "{rel} differed between RAYON_NUM_THREADS=1 and 16");
    }

    let mut j1: Value = serde_json::from_slice(&std::fs::read(o1.join("run.json")).unwrap()).unwrap();
    let mut j16: Value = serde_json::from_slice(&std::fs::read(o16.join("run.json")).unwrap()).unwrap();
    strip_volatile(&mut j1);
    strip_volatile(&mut j16);
    assert_eq!(j1, j16, "run.json differed between RAYON_NUM_THREADS=1 and 16");

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn hostile_recipes_and_invocations_give_one_line_and_exit_2() {
    let d = test_dir("hostile");
    let cube_path = d.join("cube.obj");
    std::fs::write(&cube_path, CUBE_OBJ).unwrap();
    let cube_s = cube_path.to_str().unwrap();

    let write_rec = |name: &str, body: &str| -> String {
        let p = d.join(name);
        std::fs::write(&p, body).unwrap();
        p.to_str().unwrap().to_string()
    };

    // 10 MB recipe file
    let big_rec = d.join("ten_mb.json");
    std::fs::File::create(&big_rec).unwrap().set_len(10 * 1024 * 1024).unwrap();

    // Deeply nested JSON recipe (> 64 levels)
    let deep_rec = write_rec("deep.json", &format!("{}{}", "[".repeat(90), "]".repeat(90)));
    let empty_rec = write_rec("empty.json", "   \n ");
    let bad_json_rec = write_rec("bad_json.json", "{not_json");
    let bad_ver_rec = write_rec(
        "bad_ver.json",
        r#"{"recipe": 2, "id": "v2", "steps": [{"do": "run", "id": "c", "module": "clean.t210"}]}"#,
    );
    let no_steps_rec = write_rec("no_steps.json", r#"{"recipe": 1, "id": "empty-steps", "steps": []}"#);
    let unknown_mod_rec = write_rec(
        "unknown_mod.json",
        r#"{"recipe": 1, "id": "um", "steps": [{"do": "run", "id": "s", "module": "no.such_module"}]}"#,
    );
    let self_cycle_rec = write_rec(
        "self_cycle.json",
        r#"{"recipe": 1, "id": "sc", "steps": [{"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "d"}}]}"#,
    );
    let forward_cycle_rec = write_rec(
        "fwd_cycle.json",
        r#"{"recipe": 1, "id": "fc", "steps": [
            {"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "f"}},
            {"do": "run", "id": "f", "module": "features.dihedral"}
        ]}"#,
    );
    let missing_bind_rec = write_rec(
        "missing_bind.json",
        r#"{"recipe": 1, "id": "mb", "steps": [{"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "ghost"}}]}"#,
    );
    let wrong_kind_rec = write_rec(
        "wrong_kind.json",
        r#"{"recipe": 1, "id": "wk", "steps": [
            {"do": "run", "id": "v", "module": "analysis.visibility"},
            {"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "v"}}
        ]}"#,
    );
    let stale_bind_rec = write_rec(
        "stale_bind.json",
        r#"{"recipe": 1, "id": "sb", "steps": [
            {"do": "run", "id": "f", "module": "features.dihedral"},
            {"do": "run", "id": "c", "module": "clean.t210"},
            {"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "f"}}
        ]}"#,
    );
    let oob_params_rec = write_rec(
        "oob_params.json",
        r#"{"recipe": 1, "id": "oob", "steps": [{"do": "run", "id": "c", "module": "clean.t210", "params": {"k1": 99999}}]}"#,
    );

    // Input inside output directory that would be overwritten by `Step::Save` `out.glb`
    let sub_dir = d.join("sub_collision");
    std::fs::create_dir_all(&sub_dir).unwrap();
    let sub_input = sub_dir.join("out.glb");
    fymesher_core::io::save_glb(&sub_input, &fymesher_core::primitives::cube()).unwrap();
    let sub_input_bytes = std::fs::read(&sub_input).unwrap();

    let out_unused = d.join("out_never");
    let out_s = out_unused.to_str().unwrap();
    let missing_mesh = d.join("no_such_mesh.obj");
    let missing_rec = d.join("no_such_recipe.json");

    let cases: Vec<(&str, Vec<&str>, &str)> = vec![
        ("1_unknown_builtin", vec!["run", "builtin:no_such_recipe", cube_s, "-o", out_s], "unknown builtin recipe"),
        ("2_empty_builtin", vec!["run", "builtin:", cube_s, "-o", out_s], "empty builtin recipe name"),
        ("3_missing_recipe_file", vec!["run", missing_rec.to_str().unwrap(), cube_s, "-o", out_s], "not found"),
        ("4_empty_recipe", vec!["run", &empty_rec, cube_s, "-o", out_s], "recipe is empty"),
        ("5_malformed_json", vec!["run", &bad_json_rec, cube_s, "-o", out_s], "invalid recipe JSON"),
        ("6_10mb_recipe", vec!["run", big_rec.to_str().unwrap(), cube_s, "-o", out_s], "above the 1048576 byte limit"),
        ("7_deep_nesting", vec!["run", &deep_rec, cube_s, "-o", out_s], "nesting depth"),
        ("8_bad_version", vec!["run", &bad_ver_rec, cube_s, "-o", out_s], "unsupported recipe format version"),
        ("9_empty_steps", vec!["run", &no_steps_rec, cube_s, "-o", out_s], "has no steps"),
        ("10_unknown_module", vec!["run", &unknown_mod_rec, cube_s, "-o", out_s], "unknown module no.such_module"),
        ("11_self_cycle", vec!["run", &self_cycle_rec, cube_s, "-o", out_s], "binds to itself"),
        ("12_forward_cycle", vec!["run", &forward_cycle_rec, cube_s, "-o", out_s], "binds to later step"),
        ("13_missing_binding", vec!["run", &missing_bind_rec, cube_s, "-o", out_s], "binds to unknown step"),
        ("14_wrong_kind", vec!["run", &wrong_kind_rec, cube_s, "-o", out_s], "wants Features"),
        ("15_stale_binding", vec!["run", &stale_bind_rec, cube_s, "-o", out_s], "is stale"),
        ("16_params_oob_json", vec!["run", &oob_params_rec, cube_s, "-o", out_s], "above the maximum 4096"),
        ("17_params_oob_set", vec!["run", "builtin:visibility", cube_s, "-o", out_s, "--set", "vis.dirs=99999"], "2..=4096"),
        ("18_out_is_input_file", vec!["run", "builtin:clean", cube_s, "-o", cube_s], "is a file"),
        (
            "19_save_overwrites_input",
            vec!["run", "builtin:clean", sub_input.to_str().unwrap(), "-o", sub_dir.to_str().unwrap()],
            "output path is the input file",
        ),
        ("20_missing_input_mesh", vec!["run", "builtin:info", missing_mesh.to_str().unwrap(), "-o", out_s], "not found"),
        ("21_save_path_traversal", vec!["run", "builtin:info", cube_s, "-o", out_s, "--save", "../escape.glb"], "no '..'"),
        ("22_non_finite_weld", vec!["run", "builtin:info", cube_s, "-o", out_s, "--weld", "inf"], "--weld must be finite"),
        ("23_invalid_modules_kind", vec!["modules", "--kind", "bogus"], "--kind 'bogus'"),
        ("24_invalid_modules_class", vec!["modules", "--class", "bogus"], "--class 'bogus'"),
    ];

    assert!(cases.len() >= 15);
    for (name, argv, needle) in &cases {
        let out = run_cli(argv);
        assert_hostile_exit_2(name, &out, needle);
    }

    assert_eq!(std::fs::read(&cube_path).unwrap(), CUBE_OBJ.as_bytes(), "input cube.obj was modified");
    assert_eq!(std::fs::read(&sub_input).unwrap(), sub_input_bytes, "input sub/out.glb was modified");
    assert!(!out_unused.exists(), "failed hostile invocations must not create --out directory");

    let _ = std::fs::remove_dir_all(&d);
}

// ---- REV-FYM-L1b3 fixes: a FIFO recipe path must not hang; run.json is reserved; a save onto a directory is refused
// before any work and names its path ----

#[cfg(unix)]
#[test]
fn rev_l1b3_fifo_recipe_is_one_line_exit_2_not_a_hang() {
    let d = test_dir("fifo");
    let fifo = d.join("r.json");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success(), "mkfifo");
    std::fs::write(d.join("in.obj"), CUBE_OBJ).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .arg("run")
        .arg(&fifo)
        .arg(d.join("in.obj"))
        .arg("-o")
        .arg(d.join("o"))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let t0 = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break Some(s);
        }
        if t0.elapsed() > std::time::Duration::from_secs(600) { // hang guard only, not a speed assertion
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let status = status.expect("fymesher run <fifo> hung for 600 s");
    let mut err = String::new();
    std::io::Read::read_to_string(child.stderr.as_mut().unwrap(), &mut err).unwrap();
    assert_eq!(status.code(), Some(2), "{err}");
    assert_eq!(err.trim_end().lines().count(), 1, "{err}");
    assert!(err.contains("not a regular file"), "{err}");
}

#[test]
fn rev_l1b3_save_onto_run_json_is_refused() {
    let d = test_dir("runjson");
    std::fs::write(d.join("in.obj"), CUBE_OBJ).unwrap();
    let in_s = d.join("in.obj").to_string_lossy().into_owned();
    let out_s = d.join("o").to_string_lossy().into_owned();
    let o = run_cli(&["run", "builtin:info", &in_s, "-o", &out_s, "--save", "report=run.json"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("run.json is written by the run itself"), "{err}");
}

#[test]
fn rev_l1b3_save_onto_a_directory_is_refused_before_work_and_names_the_path() {
    let d = test_dir("savedir");
    std::fs::write(d.join("in.obj"), CUBE_OBJ).unwrap();
    std::fs::create_dir_all(d.join("o").join("x.obj")).unwrap();
    let in_s = d.join("in.obj").to_string_lossy().into_owned();
    let out_s = d.join("o").to_string_lossy().into_owned();
    let o = run_cli(&["run", "builtin:clean", &in_s, "-o", &out_s, "--set", "out.path=x.obj"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("cannot write") && err.contains("x.obj"), "{err}");
    assert!(!d.join("o").join("run.json").exists(), "refused before any work");
}

// ---------------------------------------------------------------------------------------------------------------------
// FYM-L1b-4: 1 vs 16 thread determinism on 3 new recipes + >= 20 hostile CLI cases for remesh.tri, field.cross, quad.route_a
// ---------------------------------------------------------------------------------------------------------------------

fn run_cli_with_timeout(args: &[&str], timeout_secs: u64) -> Output {
    use std::io::Read as _;
    let mut child = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let t0 = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if t0.elapsed() > std::time::Duration::from_secs(timeout_secs) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("CLI hung (> {timeout_secs} s) on args: {args:?}");
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    };
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    if let Some(mut o) = child.stdout.take() {
        let _ = o.read_to_end(&mut stdout);
    }
    if let Some(mut e) = child.stderr.take() {
        let _ = e.read_to_end(&mut stderr);
    }
    Output { status, stdout, stderr }
}

fn assert_json_eq_ignoring_volatile_and_out_prefix(a_bytes: &[u8], a_pre: &str, b_bytes: &[u8], b_pre: &str, ctx: &str) {
    let a_str = String::from_utf8(a_bytes.to_vec()).unwrap().replace(a_pre, "<OUT>");
    let b_str = String::from_utf8(b_bytes.to_vec()).unwrap().replace(b_pre, "<OUT>");
    let mut va: Value = serde_json::from_str(&a_str).unwrap();
    let mut vb: Value = serde_json::from_str(&b_str).unwrap();
    strip_volatile(&mut va);
    strip_volatile(&mut vb);
    assert_eq!(va, vb, "{ctx}: normalized JSON differed between RAYON_NUM_THREADS=1 and 16");
}

#[test]
fn l1b4_determinism_1_vs_16_threads_on_three_new_recipes() {
    let d = test_dir("l1b4_det_1_16");
    let ico_path = d.join("ico3.glb");
    fymesher_core::io::save_glb(&ico_path, &fymesher_core::primitives::icosphere(1.0, 3)).unwrap();
    let ico_s = ico_path.to_str().unwrap();

    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let barrel_guides = repo.join("examples/guides/barrel_v01.json");
    let barrel_s = barrel_guides.to_str().unwrap();

    // Build cylinder matching barrel_v01.json
    let cyl_path = d.join("cyl.glb");
    {
        let (n, m, r, h) = (36usize, 18usize, 0.3f64, 1.0f64);
        let mut v = Vec::new();
        let mut f = Vec::new();
        for j in 0..=m {
            let z = -h / 2.0 + h * j as f64 / m as f64;
            for i in 0..n {
                let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                v.push([r * a.cos(), r * a.sin(), z]);
            }
        }
        let (bot, top) = (v.len() as u32, v.len() as u32 + 1);
        v.push([0.0, 0.0, -h / 2.0]);
        v.push([0.0, 0.0, h / 2.0]);
        let (n32, m32) = (n as u32, m as u32);
        for j in 0..m32 {
            for i in 0..n32 {
                let (a, b) = (j * n32 + i, j * n32 + (i + 1) % n32);
                f.push([a, b, b + n32]);
                f.push([a, b + n32, a + n32]);
            }
        }
        for i in 0..n32 {
            let i2 = (i + 1) % n32;
            f.push([bot, i2, i]);
            f.push([top, m32 * n32 + i, m32 * n32 + i2]);
        }
        fymesher_core::io::save_glb(&cyl_path, &fymesher_core::TriMesh::new(v, f)).unwrap();
    }
    let cyl_s = cyl_path.to_str().unwrap();

    // Recipe 1: `builtin:remesh` (`remesh.tri`)
    let (rem1, rem16) = (d.join("rem_t1"), d.join("rem_t16"));
    for (th, od) in [(1, &rem1), (16, &rem16)] {
        let o = run_cli_threads(
            &["run", "builtin:remesh", ico_s, "-o", od.to_str().unwrap(), "--set", "remesh.target_faces=360"],
            th,
        );
        assert!(o.status.success(), "remesh t={th}: {}", String::from_utf8_lossy(&o.stderr));
    }
    assert_eq!(std::fs::read(rem1.join("out.glb")).unwrap(), std::fs::read(rem16.join("out.glb")).unwrap());
    assert_json_eq_ignoring_volatile_and_out_prefix(
        &std::fs::read(rem1.join("run.json")).unwrap(),
        rem1.to_str().unwrap(),
        &std::fs::read(rem16.join("run.json")).unwrap(),
        rem16.to_str().unwrap(),
        "builtin:remesh run.json",
    );

    // Recipe 2: `builtin:field-predec` (`field.cross` + `work.glb` + `field_dirs.f32` + JSON sidecars)
    let (fld1, fld16) = (d.join("fld_t1"), d.join("fld_t16"));
    for (th, od) in [(1, &fld1), (16, &fld16)] {
        let o = run_cli_threads(
            &["run", "builtin:field-predec", ico_s, "-o", od.to_str().unwrap(), "--set", "budget.tris=280"],
            th,
        );
        assert!(o.status.success(), "field-predec t={th}: {}", String::from_utf8_lossy(&o.stderr));
    }
    for rel in ["work.glb", "features.json", "field_dirs.f32", "singularities.json"] {
        assert_eq!(
            std::fs::read(fld1.join(rel)).unwrap(),
            std::fs::read(fld16.join(rel)).unwrap(),
            "builtin:field-predec {rel} differed between 1 and 16 threads"
        );
    }
    for rel in ["field_report.json", "run.json"] {
        assert_json_eq_ignoring_volatile_and_out_prefix(
            &std::fs::read(fld1.join(rel)).unwrap(),
            fld1.to_str().unwrap(),
            &std::fs::read(fld16.join(rel)).unwrap(),
            fld16.to_str().unwrap(),
            &format!("builtin:field-predec {rel}"),
        );
    }

    // Recipe 3: `builtin:quad` (`quad.route_a` + `quad.lod_dir` with symmetry guides)
    let (qd1, qd16) = (d.join("qd_t1"), d.join("qd_t16"));
    let guides_expr = format!("quad.guides={barrel_s}");
    for (th, od) in [(1, &qd1), (16, &qd16)] {
        let o = run_cli_threads(
            &[
                "run",
                "builtin:quad",
                cyl_s,
                "-o",
                od.to_str().unwrap(),
                "--set",
                "quad.budgets=[400,180]",
                "--set",
                &guides_expr,
            ],
            th,
        );
        assert!(o.status.success(), "quad t={th}: {}", String::from_utf8_lossy(&o.stderr));
    }
    for rel in [
        "quad/work_v01.glb",
        "quad/lod0_v01.glb",
        "quad/lod0_quads_v01.obj",
        "quad/lod1_v01.glb",
        "quad/lod1_quads_v01.obj",
        "quad/lod0_guides_check_v01.json",
        "quad/lod0_seams_v01.json",
        "quad/lod1_guides_check_v01.json",
        "quad/lod1_seams_v01.json",
    ] {
        assert_eq!(
            std::fs::read(qd1.join(rel)).unwrap(),
            std::fs::read(qd16.join(rel)).unwrap(),
            "builtin:quad {rel} differed between 1 and 16 threads"
        );
    }
    for rel in ["quad/quad_report.json", "run.json"] {
        assert_json_eq_ignoring_volatile_and_out_prefix(
            &std::fs::read(qd1.join(rel)).unwrap(),
            qd1.to_str().unwrap(),
            &std::fs::read(qd16.join(rel)).unwrap(),
            qd16.to_str().unwrap(),
            &format!("builtin:quad {rel}"),
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn l1b4_hostile_new_modules_twenty_six_cases_one_line_exit_2() {
    let d = test_dir("l1b4_hostile");
    let cube_path = d.join("cube.obj");
    std::fs::write(&cube_path, CUBE_OBJ).unwrap();
    let cube_s = cube_path.to_str().unwrap();

    // Non-manifold mesh (3 faces sharing edge 1-2) for `remesh.tri` topology refusal
    let nm_path = d.join("nm.obj");
    std::fs::write(
        &nm_path,
        format!("{CUBE_OBJ}v 0.5 0.5 -0.4\nf 1 2 9\n"),
    )
    .unwrap();

    // Guides failing validation (< 3 loop points)
    let bad_guides = d.join("bad_guides.json");
    std::fs::write(
        &bad_guides,
        r#"{"version": 1, "loops": [{"id": "short", "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}]}"#,
    )
    .unwrap();
    let missing_guides = d.join("no_such_guides.json");
    let missing_work = d.join("no_such_work.glb");

    // 65-step recipe (> MAX_LIST = 64)
    let steps_65: Vec<String> = (0..65)
        .map(|i| format!(r#"{{"do": "run", "id": "s{i}", "module": "field.cross", "params": {{"features": "none", "thin_bands": 0}}}}"#))
        .collect();
    let rec_65 = d.join("sixty_five_steps.json");
    std::fs::write(
        &rec_65,
        format!(r#"{{"recipe": 1, "id": "too-many", "steps": [{}]}}"#, steps_65.join(",")),
    )
    .unwrap();

    // Output-onto-input collision for `builtin:quad` (`quad/lod0_quads_v01.obj` is the input mesh)
    let q_collide_dir = d.join("q_collide");
    std::fs::create_dir_all(q_collide_dir.join("quad")).unwrap();
    let q_collide_in = q_collide_dir.join("quad/lod0_quads_v01.obj");
    std::fs::write(&q_collide_in, CUBE_OBJ).unwrap();

    // Output-onto-guides collision for `builtin:field` (`features.json` inside `-o` is the guides file!)
    let f_collide_dir = d.join("f_collide");
    std::fs::create_dir_all(&f_collide_dir).unwrap();
    let f_collide_guides = f_collide_dir.join("features.json");
    std::fs::write(&f_collide_guides, r#"{"version": 1}"#).unwrap();

    // Directory existing at `remesh` output file path (`out.glb` is a directory)
    let dir_out_dir = d.join("dir_as_out");
    std::fs::create_dir_all(dir_out_dir.join("out.glb")).unwrap();

    // Regular file existing at `quad.lod_dir` output directory path (`quad` is a file)
    let file_as_quad_dir = d.join("file_as_quad");
    std::fs::create_dir_all(&file_as_quad_dir).unwrap();
    std::fs::write(file_as_quad_dir.join("quad"), b"not a directory").unwrap();

    let out_unused = d.join("never_created");
    let out_s = out_unused.to_str().unwrap();
    let set_missing_guides = format!("remesh.guides={}", missing_guides.to_str().unwrap());
    let set_bad_guides = format!("remesh.guides={}", bad_guides.to_str().unwrap());
    let set_f_collide_guides = format!("field.guides={}", f_collide_guides.to_str().unwrap());
    let set_missing_work = format!("quad.work_mesh={}", missing_work.to_str().unwrap());

    let mut cases: Vec<(&str, Vec<String>, &str)> = vec![
        ("1_remesh_iters_oob", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", "remesh.iterations=1001"], "above the maximum 1000"),
        ("2_remesh_budget_iters_oob", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", "remesh.budget_iterations=1001"], "above the maximum 1000"),
        ("3_remesh_target_faces_zero", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", "remesh.target_faces=0"], ">= 1"),
        ("4_remesh_target_edge_neg", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", "remesh.target_edge=-0.5"], "target_edge"),
        ("5_remesh_target_edge_too_small", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", "remesh.target_edge=1e-7"], "below the minimum"),
        ("6_remesh_conflicting_targets", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", "remesh.target_faces=100", "--set", "remesh.target_edge=0.2"], "at most one"),
        ("7_remesh_bad_features_mode", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", "remesh.features=bogus"], "voting | dihedral"),
        ("8_remesh_nonmanifold_mesh", vec!["run", "builtin:remesh", nm_path.to_str().unwrap(), "-o", out_s, "--set", "remesh.target_faces=100"], "non-manifold"),
        ("9_remesh_missing_guides", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", &set_missing_guides], "not found"),
        ("10_remesh_invalid_guides", vec!["run", "builtin:remesh", cube_s, "-o", out_s, "--set", &set_bad_guides], "remesh.tri: params"),
        ("11_field_thin_bands_oob", vec!["run", "builtin:field", cube_s, "-o", out_s, "--set", "field.thin_bands=1001"], "above the maximum 1000"),
        ("12_field_voting_rings_oob", vec!["run", "builtin:field", cube_s, "-o", out_s, "--set", "field.feature_params.rings=33"], "above the maximum 32"),
        ("13_field_eps_zero", vec!["run", "builtin:field", cube_s, "-o", out_s, "--set", "field.params.eps=0"], "eps"),
        ("14_field_unknown_nested_param", vec!["run", "builtin:field", cube_s, "-o", out_s, "--set", "field.params.no_such_key=1"], "no_such_key"),
        ("15_field_output_overwrites_guides", vec!["run", "builtin:field", cube_s, "-o", f_collide_dir.to_str().unwrap(), "--set", &set_f_collide_guides], "output path is the input file"),
        ("16_quad_budgets_empty", vec!["run", "builtin:quad", cube_s, "-o", out_s, "--set", "quad.budgets=[]"], ">= 1"),
        ("17_quad_budgets_zero", vec!["run", "builtin:quad", cube_s, "-o", out_s, "--set", "quad.budgets=[0]"], ">= 1"),
        ("18_quad_budgets_17_lods", vec!["run", "builtin:quad", cube_s, "-o", out_s, "--set", "quad.budgets=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]"], "at most 16"),
        ("19_quad_refit_rounds_oob", vec!["run", "builtin:quad", cube_s, "-o", out_s, "--set", "quad.refit.rounds=301"], "above the maximum 300"),
        ("20_quad_close_cell_rel_zero", vec!["run", "builtin:quad", cube_s, "-o", out_s, "--set", "quad.close.cell_rel=0"], "cell_rel"),
        ("21_quad_missing_work_mesh", vec!["run", "builtin:quad", cube_s, "-o", out_s, "--set", &set_missing_work], "not found"),
        ("22_quad_lod_dir_file_ext", vec!["run", "builtin:quad", cube_s, "-o", out_s, "--set", "out.path=bad.obj"], "directory"),
        ("23_quad_lod_dir_overwrites_input", vec!["run", "builtin:quad", q_collide_in.to_str().unwrap(), "-o", q_collide_dir.to_str().unwrap()], "output path is the input file"),
        ("24_quad_lod_dir_dest_is_file", vec!["run", "builtin:quad", cube_s, "-o", file_as_quad_dir.to_str().unwrap()], "is a file"),
        ("25_remesh_dest_is_dir", vec!["run", "builtin:remesh", cube_s, "-o", dir_out_dir.to_str().unwrap()], "is a directory"),
        ("26_sixty_five_steps", vec!["run", rec_65.to_str().unwrap(), cube_s, "-o", out_s], "above the maximum 64"),
    ]
    .into_iter()
    .map(|(n, v, needle)| (n, v.into_iter().map(String::from).collect(), needle))
    .collect();

    #[cfg(unix)]
    {
        // 27. FIFO guides file (never hangs!) + 28. Planted symlink inside `-o`
        let fifo_guides = d.join("fifo_guides.json");
        assert!(Command::new("mkfifo").arg(&fifo_guides).status().unwrap().success());
        cases.push((
            "27_fifo_guides_no_hang",
            vec![
                "run".into(),
                "builtin:field".into(),
                cube_s.into(),
                "-o".into(),
                out_s.into(),
                "--set".into(),
                format!("field.guides={}", fifo_guides.to_str().unwrap()),
            ],
            "not a regular file",
        ));

        let victim = d.join("victim.glb");
        std::fs::write(&victim, b"SAFE").unwrap();
        let sym_out = d.join("sym_out");
        std::fs::create_dir_all(&sym_out).unwrap();
        std::os::unix::fs::symlink(&victim, sym_out.join("out.glb")).unwrap();
        cases.push((
            "28_planted_symlink_in_out_dir",
            vec![
                "run".into(),
                "builtin:remesh".into(),
                cube_s.into(),
                "-o".into(),
                sym_out.to_str().unwrap().into(),
                "--set".into(),
                "remesh.target_edge=0.5".into(),
            ],
            "symlink",
        ));
    }

    assert!(cases.len() >= 20);
    for (name, argv, needle) in &cases {
        let arg_refs: Vec<&str> = argv.iter().map(String::as_str).collect();
        let out = run_cli_with_timeout(&arg_refs, 600) /* hang guard only */;
        assert_hostile_exit_2(name, &out, needle);
    }

    assert_eq!(std::fs::read(&cube_path).unwrap(), CUBE_OBJ.as_bytes());
    assert_eq!(std::fs::read(&q_collide_in).unwrap(), CUBE_OBJ.as_bytes());
    assert_eq!(std::fs::read(&f_collide_guides).unwrap(), br#"{"version": 1}"#);
    assert!(!out_unused.exists());

    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------------------------------------
// REV-FYM-L1b4: planted symlinks refused before the load; a bound features slot that remesh.tri cannot use is warned
// ---------------------------------------------------------------------------------------------------------------------

/// Closed UV sphere (consistent orientation, no pinch vertex): `2 * nu * (nv - 1)` faces.
fn rev_uv_sphere_obj(nu: usize, nv: usize) -> String {
    use std::f64::consts::PI;
    let mut s = String::from("v 0 0 1\n");
    for j in 1..nv {
        let th = PI * j as f64 / nv as f64;
        for i in 0..nu {
            let ph = 2.0 * PI * i as f64 / nu as f64;
            s.push_str(&format!("v {} {} {}\n", th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()));
        }
    }
    s.push_str("v 0 0 -1\n");
    let r = |j: usize, i: usize| 2 + (j - 1) * nu + (i % nu);
    let bot = 2 + (nv - 1) * nu;
    for i in 0..nu {
        s.push_str(&format!("f 1 {} {}\n", r(1, i), r(1, i + 1)));
    }
    for j in 1..nv - 1 {
        for i in 0..nu {
            let (a, b, c, d) = (r(j, i), r(j + 1, i), r(j + 1, i + 1), r(j, i + 1));
            s.push_str(&format!("f {a} {b} {c}\nf {a} {c} {d}\n"));
        }
    }
    for i in 0..nu {
        s.push_str(&format!("f {bot} {} {}\n", r(nv - 1, i + 1), r(nv - 1, i)));
    }
    s
}

#[test]
fn rev_l1b4_planted_symlink_in_out_is_refused_before_the_load() {
    let d = test_dir("rev_l1b4_symlink");
    // an input that cannot load: a refusal that names the symlink proves the check runs before the load
    let bad = d.join("bad.obj");
    std::fs::write(&bad, "this is not a mesh\n").unwrap();
    let elsewhere = d.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    let bad_s = bad.to_str().unwrap();

    // 1. a symlinked directory planted along a save path
    let out1 = d.join("o1");
    std::fs::create_dir_all(&out1).unwrap();
    std::os::unix::fs::symlink(&elsewhere, out1.join("sub")).unwrap();
    let o = run_cli(&["run", "builtin:remesh", bad_s, "-o", out1.to_str().unwrap(), "--set", "out.path=sub/x.glb"]);
    // 2. a symlinked file planted inside the quad.lod_dir directory
    let out2 = d.join("o2");
    std::fs::create_dir_all(out2.join("quad")).unwrap();
    std::os::unix::fs::symlink(elsewhere.join("x.glb"), out2.join("quad").join("lod0_v01.glb")).unwrap();
    let o2 = run_cli(&["run", "builtin:quad", bad_s, "-o", out2.to_str().unwrap(), "--set", "quad.budgets=[300]"]);
    // 3. a symlinked run.json
    let out3 = d.join("o3");
    std::fs::create_dir_all(&out3).unwrap();
    std::os::unix::fs::symlink(elsewhere.join("r.json"), out3.join("run.json")).unwrap();
    let o3 = run_cli(&["run", "builtin:remesh", bad_s, "-o", out3.to_str().unwrap()]);
    for (name, out) in [("dir along save path", &o), ("file inside quad.lod_dir", &o2), ("run.json", &o3)] {
        let e = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{name}: {e}");
        assert_eq!(e.trim().lines().count(), 1, "{name}: one line: {e}");
        assert!(e.contains("refusing to follow symlink inside output directory"), "{name}: refused before the load: {e}");
    }
    assert_eq!(std::fs::read_dir(&elsewhere).unwrap().count(), 0, "nothing written through a planted link");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rev_l1b4_bound_features_dropped_by_predecimation_is_warned() {
    let d = test_dir("rev_l1b4_feat_warn");
    let sphere = d.join("sphere.obj");
    std::fs::write(&sphere, rev_uv_sphere_obj(24, 12)).unwrap(); // 528 faces
    let recipe = |pre: usize| {
        serde_json::json!({"recipe": 1, "id": "feat_remesh", "steps": [
            {"do": "run", "id": "feat", "module": "features.dihedral", "params": {"angle_deg": 10.0}},
            {"do": "run", "id": "r", "module": "remesh.tri", "params": {"target_rel": 0.25, "predecimate": pre}},
            {"do": "save", "path": "out.glb"}]})
    };
    let mut warned = Vec::new();
    for pre in [200usize, 0] {
        let rf = d.join(format!("r{pre}.json"));
        std::fs::write(&rf, recipe(pre).to_string()).unwrap();
        let out = d.join(format!("o{pre}"));
        let o = run_cli(&["run", rf.to_str().unwrap(), sphere.to_str().unwrap(), "-o", out.to_str().unwrap()]);
        assert!(o.status.success(), "pre {pre}: {}", String::from_utf8_lossy(&o.stderr));
        let run: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
        let w = run["steps"][1]["report"]["warnings"].as_array().unwrap().clone();
        warned.push(w.iter().any(|x| x.as_str().is_some_and(|s| s.contains("bound features slot is not used"))));
    }
    assert_eq!(warned, [true, false], "pre-decimation drops the bound features: warn (and only then)");
    let _ = std::fs::remove_dir_all(&d);
}

/// REV-FYM-L1b4 MUST (mutants R08 / R11 survived): a `quad.lod_dir` child that is the guides file or the external work
/// mesh is refused before any work (legacy `quad` refuses the same writes), and the input is left untouched.
#[test]
fn rev_l1b4_lod_dir_children_onto_the_guides_or_work_input_are_refused_before_work() {
    let d = test_dir("rev_l1b4_alias");
    let cube = d.join("cube.obj");
    std::fs::write(&cube, CUBE_OBJ).unwrap();
    let cube_s = cube.to_str().unwrap();
    // guides file sitting where quad.lod_dir writes lod0_guides_check_v01.json
    let out = d.join("o");
    std::fs::create_dir_all(out.join("quad")).unwrap();
    let g = out.join("quad").join("lod0_guides_check_v01.json");
    std::fs::write(&g, "{\"version\": 1}").unwrap();
    let set_g = format!("quad.guides={}", g.display());
    let o = run_cli(&["run", "builtin:quad", cube_s, "-o", out.to_str().unwrap(), "--set", "quad.budgets=[100]", "--set", &set_g]);
    // work mesh sitting where quad.lod_dir writes lod0_quads_v01.obj
    let out2 = d.join("o2");
    std::fs::create_dir_all(out2.join("quad")).unwrap();
    let w = out2.join("quad").join("lod0_quads_v01.obj");
    std::fs::write(&w, CUBE_OBJ).unwrap();
    let set_w = format!("quad.work_mesh={}", w.display());
    let o2 = run_cli(&["run", "builtin:quad", cube_s, "-o", out2.to_str().unwrap(), "--set", "quad.budgets=[100]", "--set", &set_w]);
    for (name, out) in [("guides", &o), ("work_mesh", &o2)] {
        let e = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{name}: {e}");
        assert!(e.contains("output path is the input file"), "{name}: {e}");
    }
    assert_eq!(std::fs::read_to_string(&g).unwrap(), "{\"version\": 1}");
    assert_eq!(std::fs::read_to_string(&w).unwrap(), CUBE_OBJ);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn t32_r1_r2_r6_cli_refuses_save_collisions_stale_artefacts_and_bad_saves_before_load() {
    let d = test_dir("t32_router_cli");
    let nope_mesh = d.join("NOPE_never_loaded.obj");
    let nope_s = nope_mesh.to_str().unwrap();
    let out_unused = d.join("out_never_created");
    let out_s = out_unused.to_str().unwrap();

    let write_rec = |name: &str, body: &str| -> String {
        let p = d.join(name);
        std::fs::write(&p, body).unwrap();
        p.to_str().unwrap().to_string()
    };

    let a19 = write_rec(
        "a19.json",
        r#"{"recipe":1,"id":"a19","steps":[
            {"do":"run","id":"q","module":"quad.route_a","params":{"budgets":[300]}},
            {"do":"save","path":"q","what":"artefact:quad_lod_dir","writer":"quad.lod_dir"},
            {"do":"save","path":"q/quad_report.json","what":"report:q"}
        ]}"#,
    );
    let a20 = write_rec(
        "a20.json",
        r#"{"recipe":1,"id":"a20","steps":[
            {"do":"run","id":"q","module":"quad.route_a","params":{"budgets":[300]}},
            {"do":"save","path":"q/lod0_v01.glb","what":"artefact:work"},
            {"do":"save","path":"q","what":"artefact:quad_lod_dir","writer":"quad.lod_dir"}
        ]}"#,
    );
    let a21 = write_rec(
        "a21.json",
        r#"{"recipe":1,"id":"a21","steps":[
            {"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":100}},
            {"do":"save","path":"a.obj"},
            {"do":"save","path":"a.obj/b.obj"}
        ]}"#,
    );
    let b01_stale = write_rec(
        "b01_stale.json",
        r#"{"recipe":1,"id":"b01","steps":[
            {"do":"run","id":"f","module":"field.cross"},
            {"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":100}},
            {"do":"save","path":"ff.json","what":"artefact:field_features"}
        ]}"#,
    );
    let a15_poly_surf = write_rec(
        "a15.json",
        r#"{"recipe":1,"id":"a15","steps":[
            {"do":"run","id":"q","module":"quad.route_a","params":{"budgets":[300]}},
            {"do":"save","path":"o.obj"}
        ]}"#,
    );
    let b04_poly_art = write_rec(
        "b04.json",
        r#"{"recipe":1,"id":"b04","steps":[
            {"do":"run","id":"q","module":"quad.route_a","params":{"budgets":[300,100]}},
            {"do":"save","path":"l1.obj","what":"artefact:lod1"}
        ]}"#,
    );
    let o80_unknown_art = write_rec(
        "o80.json",
        r#"{"recipe":1,"id":"o80","steps":[
            {"do":"run","id":"r","module":"remesh.tri"},
            {"do":"save","path":"x.glb","what":"artefact:no_such"}
        ]}"#,
    );
    let b06_ext_mismatch = write_rec(
        "b06.json",
        r#"{"recipe":1,"id":"b06","steps":[
            {"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":100}},
            {"do":"save","path":"o.obj","writer":"glb"}
        ]}"#,
    );
    let f13_nul_id = write_rec(
        "f13.json",
        r#"{"recipe":1,"id":"f\u0000x","steps":[{"do":"run","id":"m\u0000","module":"metric.info"}]}"#,
    );
    let f13_ctrl_step = write_rec(
        "f13_step.json",
        r#"{"recipe":1,"id":"ok","steps":[{"do":"run","id":"m\u001b","module":"metric.info"}]}"#,
    );

    for (name, rec_path, needle) in [
        ("a19", &a19, "q/quad_report.json"),
        ("a20", &a20, "q/lod0_v01.glb"),
        ("a21", &a21, "a.obj"),
        ("b01_stale", &b01_stale, "is stale"),
        ("a15_poly_surf", &a15_poly_surf, "quad.lod_dir"),
        ("b04_poly_art", &b04_poly_art, "quad.lod_dir"),
        ("o80_unknown_art", &o80_unknown_art, "no_such"),
        ("b06_ext_mismatch", &b06_ext_mismatch, "requires a .glb path"),
        ("f13_nul_id", &f13_nul_id, "control"),
        ("f13_ctrl_step", &f13_ctrl_step, "control"),
    ] {
        let out = run_cli(&["run", rec_path, nope_s, "-o", out_s]);
        assert_hostile_exit_2(name, &out, needle);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("not found"), "[{name}] must fail at plan time before loading NOPE.obj: {stderr}");
        assert!(!stderr.contains("none registered"), "[{name}] must not say '(none registered)': {stderr}");
    }
    assert!(!out_unused.exists());
    let _ = std::fs::remove_dir_all(&d);
}

/// FYM-QF2 / QF2v: recipes/gallery/quad_quadriflow.json. With --features quadriflow and no executable: exit 2, one line
/// naming FYMESHER_QUADRIFLOW, nothing written. Also exercises hostile FYMESHER_QUADRIFLOW paths (directory,
/// non-executable, spaces, newlines, relative path resolving outside cwd), hanging / failing / garbage / huge-output
/// external solvers, $TMPDIR cleanup, and input-overwrite refusal via quad_lod_dir_writes.
#[test]
fn qf2_quad_quadriflow_recipe_without_executable_or_feature_exits_2() {
    let dir = std::env::temp_dir().join(format!("fym-qf2-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ico = dir.join("ico.glb");
    fymesher_core::io::save_glb(&ico, &fymesher_core::primitives::icosphere(1.0, 2)).unwrap();
    let recipe = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../recipes/gallery/quad_quadriflow.json")
        .canonicalize()
        .unwrap();
    let out_missing = dir.join("out_missing");
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(["run", recipe.to_str().unwrap(), ico.to_str().unwrap(), "-o", out_missing.to_str().unwrap()])
        .env("FYMESHER_QUADRIFLOW", dir.join("no-such-quadriflow"))
        .output()
        .unwrap();
    #[cfg(feature = "quadriflow")]
    assert_hostile_exit_2("qf2 missing executable", &o, "FYMESHER_QUADRIFLOW");
    #[cfg(not(feature = "quadriflow"))]
    assert_hostile_exit_2("qf2 default build", &o, "unknown module quad.quadriflow");
    assert!(!out_missing.exists(), "nothing written on missing executable / feature");

    #[cfg(all(unix, feature = "quadriflow"))]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let scratch_tmp = dir.join("custom tmp; touch pwned");
        std::fs::create_dir_all(&scratch_tmp).unwrap();

        let mk_stub = |p: &std::path::Path, body: &str| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).unwrap();
        };
        let valid_body = r#"out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done
printf 'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n' > "$out""#;

        // 1. Unset FYMESHER_QUADRIFLOW + empty PATH
        let out_nopath = dir.join("out_nopath");
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .args(["run", recipe.to_str().unwrap(), ico.to_str().unwrap(), "-o", out_nopath.to_str().unwrap()])
            .env_remove("FYMESHER_QUADRIFLOW")
            .env("PATH", dir.join("empty_path"))
            .env("TMPDIR", &scratch_tmp)
            .output()
            .unwrap();
        assert_hostile_exit_2("qf2 absent on PATH", &o, "no QuadriFlow executable");
        assert!(!out_nopath.exists());

        // 2. Hostile paths that must fail cleanly (directory, non-executable, missing with spaces/newlines/relative)
        let non_exec = dir.join("non_exec_qf");
        std::fs::write(&non_exec, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&non_exec, std::fs::Permissions::from_mode(0o644)).unwrap();

        let sub_cwd = dir.join("work/sub");
        std::fs::create_dir_all(&sub_cwd).unwrap();

        for (tag, env_val, needle) in [
            ("dir_path", dir.clone(), "is not a file"),
            ("non_exec", non_exec, "is not executable"),
            ("spaces_missing", dir.join("dir with spaces/no qf"), "is not a file"),
            ("newline_missing", dir.join("dir\nnewline/no_qf"), "is not a file"),
            ("rel_outside_missing", std::path::PathBuf::from("../../no_outside_qf"), "is not a file"),
        ] {
            let out_c = dir.join(format!("out_{tag}"));
            let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
                .current_dir(&sub_cwd)
                .args(["run", recipe.to_str().unwrap(), ico.to_str().unwrap(), "-o", out_c.to_str().unwrap()])
                .env("FYMESHER_QUADRIFLOW", &env_val)
                .env("TMPDIR", &scratch_tmp)
                .output()
                .unwrap();
            assert_hostile_exit_2(tag, &o, needle);
            assert!(!out_c.exists(), "[{tag}] must not create --out");
        }

        // 3. Valid executables at tricky paths: spaces, newlines, and relative path resolving outside sub_cwd
        let sp_exe = dir.join("dir with spaces/my qf");
        mk_stub(&sp_exe, valid_body);
        let nl_exe = dir.join("dir\nwith\nnewline/qf_nl");
        mk_stub(&nl_exe, valid_body);
        let out_tree_exe = dir.join("outside_bin/qf_rel");
        mk_stub(&out_tree_exe, valid_body);

        for (tag, env_val) in [
            ("spaces_ok", sp_exe),
            ("newline_ok", nl_exe),
            ("rel_outside_ok", std::path::PathBuf::from("../../outside_bin/qf_rel")),
        ] {
            let out_ok = dir.join(format!("out_{tag}"));
            let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
                .current_dir(&sub_cwd)
                .args([
                    "run",
                    recipe.to_str().unwrap(),
                    ico.to_str().unwrap(),
                    "-o",
                    out_ok.to_str().unwrap(),
                    "--set",
                    "quad.budget_retries=0",
                ])
                .env("FYMESHER_QUADRIFLOW", &env_val)
                .env("TMPDIR", &scratch_tmp)
                .output()
                .unwrap();
            assert!(o.status.success(), "[{tag}] failed: {}", String::from_utf8_lossy(&o.stderr));
            assert!(out_ok.join("quad/lod0_quads_v01.obj").is_file(), "[{tag}] missing quad OBJ");
        }

        // 4. Failing / hanging / malformed / huge-output solver stubs: exit 2, 1 line, --out untouched, TMPDIR clean
        let stub_dir = dir.join("stubs");
        let st_hang = stub_dir.join("hang");
        mk_stub(&st_hang, "sleep 30");
        let st_exit = stub_dir.join("exit5");
        mk_stub(&st_exit, "echo 'wrong init'; exit 5");
        let st_nofile = stub_dir.join("nofile");
        mk_stub(&st_nofile, "exit 0");
        let st_trunc = stub_dir.join("trunc");
        mk_stub(&st_trunc, r#"out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; printf 'v 0 0\n' > "$out""#);
        let st_garb = stub_dir.join("garb");
        mk_stub(&st_garb, r#"out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; printf '\377\376garbage\n' > "$out""#);
        let st_huge = stub_dir.join("huge");
        mk_stub(&st_huge, r#"out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; truncate -s 536870913 "$out""#);

        for (tag, stub, needle) in [
            ("solver_hang", &st_hang, "killed after timeout_s = 1 s"),
            ("solver_nonzero", &st_exit, "exited with"),
            ("solver_nofile", &st_nofile, "no output OBJ"),
            ("solver_trunc", &st_trunc, "bad vertex"),
            ("solver_garb", &st_garb, "bad OBJ data"),
            ("solver_huge", &st_huge, "byte limit"),
        ] {
            let out_f = dir.join(format!("out_{tag}"));
            let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
                .args([
                    "run",
                    recipe.to_str().unwrap(),
                    ico.to_str().unwrap(),
                    "-o",
                    out_f.to_str().unwrap(),
                    "--set",
                    "quad.timeout_s=1",
                ])
                .env("FYMESHER_QUADRIFLOW", stub)
                .env("TMPDIR", &scratch_tmp)
                .output()
                .unwrap();
            assert_hostile_exit_2(tag, &o, needle);
            assert!(!out_f.exists(), "[{tag}] failed solver must write nothing to --out");
        }

        // Verify zero scratch dirs left in custom TMPDIR and zero shell injection files ("pwned")
        let leftovers: Vec<_> = std::fs::read_dir(&scratch_tmp).unwrap().filter_map(|e| e.ok()).collect();
        assert!(leftovers.is_empty(), "TMPDIR not clean after runs: {leftovers:?}");
        assert!(!dir.join("pwned").exists());

        // 5. Input-overwrite refusal for quad.quadriflow_dir (<out>/quad/lod0_quads_v01.obj == input)
        let ov_dir = dir.join("ov_out");
        std::fs::create_dir_all(ov_dir.join("quad")).unwrap();
        let ov_in = ov_dir.join("quad/lod0_quads_v01.obj");
        std::fs::write(&ov_in, CUBE_OBJ).unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .args(["run", recipe.to_str().unwrap(), ov_in.to_str().unwrap(), "-o", ov_dir.to_str().unwrap()])
            .env("FYMESHER_QUADRIFLOW", &out_tree_exe)
            .output()
            .unwrap();
        assert_hostile_exit_2("qf2_overwrite_input", &o, "output path is the input file");
        assert_eq!(std::fs::read(&ov_in).unwrap(), CUBE_OBJ.as_bytes());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// FYM-I11 overlap test (`FYM-QF2/QF2v` `quad.quadriflow` + `quad.quadriflow_dir` x `FYM-WT1/WT1v` watertight rule):
/// QF2v measured 2 of 18 closed inputs ending open at 750 quads; when `quad.quadriflow` returns an open mesh for a
/// closed input, `fymesher run` writes the `quad.quadriflow_dir` files and `run.json` and exits 3 with one stderr line
/// (including in multi-save recipes that also save a closed `Surface` first); `--allow-open` turns exit 3 into exit 0,
/// and an open input is never an error.
#[cfg(all(unix, feature = "quadriflow"))]
#[test]
fn i11_quadriflow_closed_input_open_output_exits_3_and_allow_open_exits_0() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = std::env::temp_dir().join(format!("fym-i11-qf-wt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let closed_ico = dir.join("closed_ico.glb");
    let ico_mesh = fymesher_core::primitives::icosphere(1.0, 2);
    assert!(fymesher_core::watertight::topo_summary(&ico_mesh).watertight);
    fymesher_core::io::save_glb(&closed_ico, &ico_mesh).unwrap();

    let mut open_mesh = ico_mesh.clone();
    open_mesh.triangles.pop();
    assert!(!fymesher_core::watertight::topo_summary(&open_mesh).watertight);
    let open_ico = dir.join("open_ico.glb");
    fymesher_core::io::save_glb(&open_ico, &open_mesh).unwrap();

    // Stub solver returning an open 5-quad box (top face missing -> 4 boundary edges).
    let open_stub = dir.join("qf_open_box");
    let open_body = r#"#!/bin/sh
out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done
printf 'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nf 1 4 3 2\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n' > "$out"
"#;
    std::fs::write(&open_stub, open_body).unwrap();
    std::fs::set_permissions(&open_stub, std::fs::Permissions::from_mode(0o755)).unwrap();

    let recipe = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../recipes/gallery/quad_quadriflow.json")
        .canonicalize()
        .unwrap();

    // 1. Closed input + open QuadriFlow output -> exit 3, files written, watertight_check.opened == true.
    let out_open = dir.join("out_closed_to_open");
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args([
            "run",
            recipe.to_str().unwrap(),
            closed_ico.to_str().unwrap(),
            "-o",
            out_open.to_str().unwrap(),
            "--set",
            "quad.budget_retries=0",
        ])
        .env("FYMESHER_QUADRIFLOW", &open_stub)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(3), "closed->open quadriflow must exit 3: {err}");
    assert_eq!(err.trim_end().lines().count(), 1, "exit 3 stderr must be one line: {err}");
    assert!(err.contains("watertight rule broken") && err.contains("4 boundary edges"), "{err}");
    assert!(out_open.join("quad/lod0_quads_v01.obj").is_file(), "quads OBJ must still be written on exit 3");
    assert!(out_open.join("quad/lod0_v01.glb").is_file(), "triangulated GLB must still be written on exit 3");
    assert!(out_open.join("quad/quadriflow_report.json").is_file(), "quadriflow_report.json must still be written");
    let j: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let wt = &j["watertight_check"];
    assert_eq!(
        (
            wt["input_watertight"].as_bool(),
            wt["watertight"].as_bool(),
            wt["opened"].as_bool(),
            wt["open_by_design"].as_bool(),
            wt["allow_open"].as_bool(),
            wt["boundary_edges"].as_u64(),
            wt["meshes_checked"].as_u64(),
        ),
        (Some(true), Some(false), Some(true), Some(false), Some(false), Some(4), Some(1)),
        "{wt}"
    );
    let rj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(out_open.join("run.json")).unwrap()).unwrap();
    assert_eq!(rj["watertight_check"]["opened"], serde_json::json!(true));

    // 2. --allow-open turns exit 3 into exit 0 while keeping opened == true, allow_open == true.
    let out_allow = dir.join("out_allow_open");
    let o_allow = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args([
            "run",
            recipe.to_str().unwrap(),
            closed_ico.to_str().unwrap(),
            "-o",
            out_allow.to_str().unwrap(),
            "--set",
            "quad.budget_retries=0",
            "--allow-open",
        ])
        .env("FYMESHER_QUADRIFLOW", &open_stub)
        .output()
        .unwrap();
    assert_eq!(o_allow.status.code(), Some(0), "{}", String::from_utf8_lossy(&o_allow.stderr));
    let j_allow: serde_json::Value = serde_json::from_slice(&o_allow.stdout).unwrap();
    assert_eq!(j_allow["watertight_check"]["opened"], serde_json::json!(true));
    assert_eq!(j_allow["watertight_check"]["allow_open"], serde_json::json!(true));

    // 3. Open input + open QuadriFlow output -> exit 0, opened == false.
    let out_open_in = dir.join("out_open_in");
    let o_open_in = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args([
            "run",
            recipe.to_str().unwrap(),
            open_ico.to_str().unwrap(),
            "-o",
            out_open_in.to_str().unwrap(),
            "--set",
            "quad.budget_retries=0",
        ])
        .env("FYMESHER_QUADRIFLOW", &open_stub)
        .output()
        .unwrap();
    assert_eq!(o_open_in.status.code(), Some(0), "{}", String::from_utf8_lossy(&o_open_in.stderr));
    let j_open_in: serde_json::Value = serde_json::from_slice(&o_open_in.stdout).unwrap();
    assert_eq!(j_open_in["watertight_check"]["input_watertight"], serde_json::json!(false));
    assert_eq!(j_open_in["watertight_check"]["opened"], serde_json::json!(false));

    // 4. Multi-save recipe saving a closed Surface (`clean.glb`) BEFORE `quad.quadriflow_dir` must still check
    //    `quad.quadriflow_dir` and exit 3 (`meshes_checked == 2`).
    let multi_rec = dir.join("multi_save_qf.json");
    std::fs::write(
        &multi_rec,
        r#"{"recipe":1,"id":"multi-qf","load":{"weld":{"mode":"exact"}},"steps":[
            {"do":"run","id":"clean","module":"clean.t210","params":{"strip":false,"strip_after_seal":false,"seal":false,"passes":1}},
            {"do":"save","id":"s_clean","path":"clean.glb"},
            {"do":"run","id":"quad","module":"quad.quadriflow","params":{"target_faces":20}},
            {"do":"save","id":"s_qf","path":"quad","what":"artefact:quadriflow_dir","writer":"quad.quadriflow_dir"}]}"#,
    )
    .unwrap();
    let out_multi = dir.join("out_multi");
    let o_multi = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(["run", multi_rec.to_str().unwrap(), closed_ico.to_str().unwrap(), "-o", out_multi.to_str().unwrap()])
        .env("FYMESHER_QUADRIFLOW", &open_stub)
        .output()
        .unwrap();
    assert_eq!(o_multi.status.code(), Some(3), "multi-save closed->open must exit 3: {}", String::from_utf8_lossy(&o_multi.stderr));
    let j_multi: serde_json::Value = serde_json::from_slice(&o_multi.stdout).unwrap();
    assert_eq!(j_multi["watertight_check"]["meshes_checked"], serde_json::json!(2), "{j_multi}");
    assert_eq!(j_multi["watertight_check"]["opened"], serde_json::json!(true), "{j_multi}");

    let _ = std::fs::remove_dir_all(&dir);
}
