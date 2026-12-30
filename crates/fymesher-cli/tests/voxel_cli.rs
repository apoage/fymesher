//! `fymesher voxel` (L4a): JSON on stdout, the output files, the ladder directory, and one-line errors.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("voxel_cli_tests");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Icosphere-like closed input: the repo's quickstart mesh.
fn ico() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj")
}

fn run(args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fymesher"));
    for a in args {
        c.arg(a.as_ref());
    }
    c.output().unwrap()
}

fn ok_json(o: &Output) -> serde_json::Value {
    assert!(o.status.success(), "failed: {}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap()
}

fn fails_with(o: &Output, needle: &str) {
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "expected exit 2: {err}");
    assert!(!err.contains("panicked"), "panic: {err}");
    assert!(err.contains(needle), "stderr lacks {needle:?}: {err}");
    assert_eq!(err.lines().filter(|l| l.starts_with("fymesher:")).count(), 1, "one line: {err}");
}

fn load_and_check_closed(path: &Path, want_faces: usize) -> fymesher_core::TriMesh {
    let m = fymesher_core::io::load(path).unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    assert_eq!(m.n_faces(), want_faces, "{}: face count", path.display());
    assert!(m.positions.iter().all(|p| p.iter().all(|x| x.is_finite())), "{}: non-finite vertex", path.display());
    let w = fymesher_core::watertight::topo_summary(&m);
    assert!(w.watertight, "{}: not watertight: {w:?}", path.display());
    m
}

#[test]
fn faces_writes_one_closed_lod_at_the_budget() {
    let out = dir().join("faces.glb");
    let j = ok_json(&run(&[&"voxel", &ico(), &"-o", &out, &"--faces", &"400"]));
    assert!(out.is_file());
    assert_eq!(j["lods"][0]["lod"]["faces"], 400);
    assert_eq!(j["lods"][0]["lod"]["closed_manifold"], true);
    assert_eq!(j["voxel"]["closed_manifold"], true);
    assert!(j["voxel"]["faces_out"].as_u64().unwrap() > 400);
    load_and_check_closed(&out, 400);
}

#[test]
fn cell_writes_the_raw_voxel_surface_obj() {
    let out = dir().join("cell.obj");
    let j = ok_json(&run(&[&"voxel", &ico(), &"-o", &out, &"--cell", &"0.1", &"--no-project"]));
    assert!(out.is_file());
    assert_eq!(j["topology"]["closed_manifold"], true);
    assert_eq!(j["voxel"]["projected"], 0);
    assert!((j["voxel"]["cell"].as_f64().unwrap() - 0.1).abs() < 1e-12);
    let want_faces = j["topology"]["faces"].as_u64().unwrap() as usize;
    assert!(want_faces > 0, "expected non-empty voxel mesh");
    let m = load_and_check_closed(&out, want_faces);
    let src = fymesher_core::io::load(&ico()).unwrap();
    let bb = |mesh: &fymesher_core::TriMesh| {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &mesh.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    };
    let ((slo, shi), (mlo, mhi)) = (bb(&src), bb(&m));
    for k in 0..3 {
        assert!((mlo[k] - slo[k]).abs() <= 0.1 + 1e-6 && (mhi[k] - shi[k]).abs() <= 0.1 + 1e-6, "axis {k}: out [{}, {}] vs in [{}, {}]", mlo[k], mhi[k], slo[k], shi[k]);
    }
}

#[test]
fn budgets_write_a_directory_in_the_given_order() {
    let out = dir().join("ladder_out");
    let _ = std::fs::remove_dir_all(&out);
    let j = ok_json(&run(&[&"voxel", &ico(), &"-o", &out, &"--budgets", &"200,600"]));
    for (i, want) in [(0, 200), (1, 600)] {
        let p = out.join(format!("lod{i}.glb"));
        assert!(p.is_file());
        assert_eq!(j["lods"][i]["lod"]["faces"], want);
        load_and_check_closed(&p, want);
    }
}

#[test]
fn errors_are_one_line() {
    let d = dir();
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d.join("x.glb")]), "--faces N, --cell S or --budgets");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d.join("x.txt"), &"--cell", &"0.1"]), "unsupported output extension");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d.join("x.glb"), &"--cell", &"1e-6"]), "cap is");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d.join("x.glb"), &"--faces", &"0"]), ">= 1");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d.join("x.glb"), &"--budgets", &"10,-3"]), ">= 1");
    fails_with(&run(&[&"voxel", &d.join("missing.obj"), &"-o", &d.join("x.glb"), &"--faces", &"10"]), "not found");
    let file = d.join("a_file.glb");
    std::fs::write(&file, b"x").unwrap();
    fails_with(&run(&[&"voxel", &ico(), &"-o", &file, &"--budgets", &"10"]), "is a file");
    // an open sheet encloses no volume
    let sheet = d.join("sheet.obj");
    std::fs::write(&sheet, "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 4\n").unwrap();
    fails_with(&run(&[&"voxel", &sheet, &"-o", &d.join("x.glb"), &"--cell", &"0.05"]), "encloses no volume");
}

#[test]
fn l4ar_errors_are_one_line() {
    let d = dir();
    let x = d.join("y.glb");
    // flag conflicts: one line from the command, not clap's usage block
    fails_with(&run(&[&"voxel", &ico(), &"-o", &x, &"--faces", &"400", &"--cell", &"0.1"]), "--faces cannot be combined");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d, &"--faces", &"400", &"--budgets", &"100"]), "--faces cannot be combined");
    // budgets below 4 (a 2-face pillow is not a surface)
    fails_with(&run(&[&"voxel", &ico(), &"-o", &x, &"--faces", &"3"]), "below 4");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d.join("lods_b4"), &"--budgets", &"100,1"]), "below 4");
    // memory bound: a unit cube at cell 0.0005 would be ~72 M faces (it aborted before L4ar)
    let cube = d.join("unit_cube.obj");
    std::fs::write(&cube, "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nf 1 4 3\nf 1 3 2\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n").unwrap();
    fails_with(&run(&[&"voxel", &cube, &"-o", &x, &"--cell", &"0.0005"]), "memory bound");
    // the output must not overwrite the input
    let copy = d.join("ico_copy.obj");
    std::fs::copy(ico(), &copy).unwrap();
    fails_with(&run(&[&"voxel", &copy, &"-o", &copy, &"--cell", &"0.1"]), "output path is the input file");
}

#[test]
fn a_clamped_cell_is_noted_on_stderr() {
    // 10 faces -> a voxel surface of 80 faces would need a cell of 34 % of the box: clamped to 2 %
    let o = run(&[&"voxel", &ico(), &"-o", &dir().join("clamped.glb"), &"--faces", &"10"]);
    let j = ok_json(&o);
    assert_eq!(j["voxel"]["cell_clamped"], true);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("note:") && err.contains("clamped"), "stderr: {err}");
}

/// As `run`, under `timeout` and `prlimit --as` (a missing check must be a failed test, not a stalled or OOM-killed
/// runner). Needs `timeout` (coreutils) and `prlimit` (util-linux), as on the CI runner.
fn run_limited(secs: &str, as_bytes: &str, args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    let mut c = Command::new("timeout");
    c.args([secs, "prlimit", &format!("--as={as_bytes}"), env!("CARGO_BIN_EXE_fymesher")]);
    for a in args {
        c.arg(a.as_ref());
    }
    c.output().expect("timeout + prlimit must be installed")
}

fn csv(n: usize, v: &str) -> String {
    vec![v; n].join(",")
}

#[test]
fn t27_budgets_entry_count_is_bounded_and_refused_before_any_work() {
    let out = dir().join("t27_17");
    let _ = std::fs::remove_dir_all(&out);
    // 17 entries: one line, exit 2, nothing written (not even the directory)
    let o = run_limited("300", "6000000000", &[&"voxel", &ico(), &"-o", &out, &"--budgets", &csv(17, "100")]);
    fails_with(&o, "17 LODs, at most 16");
    assert!(!out.exists(), "nothing may be written");
    // refused before the mesh is loaded: a missing input is not what is reported
    let o = run_limited("300", "6000000000", &[&"voxel", &dir().join("missing.obj"), &"-o", &out, &"--budgets", &csv(17, "100")]);
    fails_with(&o, "17 LODs, at most 16");
}

#[test]
fn t27_budgets_at_the_entry_bound_run() {
    let out = dir().join("t27_16");
    let _ = std::fs::remove_dir_all(&out);
    let o = run_limited("300", "6000000000", &[&"voxel", &ico(), &"-o", &out, &"--budgets", &csv(16, "100")]);
    let j = ok_json(&o);
    assert_eq!(j["lods"].as_array().unwrap().len(), 16);
    for i in 0..16 {
        let p = out.join(format!("lod{i}.glb"));
        assert!(p.is_file(), "missing {}", p.display());
        assert_eq!(j["lods"][i]["lod"]["faces"], 100);
        load_and_check_closed(&p, 100);
    }
}

#[test]
fn t27_the_audit_repro_250_big_entries_is_one_line() {
    let out = dir().join("t27_250");
    let _ = std::fs::remove_dir_all(&out);
    let o = run_limited("400", "8000000000", &[&"voxel", &ico(), &"-o", &out, &"--budgets", &csv(250, "2000000")]);
    fails_with(&o, "250 LODs, at most 16");
    assert!(!out.exists());
}

#[test]
fn t27_face_counts_are_bounded() {
    let d = dir();
    let x = d.join("t27_faces.glb");
    let _ = std::fs::remove_file(&x);
    fails_with(&run(&[&"voxel", &ico(), &"-o", &x, &"--faces", &"99999999999999"]), "--faces 99999999999999 is above the maximum 10000000");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &x, &"--faces", &"10000001"]), "above the maximum 10000000");
    fails_with(&run(&[&"voxel", &ico(), &"-o", &d.join("t27_b"), &"--budgets", &"100,10000001"]), "above the maximum 10000000");
    assert!(!x.exists());
}

#[test]
fn t27_cell_error_prints_the_cell_in_short_form() {
    let x = dir().join("t27_cell.glb");
    let o = run(&[&"voxel", &ico(), &"-o", &x, &"--cell", &"1e-300"]);
    fails_with(&o, "cell 1e-300");
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.len() < 300, "{} characters: {err}", err.len());
    let o = run(&[&"voxel", &ico(), &"-o", &x, &"--budgets", &"100", &"--cell", &"1e-300"]);
    fails_with(&o, "cell 1e-300");
    assert!(o.stderr.len() < 300);
}

/// REV-FYM-T27: only the `cell <c>` token is shortened. The quickstart icosphere x 5e6 at `--cell 1000` needs 10006
/// nodes per axis; a plain replace of "1000" by "1e3" printed "needs 1e36 x 1e36 x 1e36".
#[test]
fn t27_cell_short_form_leaves_the_other_numbers() {
    let d = dir();
    let src = std::fs::read_to_string(ico()).unwrap();
    let big: String = src
        .lines()
        .map(|l| match l.strip_prefix("v ") {
            Some(r) => format!("v {}\n", r.split_whitespace().map(|x| format!("{}", x.parse::<f64>().unwrap() * 5e6)).collect::<Vec<_>>().join(" ")),
            None => format!("{l}\n"),
        })
        .collect();
    let p = d.join("t27_big.obj");
    std::fs::write(&p, big).unwrap();
    let o = run(&[&"voxel", &p, &"-o", &d.join("t27_big.glb"), &"--cell", &"1000"]);
    fails_with(&o, "cell 1e3 needs 10006 x 10006 x 10006 nodes; the cap is 2048 per axis");
}

/// REV-FYM-T27r: a real input where a node count equals the cell: an axis-aligned cube of side 99941000 at `--cell 1e4`
/// needs ceil(9994.1 + 2 x 2 + 0.382) + 1 = 10000 nodes per axis. Only the `cell ` token may become "1e4".
#[test]
fn t27r_a_node_count_equal_to_the_cell_is_not_shortened() {
    let d = dir();
    let s = 99941000.0f64;
    let mut obj = String::new();
    for i in 0..8 {
        let c = |b: usize| if i & b != 0 { s } else { 0.0 };
        obj.push_str(&format!("v {} {} {}\n", c(1), c(2), c(4)));
    }
    for f in ["1 3 4 2", "5 6 8 7", "1 2 6 5", "3 7 8 4", "1 5 7 3", "2 4 8 6"] {
        obj.push_str(&format!("f {f}\n"));
    }
    let p = d.join("t27r_cube.obj");
    std::fs::write(&p, obj).unwrap();
    let o = run(&[&"voxel", &p, &"-o", &d.join("t27r_cube.glb"), &"--cell", &"1e4"]);
    fails_with(&o, "cell 1e4 needs 10000 x 10000 x 10000 nodes; the cap is 2048 per axis");
}

/// FYM-FIX348: a fragment with no positive volume in an output of `voxel` is named on stderr and in `notes`. The
/// fixture is a tilted plate 0.9 cell thick: it breaks into pieces and the QEM flattens one of them.
#[test]
fn fix348_broken_fragments_are_never_silent() {
    let d = dir();
    let (ca, sa) = (0.2f64.cos(), 0.2f64.sin());
    let (cb, sb) = (0.1f64.cos(), 0.1f64.sin());
    let r = [[ca, -sa * cb, sa * sb], [sa, ca * cb, -ca * sb], [0.0, sb, cb]];
    let h = [1.0, 1.0, 0.9 * 0.025];
    let mut obj = String::new();
    for k in 0..8 {
        let p: [f64; 3] = std::array::from_fn(|i| if k >> i & 1 == 1 { h[i] } else { -h[i] });
        let v: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| r[i][j] * p[j]).sum());
        obj.push_str(&format!("v {:.9} {:.9} {:.9}\n", v[0], v[1], v[2]));
    }
    for q in [[1, 5, 7, 3], [2, 4, 8, 6], [1, 2, 6, 5], [3, 7, 8, 4], [1, 3, 4, 2], [5, 6, 8, 7]] {
        obj.push_str(&format!("f {} {} {}\nf {} {} {}\n", q[0], q[1], q[2], q[0], q[2], q[3]));
    }
    let input = d.join("fix348_plate.obj");
    std::fs::write(&input, obj).unwrap();
    let out = d.join("fix348_lods");
    let o = run(&[&"voxel", &input, &"-o", &out, &"--cell", &"0.05", &"--budgets", &"40", &"--allow-open", &"--allow-over-budget"]);
    let j = ok_json(&o);
    assert!(j["watertight_check"]["nonpositive_volume_components"].as_u64().unwrap() > 0, "fixture: {j}");
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("broken fragment"), "stderr: {err}");
    assert!(j["notes"].to_string().contains("broken fragment"), "{j}");
    // 4 faces for each piece against a budget of 40: the message names the pieces only when they do not fit
    let parts = j["lods"][0]["lod"]["components"].as_u64().unwrap();
    let why = j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap_or("");
    assert_eq!(why.contains("separate pieces"), 4 * parts > 40, "{parts} pieces: {why}");
    // a budget of 4 faces cannot hold two pieces: then they are the reason
    let o = run(&[&"voxel", &input, &"-o", &out, &"--cell", &"0.05", &"--budgets", &"4", &"--allow-open", &"--allow-over-budget"]);
    let j = ok_json(&o);
    assert!(j["lods"][0]["lod"]["components"].as_u64().unwrap() > 1, "fixture: {j}");
    assert!(j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap().contains("separate pieces"), "{j}");
}

fn bottomless_shell() -> String {
    // a sphere with a wall 0.2 cells thick and no bottom cap (below 150 degrees): outer and inner wall and the rim
    let (nu, nv, top) = (96usize, 64usize, 53usize);
    let mut obj = String::new();
    for j in 0..=top {
        let t = std::f64::consts::PI * j as f64 / nv as f64;
        for i in 0..nu {
            let p = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            for r in [1.0, 0.99] {
                obj.push_str(&format!("v {:.9} {:.9} {:.9}\n", r * t.sin() * p.cos(), r * t.sin() * p.sin(), r * t.cos()));
            }
        }
    }
    let id = |i: usize, j: usize, inner: usize| (j * nu + i % nu) * 2 + inner + 1;
    let mut quad = |q: [usize; 4]| obj.push_str(&format!("f {} {} {}\nf {} {} {}\n", q[0], q[1], q[2], q[0], q[2], q[3]));
    for j in 0..top {
        for i in 0..nu {
            quad([id(i, j, 0), id(i, j + 1, 0), id(i + 1, j + 1, 0), id(i + 1, j, 0)]);
            quad([id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)]);
        }
    }
    for i in 0..nu {
        quad([id(i + 1, top, 0), id(i, top, 0), id(i, top, 1), id(i + 1, top, 1)]);
    }
    obj
}

/// FYM-FIX348: without `--solid` a hollow shell that breaks is said once (stderr and `notes`); with it the line is
/// gone and the output is one piece. A budget that the pieces fit does not blame them.
#[test]
fn fix348_a_broken_thin_shell_is_said_and_solid_closes_it() {
    let d = dir();
    let input = d.join("fix348_shell.obj");
    std::fs::write(&input, bottomless_shell()).unwrap();
    let out = d.join("fix348_shell_out.obj");
    let o = run(&[&"voxel", &input, &"-o", &out, &"--cell", &"0.05"]);
    let j = ok_json(&o);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(err.matches("thinner than a cell and the surface is in").count(), 1, "stderr: {err}");
    assert!(err.contains("`--solid` leaves one piece"), "stderr: {err}");
    assert_eq!(j["voxel"]["thin_shell_pieces"], j["voxel"]["components"]);
    assert_eq!(j["voxel"]["thin_shell_pieces_solid"], 1);
    assert!(j["notes"].to_string().contains("thinner than a cell"), "{j}");
    assert_eq!(j["voxel"]["shell_nodes_filled"], 0, "{j}");
    let o = run(&[&"voxel", &input, &"-o", &out, &"--cell", &"0.05", &"--solid"]);
    let j = ok_json(&o);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!err.contains("thinner than a cell"), "stderr: {err}");
    assert_eq!(j["voxel"]["components"], 1, "{j}");
}

#[test]
fn fix352_solid_requires_cavity_fill() {
    let d = dir();
    let input = d.join("fix352.obj");
    std::fs::write(&input, bottomless_shell()).unwrap();
    let recipe = d.join("fix352.json");
    std::fs::write(&recipe, r#"{"recipe":1,"id":"fix352","steps":[
        {"do":"run","id":"v","module":"voxel.remesh","params":{"cell":0.05,"solid":true,"fill_cavities":false}},
        {"do":"save","path":"out.obj"}]}"#).unwrap();
    let o = run(&[&"run", &recipe, &input, &"-o", &d.join("fix352_out")]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("solid needs `fill_cavities`"));
}

/// FYM-FIX348: `run` recipes say the thin shell and the saved fragments of a `voxel.remesh` step too.
#[test]
fn fix348_run_recipes_say_the_thin_shell_and_the_fragments() {
    let d = dir();
    let input = d.join("fix348_run.obj");
    std::fs::write(&input, bottomless_shell()).unwrap();
    for (solid, attributes) in [(false, false), (false, true), (true, false)] {
        let recipe = d.join("fix348_run.json");
        std::fs::write(&recipe, format!(r#"{{"recipe": 1, "id": "fix348", "steps": [
            {{"do": "run", "id": "v", "module": "voxel.remesh", "params": {{"cell": 0.05, "solid": {solid}}}}},
            {{"do": "run", "id": "q", "module": "decimate.qem", "params": {{"target_faces": 40, "allow_volume_loss": true}}}},
            {{"do": "save", "path": "out.obj"}}]}}"#)).unwrap();
        let out = d.join(format!("fix348_run_{solid}_{attributes}"));
        let mut args: Vec<&dyn AsRef<std::ffi::OsStr>> = vec![&"run", &recipe, &input, &"-o", &out, &"--allow-open", &"--allow-over-budget"];
        if attributes {
            args.push(&"--attributes");
        }
        let o = run(&args);
        let j = ok_json(&o);
        let err = String::from_utf8_lossy(&o.stderr);
        let thin = usize::from(!solid);
        assert_eq!(err.matches("thinner than a cell and the surface is in").count(), thin, "{attributes}: {err}");
        assert_eq!(j["notes"].to_string().matches("thinner than a cell and the surface is in").count(), thin, "{attributes}: {j}");
        let broken = j["watertight_check"]["nonpositive_volume_components"].as_u64().unwrap() > 0;
        assert_eq!(err.contains("broken fragment"), broken, "{attributes}: {err}");
        assert_eq!(j["notes"].to_string().contains("broken fragment"), broken, "{attributes}: {j}");
        assert_eq!(broken, !solid, "{attributes}: fixture: {j}");
        if !attributes {
            let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
            assert_eq!(saved["notes"], j["notes"]);
        }
    }
}
