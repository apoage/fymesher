//! FYM-L5a CLI integration tests for `decimate.qem_vis` and `builtin:decimate-vis`:
//! - `fymesher run builtin:decimate-vis` vs `fymesher decimate` scored with `fymesher bench-score` (`mean_vis` lower
//!   and more outer triangles across 3 budgets);
//! - 1 vs 16 threads CLI byte-identity + single-shell do-no-harm CLI byte-identity;
//! - hostile CLI `--set` bounds and missing / stale `vis` recipe refusals (one-line `fymesher: ...` stderr, exit 2).

use std::path::PathBuf;
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;
use fymesher_core::{face_visibility, io, TriMesh, VisParams};
use serde_json::Value;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fymesher"))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_qem_vis_cli_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().expect("spawn fymesher")
}

fn run_cli_threads(args: &[&str], threads: usize) -> Output {
    Command::new(bin())
        .args(args)
        .env("RAYON_NUM_THREADS", threads.to_string())
        .output()
        .expect("spawn fymesher")
}

fn double_shell(sub: u32) -> TriMesh {
    let o = icosphere(1.0, sub);
    let n = o.positions.len() as u32;
    let mut pos = o.positions.clone();
    pos.extend(o.positions.iter().map(|p| [p[0] * 0.97, p[1] * 0.97, p[2] * 0.97]));
    let mut tri = o.triangles.clone();
    tri.extend(o.triangles.iter().map(|t| [t[0] + n, t[1] + n, t[2] + n]));
    TriMesh::new(pos, tri)
}

#[test]
fn cli_builtin_decimate_vis_beats_plain_qem_mean_vis_on_double_shell_3_budgets() {
    let d = test_dir("ds_bench_score");
    let ds = double_shell(4); // 10,240 tris
    let ds_path = d.join("dshell.glb");
    io::save_glb(&ds_path, &ds).unwrap();
    let ds_s = ds_path.to_str().unwrap();

    for budget in [2000usize, 1000, 500] {
        let plain_path = d.join(format!("plain_{budget}.glb"));
        let vis_dir = d.join(format!("vis_{budget}"));
        let vis_path = vis_dir.join("out.glb");
        let b_str = budget.to_string();
        let set_b = format!("budget.tris={budget}");

        let o_plain = run_cli(&["decimate", ds_s, "-o", plain_path.to_str().unwrap(), "--target-faces", &b_str]);
        assert!(o_plain.status.success(), "{}", String::from_utf8_lossy(&o_plain.stderr));

        let o_vis = run_cli(&["run", "builtin:decimate-vis", ds_s, "-o", vis_dir.to_str().unwrap(), "--set", &set_b]);
        assert!(o_vis.status.success(), "{}", String::from_utf8_lossy(&o_vis.stderr));

        let m_plain = io::load(&plain_path).unwrap();
        let m_vis = io::load(&vis_path).unwrap();
        let outer_plain = face_visibility(&m_plain, &VisParams::default()).unwrap().score.iter().filter(|&&s| s > 0.0).count();
        let outer_vis = face_visibility(&m_vis, &VisParams::default()).unwrap().score.iter().filter(|&&s| s > 0.0).count();
        assert!(outer_vis > outer_plain, "budget {budget}: outer_vis={outer_vis} <= outer_plain={outer_plain}");

        let sc_plain_out = run_cli(&["bench-score", ds_s, plain_path.to_str().unwrap(), "--samples", "40000", "--json"]);
        assert!(sc_plain_out.status.success(), "{}", String::from_utf8_lossy(&sc_plain_out.stderr));
        let j_plain: Value = serde_json::from_slice(&sc_plain_out.stdout).unwrap();

        let sc_vis_out = run_cli(&["bench-score", ds_s, vis_path.to_str().unwrap(), "--samples", "40000", "--json"]);
        assert!(sc_vis_out.status.success(), "{}", String::from_utf8_lossy(&sc_vis_out.stderr));
        let j_vis: Value = serde_json::from_slice(&sc_vis_out.stdout).unwrap();

        let mv_plain = j_plain["metrics"]["mean_vis"].as_f64().unwrap();
        let mv_vis = j_vis["metrics"]["mean_vis"].as_f64().unwrap();
        assert!(mv_vis < mv_plain, "budget {budget}: weighted mean_vis {mv_vis} >= plain {mv_plain}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn cli_builtin_decimate_vis_1_vs_16_threads_and_do_no_harm_byte_identical() {
    let d = test_dir("det_and_single");

    // 1. 1 vs 16 threads byte-identical on double shell.
    let ds_path = d.join("ds.glb");
    io::save_glb(&ds_path, &double_shell(3)).unwrap();
    let out1 = d.join("t1");
    let out16 = d.join("t16");
    let o1 = run_cli_threads(
        &["run", "builtin:decimate-vis", ds_path.to_str().unwrap(), "-o", out1.to_str().unwrap(), "--set", "budget.tris=500"],
        1,
    );
    let o16 = run_cli_threads(
        &["run", "builtin:decimate-vis", ds_path.to_str().unwrap(), "-o", out16.to_str().unwrap(), "--set", "budget.tris=500"],
        16,
    );
    assert!(o1.status.success() && o16.status.success());
    assert_eq!(std::fs::read(out1.join("out.glb")).unwrap(), std::fs::read(out16.join("out.glb")).unwrap());

    // 2. Single closed shell: `builtin:decimate-vis` == `fymesher decimate` byte-for-byte.
    let ico_path = d.join("ico.glb");
    io::save_glb(&ico_path, &icosphere(1.0, 3)).unwrap();
    let plain_glb = d.join("ico_plain.glb");
    let vis_out = d.join("ico_vis");
    let op = run_cli(&["decimate", ico_path.to_str().unwrap(), "-o", plain_glb.to_str().unwrap(), "--target-faces", "300"]);
    let ov = run_cli(&[
        "run",
        "builtin:decimate_vis",
        ico_path.to_str().unwrap(),
        "-o",
        vis_out.to_str().unwrap(),
        "--set",
        "budget.tris=300",
    ]);
    assert!(op.status.success() && ov.status.success());
    assert_eq!(std::fs::read(&plain_glb).unwrap(), std::fs::read(vis_out.join("out.glb")).unwrap());

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn cli_qem_vis_hostile_params_and_stale_or_missing_vis_exit_2_one_line() {
    let d = test_dir("hostile");
    let missing_mesh = d.join("never_loaded.glb");
    let missing_s = missing_mesh.to_str().unwrap();

    let rec_no_vis = d.join("no_vis.json");
    std::fs::write(
        &rec_no_vis,
        r#"{"recipe":1,"id":"no-vis","steps":[{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":50}}]}"#,
    )
    .unwrap();
    let rec_stale = d.join("stale_vis.json");
    std::fs::write(
        &rec_stale,
        r#"{"recipe":1,"id":"stale","steps":[{"do":"run","id":"v","module":"analysis.visibility"},{"do":"run","id":"s","module":"topo.split_pinch"},{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":50}}]}"#,
    )
    .unwrap();

    let no_vis_s = rec_no_vis.to_str().unwrap();
    let stale_s = rec_stale.to_str().unwrap();
    let out_dir = d.join("out_never_created");
    let out_s = out_dir.to_str().unwrap();

    let cases: &[(&str, &[&str], &str)] = &[
        (
            "zero_target",
            &["run", "builtin:decimate-vis", missing_s, "-o", out_s, "--set", "decimate.target_faces=0"],
            "target_faces",
        ),
        (
            "w_floor_zero",
            &["run", "builtin:decimate-vis", missing_s, "-o", out_s, "--set", "decimate.w_floor=0.0"],
            "w_floor",
        ),
        (
            "w_floor_above_one",
            &["run", "builtin:decimate-vis", missing_s, "-o", out_s, "--set", "decimate.w_floor=1.5"],
            "w_floor",
        ),
        (
            "vis_low_ge_high",
            &[
                "run",
                "builtin:decimate-vis",
                missing_s,
                "-o",
                out_s,
                "--set",
                "decimate.vis_low=0.3",
                "--set",
                "decimate.vis_high=0.2",
            ],
            "vis_low",
        ),
        (
            "unknown_param",
            &["run", "builtin:decimate-vis", missing_s, "-o", out_s, "--set", "decimate.bogus=1"],
            "bogus",
        ),
        ("missing_vis_slot", &["run", no_vis_s, missing_s, "-o", out_s], "input 'vis'"),
        ("stale_vis_slot", &["run", stale_s, missing_s, "-o", out_s], "is stale"),
    ];

    for &(name, args, needle) in cases {
        let o = run_cli(args);
        assert_eq!(o.status.code(), Some(2), "[{name}] expected exit 2, got {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
        let stderr = String::from_utf8_lossy(&o.stderr);
        let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 1, "[{name}] expected single-line stderr, got: {stderr:?}");
        assert!(lines[0].starts_with("fymesher: ") && lines[0].contains(needle), "[{name}] {stderr:?}");
        assert!(!out_dir.exists(), "[{name}] out_dir must not be created on pre-load failure");
    }
    let _ = std::fs::remove_dir_all(&d);
}
