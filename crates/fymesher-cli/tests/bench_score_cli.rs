//! `fymesher bench-score` (FYM-L2a): one JSON row per call, a typed status (exit 0) for broken candidates, bounded
//! `--samples`, identical metrics on 1 and 16 threads.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bench_score_cli_tests");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The repo's quickstart icosphere (closed, 1280 faces).
fn ico() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj")
}

fn fixture(name: &str, body: &str) -> PathBuf {
    let p = dir().join(name);
    std::fs::write(&p, body).unwrap();
    p
}

/// The quickstart icosphere with every coordinate scaled by `s`.
fn ico_scaled(name: &str, s: f64) -> PathBuf {
    let src = std::fs::read_to_string(ico()).unwrap();
    let body: String = src
        .lines()
        .map(|l| match l.strip_prefix("v ") {
            Some(r) => format!("v {}\n", r.split_whitespace().map(|x| (x.parse::<f64>().unwrap() * s).to_string()).collect::<Vec<_>>().join(" ")),
            None => format!("{l}\n"),
        })
        .collect();
    fixture(name, &body)
}

fn run_env(env: &[(&str, &str)], args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["120", "prlimit", "--as=4000000000"]).arg(env!("CARGO_BIN_EXE_fymesher"));
    for (k, v) in env {
        c.env(k, v);
    }
    for a in args {
        c.arg(a.as_ref());
    }
    c.output().expect("timeout + prlimit must be installed")
}

fn run(args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    run_env(&[], args)
}

fn ok_json(o: &Output) -> serde_json::Value {
    assert_eq!(o.status.code(), Some(0), "failed: {}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap()
}

fn fails_with(o: &Output, needle: &str) {
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "expected exit 2: {err}");
    assert!(!err.contains("panicked") && !err.contains("internal error"), "panic: {err}");
    assert!(err.contains(needle), "stderr lacks {needle:?}: {err}");
    assert_eq!(err.lines().filter(|l| l.starts_with("fymesher:")).count(), 1, "one line: {err}");
}

const COLUMNS: &[&str] = &[
    "mean_vis", "p99_vis", "haus_vis", "mean_all", "p99_all", "haus_all", "normal_dev_vis_deg", "normal_dev_vis_p95_deg",
    "back_facing_vis_share", "sil_iou_mean", "sil_iou_min", "sil_contour_px_mean", "sil_contour_px_max", "bake_miss_share",
    "bake_wrong_share", "bake_normal_err_deg", "bake_calibrated", "dev_out_p99", "dev_out_max", "dev_in_p99", "dev_in_max",
    "hidden_tri_share", "hidden_area_share", "sliver_area_share", "sliver_tri_share", "area_out", "area_ratio",
    "component_coverage", "manifold", "watertight", "components_out", "pinch_vertices", "boundary_edges",
];

#[test]
fn identical_meshes_row() {
    let j = ok_json(&run(&[&"bench-score", &ico(), &ico(), &"--samples", &"20000", &"--json"]));
    assert_eq!(j["schema"], "fymesher.bench_score/1");
    assert_eq!(j["status"], "ok");
    assert_eq!(j["status_detail"], "");
    assert_eq!(j["truth"], "input");
    assert_eq!(j["tris_out"], 1280);
    assert!(j["design"].is_null() && j["design_faces"].is_null());
    let m = &j["metrics"];
    for k in COLUMNS {
        assert!(m.get(*k).is_some(), "metrics.{k} missing: {m}");
    }
    assert_eq!(m.as_object().unwrap().len(), COLUMNS.len(), "metrics has extra keys: {m}");
    for k in ["mean_vis", "haus_vis", "mean_all", "haus_all", "bake_miss_share", "bake_wrong_share", "sil_contour_px_max"] {
        assert!(m[k].as_f64().unwrap().abs() < 1e-12, "{k} = {}", m[k]);
    }
    assert_eq!(m["sil_iou_min"], 1.0);
    assert_eq!(m["bake_calibrated"], false);
    assert_eq!(m["watertight"], true);
    assert_eq!(m["boundary_edges"], 0);
    assert_eq!(m["hidden_area_share"], 0.0);
    assert_eq!(m["sliver_area_share"], 0.0);
    assert_eq!(m["sliver_tri_share"], 0.0);
    assert_eq!(m["back_facing_vis_share"], 0.0);
    assert!(m["area_out"].as_f64().unwrap() > 0.0);
    assert!((m["area_ratio"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!((m["component_coverage"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(j["views"].as_array().unwrap().len(), 32);
    assert_eq!(j["params"]["samples"], 20000);
    assert_eq!(j["params"]["sil_width"], 512);
    assert!(j["peak_rss_mb"].as_f64().unwrap() > 0.0);
}

#[test]
fn broken_candidates_are_rows_with_a_status() {
    let r = ico();
    let nan = fixture("nan.obj", "v 0 0 0\nv nan 0 0\nv 0 1 0\nf 1 2 3\n");
    let empty = fixture("empty.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\n");
    let flat = fixture("flat.obj", "v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n");
    for (c, st) in [(&nan, "non_finite"), (&empty, "empty"), (&flat, "zero_area")] {
        let o = run(&[&"bench-score", &r, c, &"--json"]);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!err.contains("panicked") && !err.contains("internal error"), "{err}");
        let j = ok_json(&o);
        assert_eq!(j["status"], st, "{}", c.display());
        assert!(!j["status_detail"].as_str().unwrap().is_empty());
        for k in COLUMNS.iter().filter(|k| **k != "bake_calibrated") {
            assert!(j["metrics"][*k].is_null(), "{st}: metrics.{k} = {}", j["metrics"][*k]);
        }
        assert!(j["views"].as_array().unwrap().is_empty());
    }
}

#[test]
fn input_errors_exit_2() {
    let r = ico();
    fails_with(&run(&[&"bench-score", &r, &dir().join("missing.obj")]), "not found");
    fails_with(&run(&[&"bench-score", &dir().join("missing_ref.obj"), &r]), "not found");
    fails_with(&run(&[&"bench-score", &r, &fixture("x.ply", "ply\n")]), "unsupported candidate extension .ply");
    // a reference must be usable: NaN / empty references are the bench's error, not an arm's row
    fails_with(&run(&[&"bench-score", &fixture("ref_nan.obj", "v 0 0 0\nv nan 0 0\nv 0 1 0\nf 1 2 3\n"), &r]), "NaN/inf");
    fails_with(&run(&[&"bench-score", &r, &r, &"--design", &fixture("design_empty.obj", "v 0 0 0\n")]), "has no faces");
    fails_with(&run(&[&"bench-score", &r, &r, &"--seed", &"-1"]), "--seed");
}

#[test]
fn samples_bounded() {
    let r = ico();
    for v in ["10000001", "99999999999", "99999999999999999999999"] {
        let o = run(&[&"bench-score", &r, &r, &"--samples", &v]);
        fails_with(&o, "above the maximum 10000000");
        fails_with(&o, v);
    }
    fails_with(&run(&[&"bench-score", &r, &r, &"--samples", &"0"]), "--samples must be a positive integer");
    fails_with(&run(&[&"bench-score", &r, &r, &"--samples", &"1.5"]), "--samples expects an integer");
    // the bound itself is accepted by the parser (the run is cut short by an empty candidate: no samples drawn)
    let empty = fixture("empty_bound.obj", "v 0 0 0\n");
    assert_eq!(ok_json(&run(&[&"bench-score", &r, &empty, &"--samples", &"10000000"]))["status"], "empty");
}

#[test]
fn design_mode_reports_dev_against_the_reference() {
    let input = ico_scaled("ico_105.obj", 1.05);
    let j = ok_json(&run(&[&"bench-score", &input, &ico(), &"--design", &ico(), &"--samples", &"5000"]));
    assert_eq!(j["truth"], "design");
    assert_eq!(j["design_faces"], 1280);
    let m = &j["metrics"];
    assert!(m["mean_vis"].as_f64().unwrap().abs() < 1e-12);
    let d = j["d"].as_f64().unwrap();
    let dev = m["dev_out_max"].as_f64().unwrap() * d;
    assert!(dev > 0.04 && dev < 0.051, "dev_out_max {dev} (the input is 5 % larger)");
}

#[test]
fn identical_metrics_on_1_and_16_threads() {
    let r = ico();
    let c = ico_scaled("ico_097.obj", 0.97);
    let rows: Vec<serde_json::Value> = ["1", "16"]
        .iter()
        .map(|t| ok_json(&run_env(&[("RAYON_NUM_THREADS", t)], &[&"bench-score", &r, &c, &"--samples", &"30000"])))
        .collect();
    for k in ["metrics", "truth_to_candidate", "candidate_to_truth", "bake", "views", "d", "params"] {
        assert_eq!(rows[0][k], rows[1][k], "{k} differs between 1 and 16 threads");
    }
    assert!(rows[0]["metrics"]["mean_vis"].as_f64().unwrap() > 0.0);
}

#[test]
fn samples_help_states_the_bound() {
    let o = run(&[&"bench-score", &"--help"]);
    let h = String::from_utf8_lossy(&o.stdout);
    assert!(h.contains("at most 1e7"), "{h}");
    assert!(h.contains("Example:"), "{h}");
}

#[test]
fn guard_fields_open_sliver_and_scale_invariance() {
    let h = 1.0_f64.to_radians().tan();
    let make_pair = |tag: &str, s: f64, tx: f64, ty: f64, tz: f64| -> (PathBuf, PathBuf) {
        let v = |x: f64, y: f64, z: f64| format!("v {} {} {}\n", x * s + tx, y * s + ty, z * s + tz);
        // Unit square reference (2 right triangles, d = sqrt(2), d^2 = 2)
        let ref_body = format!(
            "{}{}{}{}f 1 2 3\nf 1 3 4\n",
            v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(1.0, 1.0, 0.0), v(0.0, 1.0, 0.0),
        );
        // Candidate: unit square (4 boundary edges) + 1 deg needle (3 boundary edges) + 1 collinear zero-area tri (3)
        let cand_body = format!(
            "{ref_body}{}{}{}{}f 5 6 7\n{}{}{}f 8 9 10\n",
            v(0.0, 0.0, 0.1), v(1.0, 0.0, 0.1), v(0.0, h, 0.1), "",
            v(0.0, 0.0, 0.2), v(1.0, 0.0, 0.2), v(2.0, 0.0, 0.2),
        );
        (fixture(&format!("ref_{tag}.obj"), &ref_body), fixture(&format!("cand_{tag}.obj"), &cand_body))
    };
    let (r0, c0) = make_pair("1", 1.0, 0.0, 0.0, 0.0);
    let m0 = ok_json(&run(&[&"bench-score", &r0, &c0, &"--samples", &"2000", &"--json"]))["metrics"].clone();
    assert_eq!(m0["boundary_edges"], 10);
    assert!((m0["sliver_tri_share"].as_f64().unwrap() - 0.5).abs() < 1e-12, "{m0}");
    let needle_area = 0.5 * h;
    let exp_sliver_area = needle_area / (1.0 + needle_area);
    let exp_area_out = (1.0 + needle_area) / 2.0; // truth d^2 = 2
    assert!((m0["sliver_area_share"].as_f64().unwrap() - exp_sliver_area).abs() < 1e-12, "{m0}");
    assert!((m0["area_out"].as_f64().unwrap() - exp_area_out).abs() < 1e-12, "{m0}");
    for (tag, s, tx, ty, tz) in [("1e-3", 1e-3, 1.5, -2.5, 3.5), ("1e3", 1e3, -1e4, 2e4, -3e4)] {
        let (r, c) = make_pair(tag, s, tx, ty, tz);
        let m = ok_json(&run(&[&"bench-score", &r, &c, &"--samples", &"2000", &"--json"]))["metrics"].clone();
        assert_eq!(m["boundary_edges"], m0["boundary_edges"], "{tag}");
        for k in ["hidden_area_share", "sliver_area_share", "sliver_tri_share", "area_out"] {
            let (a, b) = (m[k].as_f64().unwrap(), m0[k].as_f64().unwrap());
            assert!((a - b).abs() < 1e-9, "{tag} {k}: {a} vs {b}");
        }
    }
}

#[cfg(unix)]
#[test]
fn t32_r4_bench_score_every_file_arg_rejects_fifo_under_timeout_20() {
    let sub = dir().join(format!("t32_bs_fifo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sub);
    std::fs::create_dir_all(&sub).unwrap();
    let fifo = sub.join("pipe.obj");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success(), "mkfifo");
    let r = ico();

    let run_t20 = |args: &[&dyn AsRef<std::ffi::OsStr>]| -> Output {
        let mut c = Command::new("timeout");
        c.args(["20", "prlimit", "--as=4000000000"]).arg(env!("CARGO_BIN_EXE_fymesher"));
        for a in args {
            c.arg(a.as_ref());
        }
        c.output().expect("timeout + prlimit must be installed")
    };

    for (tag, argv) in [
        ("bench-score reference", vec![&"bench-score" as &dyn AsRef<std::ffi::OsStr>, &fifo, &r]),
        ("bench-score candidate", vec![&"bench-score", &r, &fifo]),
        ("bench-score --design", vec![&"bench-score", &r, &r, &"--design", &fifo]),
    ] {
        let o = run_t20(&argv);
        assert_eq!(o.status.code(), Some(2), "[{tag}] expected exit 2, got {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
        fails_with(&o, "is not a regular file");
    }
    let _ = std::fs::remove_dir_all(&sub);
}

#[test]
fn m2_cli_guard_keys_flipped_cube_and_two_component_removal() {
    let cube_obj = |ox: f64, flip_top: bool| -> String {
        let mut s = String::new();
        for (x, y, z) in [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
        ] {
            s.push_str(&format!("v {} {} {}\n", x + ox, y, z));
        }
        let faces: [[usize; 3]; 12] = [
            [1, 3, 2], [1, 4, 3], // -z
            [5, 6, 7], [5, 7, 8], // +z
            [1, 2, 6], [1, 6, 5], // -y
            [3, 4, 8], [3, 8, 7], // +y
            [2, 3, 7], [2, 7, 6], // +x
            [4, 1, 5], [4, 5, 8], // -x
        ];
        for (idx, mut f) in faces.into_iter().enumerate() {
            if flip_top && (idx == 2 || idx == 3) {
                f.swap(1, 2);
            }
            s.push_str(&format!("f {} {} {}\n", f[0], f[1], f[2]));
        }
        s
    };

    // 1. Cube with one flipped face (+z): back_facing_vis_share ~ 1/6, normal_dev_vis_p95_deg ~ 180.
    let c_ref = fixture("m2_cube_ref.obj", &cube_obj(0.0, false));
    let c_flip = fixture("m2_cube_flip1.obj", &cube_obj(0.0, true));
    let mf = ok_json(&run(&[&"bench-score", &c_ref, &c_flip, &"--samples", &"20000", &"--json"]))["metrics"].clone();
    assert!((mf["back_facing_vis_share"].as_f64().unwrap() - 1.0 / 6.0).abs() < 0.015, "{mf}");
    assert!((mf["normal_dev_vis_p95_deg"].as_f64().unwrap() - 180.0).abs() < 1e-6, "{mf}");
    assert!((mf["area_ratio"].as_f64().unwrap() - 1.0).abs() < 1e-12, "{mf}");
    assert!((mf["component_coverage"].as_f64().unwrap() - 1.0).abs() < 1e-12, "{mf}");

    // 2. Two-component mesh with one component removed: area_ratio = 0.5, component_coverage = 0.5.
    let mut two = cube_obj(0.0, false);
    for (x, y, z) in [
        (3.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 1.0, 0.0), (3.0, 1.0, 0.0),
        (3.0, 0.0, 1.0), (4.0, 0.0, 1.0), (4.0, 1.0, 1.0), (3.0, 1.0, 1.0),
    ] {
        two.push_str(&format!("v {x} {y} {z}\n"));
    }
    for [a, b, c] in [
        [1, 3, 2], [1, 4, 3], [5, 6, 7], [5, 7, 8], [1, 2, 6], [1, 6, 5],
        [3, 4, 8], [3, 8, 7], [2, 3, 7], [2, 7, 6], [4, 1, 5], [4, 5, 8],
    ] {
        two.push_str(&format!("f {} {} {}\n", a + 8, b + 8, c + 8));
    }
    let two_ref = fixture("m2_two_cubes.obj", &two);
    let m2 = ok_json(&run(&[&"bench-score", &two_ref, &c_ref, &"--samples", &"10000", &"--json"]))["metrics"].clone();
    assert!((m2["area_ratio"].as_f64().unwrap() - 0.5).abs() < 1e-12, "{m2}");
    assert!((m2["component_coverage"].as_f64().unwrap() - 0.5).abs() < 0.01, "{m2}");

    // 3. Deterministic across 1 vs 16 threads on non-trivial M2 guard values.
    let rows: Vec<serde_json::Value> = ["1", "16"]
        .iter()
        .map(|t| ok_json(&run_env(&[("RAYON_NUM_THREADS", t)], &[&"bench-score", &two_ref, &c_flip, &"--samples", &"10000"])))
        .collect();
    assert_eq!(rows[0]["metrics"], rows[1]["metrics"]);
}

#[test]
fn deviation_guard_cli_bump_delete_zero_excess_and_errors() {
    let cube_obj = |drop_top: bool, add_bump: bool| -> String {
        let mut s = String::new();
        for (x, y, z) in [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
        ] {
            s.push_str(&format!("v {x} {y} {z}\n"));
        }
        if add_bump {
            s.push_str("v 0.5 0.5 1.05\nv 0.52 0.5 1.05\nv 0.5 0.52 1.05\n");
        }
        let faces: [[usize; 3]; 12] = [
            [1, 3, 2], [1, 4, 3], // -z
            [5, 6, 7], [5, 7, 8], // +z
            [1, 2, 6], [1, 6, 5], // -y
            [3, 4, 8], [3, 8, 7], // +y
            [2, 3, 7], [2, 7, 6], // +x
            [4, 1, 5], [4, 5, 8], // -x
        ];
        for (i, f) in faces.into_iter().enumerate() {
            if drop_top && (i == 2 || i == 3) {
                continue;
            }
            s.push_str(&format!("f {} {} {}\n", f[0], f[1], f[2]));
        }
        if add_bump {
            s.push_str("f 9 10 11\n");
        }
        s
    };

    let c_ref = fixture("dg_cube_ref.obj", &cube_obj(false, false));
    let c_bump = fixture("dg_cube_bump.obj", &cube_obj(false, true));
    let c_del = fixture("dg_cube_del.obj", &cube_obj(true, false));

    // (1) Invented bump fails dev_out side.
    let j_bump = ok_json(&run(&[
        &"bench-score", &c_ref, &c_bump, &"--design", &c_ref,
        &"--unreg", &c_ref, &"--delta-inj", &"0", &"--samples", &"10000", &"--json",
    ]));
    assert_eq!(j_bump["truth"], "design");
    assert_eq!(j_bump["deviation_guard"]["guard"], "fail");
    assert_eq!(j_bump["deviation_guard"]["passed"], false);
    assert!(j_bump["deviation_guard"]["excess_out_max"].as_f64().unwrap() > 0.02);
    assert!(j_bump["deviation_guard"]["excess_in_max"].as_f64().unwrap().abs() < 1e-12);

    // (2) Deleted visible face fails dev_in side.
    let j_del = ok_json(&run(&[
        &"bench-score", &c_ref, &c_del, &"--design", &c_ref,
        &"--unreg", &c_ref, &"--delta-inj", &"0", &"--samples", &"10000", &"--json",
    ]));
    assert_eq!(j_del["deviation_guard"]["guard"], "fail");
    assert_eq!(j_del["deviation_guard"]["passed"], false);
    assert!(j_del["deviation_guard"]["excess_out_max"].as_f64().unwrap().abs() < 1e-12);
    assert!(j_del["deviation_guard"]["excess_in_max"].as_f64().unwrap() > 0.25);

    // (3) Candidate identical to unreg has excess 0 and passes on design / calibrated generated-no-truth,
    //     and stays uncalibrated on uncalibrated generated-no-truth.
    let j_zero = ok_json(&run(&[
        &"bench-score", &c_ref, &c_ref, &"--design", &c_ref,
        &"--unreg", &c_ref, &"--delta-inj", &"0", &"--samples", &"5000", &"--json",
    ]));
    let dg = &j_zero["deviation_guard"];
    assert_eq!(dg["guard"], "pass");
    assert_eq!(dg["passed"], true);
    for k in ["excess_out_p99", "excess_out_max", "excess_in_p99", "excess_in_max"] {
        assert_eq!(dg[k].as_f64().unwrap(), 0.0, "{k} = {}", dg[k]);
    }
    let j_gen_uncal = ok_json(&run(&[
        &"bench-score", &c_ref, &c_ref, &"--generated-no-truth",
        &"--unreg", &c_ref, &"--samples", &"5000", &"--json",
    ]));
    assert_eq!(j_gen_uncal["truth"], "generated-no-truth");
    assert_eq!(j_gen_uncal["deviation_guard"]["guard"], "uncalibrated");
    assert_eq!(j_gen_uncal["deviation_guard"]["g"], 0.01);
    let j_gen_cal = ok_json(&run(&[
        &"bench-score", &c_ref, &c_ref, &"--generated-no-truth",
        &"--unreg", &c_ref, &"--degrader-calibrated", &"--delta-inj", &"0.01", &"--samples", &"5000", &"--json",
    ]));
    assert_eq!(j_gen_cal["deviation_guard"]["guard"], "pass");
    assert_eq!(j_gen_cal["deviation_guard"]["g"], 0.015);

    // (4) Without --unreg, metrics and top-level schema omit deviation_guard completely.
    let j_plain = ok_json(&run(&[&"bench-score", &c_ref, &c_ref, &"--samples", &"2000", &"--json"]));
    assert!(j_plain.get("deviation_guard").is_none());
    assert!(j_plain.get("unreg").is_none());
    assert!(j_plain.get("unreg_status").is_none());

    // Thread determinism with --unreg.
    let rows: Vec<serde_json::Value> = ["1", "16"]
        .iter()
        .map(|t| ok_json(&run_env(&[("RAYON_NUM_THREADS", t)], &[
            &"bench-score", &c_ref, &c_bump, &"--design", &c_ref,
            &"--unreg", &c_ref, &"--delta-inj", &"0.01", &"--samples", &"5000",
        ])))
        .collect();
    assert_eq!(rows[0]["deviation_guard"], rows[1]["deviation_guard"]);

    // Broken --unreg yields status row (exit 0) with guard=fail.
    let empty = fixture("dg_empty.obj", "v 0 0 0\n");
    let j_broken = ok_json(&run(&[
        &"bench-score", &c_ref, &c_ref, &"--design", &c_ref,
        &"--unreg", &empty, &"--delta-inj", &"0", &"--samples", &"2000",
    ]));
    assert_eq!(j_broken["unreg_status"], "empty");
    assert_eq!(j_broken["deviation_guard"]["guard"], "fail");
    assert!(j_broken["deviation_guard"]["excess_out_max"].is_null());

    // Invalid flag combinations exit 2 with one-line errors.
    fails_with(&run(&[&"bench-score", &c_ref, &c_ref, &"--delta-inj", &"0.01"]), "--unreg");
    fails_with(&run(&[&"bench-score", &c_ref, &c_ref, &"--degrader-calibrated"]), "--unreg");
    fails_with(&run(&[&"bench-score", &c_ref, &c_ref, &"--design", &c_ref, &"--generated-no-truth"]), "cannot be combined");
    fails_with(&run(&[&"bench-score", &c_ref, &c_ref, &"--unreg", &c_ref, &"--delta-inj", &"-0.01"]), "--delta-inj");
    fails_with(&run(&[&"bench-score", &c_ref, &c_ref, &"--unreg", &c_ref, &"--delta-inj", &"nan"]), "--delta-inj");
    fails_with(&run(&[&"bench-score", &c_ref, &c_ref, &"--unreg", &c_ref, &"--delta-inj", &"inf"]), "--delta-inj");
    fails_with(&run(&[&"bench-score", &c_ref, &c_ref, &"--unreg", &dir().join("no_unreg.obj")]), "not found");
}

#[cfg(unix)]
#[test]
fn deviation_guard_unreg_rejects_fifo_under_timeout_20() {
    let sub = dir().join(format!("dg_unreg_fifo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sub);
    std::fs::create_dir_all(&sub).unwrap();
    let fifo = sub.join("pipe.obj");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success(), "mkfifo");
    let r = ico();
    let mut c = Command::new("timeout");
    c.args(["20", "prlimit", "--as=4000000000"]).arg(env!("CARGO_BIN_EXE_fymesher"));
    c.args(["bench-score"]).arg(&r).arg(&r).args(["--unreg"]).arg(&fifo);
    let o = c.output().expect("timeout + prlimit must be installed");
    fails_with(&o, "is not a regular file");
    let _ = std::fs::remove_dir_all(&sub);
}
