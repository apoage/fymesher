//! A closed rippled plate. A small turn on the top can carry it through the
//! underside. Disable the independent volume stop to exercise late placements.
use std::fmt::Write;
use std::process::Command;

fn plate() -> String {
    let mut s = String::new();
    for layer in 0..2 {
        for i in 0..36 {
            let z = ((11 * i * i + 3 * i) % 41 - 4 * layer) as f64 / 100.;
            writeln!(s, "v {} {} {z}", i % 6, i / 6).unwrap();
        }
    }
    for i in 7..36 {
        if i % 6 == 0 {
            continue;
        }
        for [a, b, c] in [[i - 7, i - 6, i], [i - 7, i, i - 1]] {
            writeln!(s, "f {} {} {}", a + 1, b + 1, c + 1).unwrap();
            writeln!(s, "f {} {} {}", c + 37, b + 37, a + 37).unwrap();
        }
    }
    for edge in [
        1, 2, 3, 4, 5, 6, 12, 18, 24, 30, 36, 35, 34, 33, 32, 31, 25, 19, 13, 7, 1,
    ]
    .windows(2)
    {
        let (a, b) = (edge[0], edge[1]);
        writeln!(s, "f {b} {a} {}\nf {b} {} {}", a + 36, a + 36, b + 36).unwrap();
    }
    s
}

#[test]
fn decimate_guard_folds_keeps_the_plate_right_side_out() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("folds");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("plate.obj");
    std::fs::write(&src, plate()).unwrap();
    let run = |extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .arg("decimate")
            .arg(&src)
            .arg("-o")
            .arg(dir.join("low.obj"))
            .args(["--target-faces", "28", "--allow-volume-loss"])
            .args(extra)
            .output()
            .unwrap();
        let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert!(out.status.success(), "{j}");
        let warning = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            warning.contains("of visible samples face backwards"),
            extra.is_empty()
        );
        if !extra.is_empty() {
            assert!(j["stats"]["recovery"]["collapses"].as_u64().unwrap() > 0);
        }
        assert!(j["stats"]["faces_out"].as_u64().unwrap() <= 28, "{j}");
        j["visible_backface_share"].as_f64().unwrap()
    };
    assert!(run(&[]) > 0.01);
    assert!(run(&["--guard-folds"]) < 0.01);
    let weights = dir.join("weights.json");
    let controls = dir.join("controls.json");
    std::fs::write(
        &weights,
        serde_json::json!({"face_weights": vec![1.; 140]}).to_string(),
    )
    .unwrap();
    std::fs::write(&controls, r#"{"version":1}"#).unwrap();
    for (flag, path) in [("--weights", weights), ("--controls", controls)] {
        assert!(run(&["--guard-folds", flag, path.to_str().unwrap()]) < 0.01);
    }
}

#[test]
fn decimate_fold_stall_window() {
    use fymesher_core::decimate::{try_decimate_detailed, DecimateParams, StallGuard};
    let src = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("stall_plate.obj");
    std::fs::write(&src, plate()).unwrap();
    let mesh = fymesher_core::io::load(&src).unwrap();
    // Counting fold vetoes as legal placements tripped the bound at 98.
    let p = DecimateParams {
        target_faces: 96,
        guard_folds: true,
        crease_deg: 60.,
        crease_weight: 0.5,
        max_normal_turn_deg: 90.,
        zero_ties_by_length: true,
        stall_guard: Some(StallGuard {
            k: 1.01,
            window: 4,
            consecutive: 1,
            refused_share: 0.5,
            min_error: 0.,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (_, stats, detail) = try_decimate_detailed(&mesh, &p).unwrap();
    assert!(detail.refusals.visible_fold > 0);
    assert_eq!(stats.faces_out, 96);
    assert_eq!(stats.stopped.as_deref(), Some("target"));
}

#[test]
fn decimate_fold_conflicts_and_sparse_reports() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("fold_reports");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("mesh.obj");
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .arg("decimate")
            .arg(&src)
            .arg("-o")
            .arg(dir.join("low.obj"))
            .args(["--target-faces", "4"])
            .args(extra)
            .output()
            .unwrap()
    };
    std::fs::write(
        &src,
        "v 0 0 0\nv 1 0 0\nv 0 1.2 0\nv 0 0 1.37\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n",
    )
    .unwrap();
    for flags in [
        &["--guard-folds", "--work", "{}"][..],
        &["--guard-folds", "--keep-components"],
    ] {
        let out = run(flags);
        assert_eq!(out.status.code(), Some(2));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(flags[0]) && err.contains(flags[1]), "{err}");
    }
    let report = |extra: &[&str]| {
        let out = run(extra);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!String::from_utf8_lossy(&out.stderr).contains("face backwards"));
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()
    };
    assert!(report(&[]).get("visible_backface_share").is_none());
    assert_eq!(report(&["--guard-folds"])["visible_backface_share"], 0.0);
    std::fs::write(&src, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    assert!(report(&[]).get("visible_backface_share").is_none());
    assert_eq!(report(&["--guard-folds"])["visible_backface_share"], 0.5);
}
