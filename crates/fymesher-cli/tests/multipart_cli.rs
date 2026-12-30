//! FYM-D1 CLI integration tests for `builtin:game-multipart` (`cull.hidden_components`, `cull.crumbs`,
//! `decimate.qem_multipart`):
//! - 1 vs 16 threads CLI byte-identity on a multi-part mesh with hidden shells and tiny crumbs;
//! - single-part closed shell byte-identity against `builtin:decimate-vis`;
//! - perforated open sheet stalls plain `decimate` and reaches budget within 5 % via `builtin:game-multipart`,
//!   emitting per-reason refusal counts and stall-recovery stage counts;
//! - hostile `--set` bounds fail pre-load with exit 2 and single-line `fymesher: ...` stderr.

use std::path::PathBuf;
use std::process::{Command, Output};

use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::{io, TriMesh};
use serde_json::Value;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fymesher"))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_d1_cli_{tag}_{}_{t}", std::process::id()));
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

fn translate(m: &TriMesh, dx: f64, dy: f64, dz: f64) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] + dx, p[1] + dy, p[2] + dz]).collect(), m.triangles.clone())
}

fn concat(parts: &[TriMesh]) -> TriMesh {
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for m in parts {
        let off = pos.len() as u32;
        pos.extend_from_slice(&m.positions);
        tri.extend(m.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    TriMesh::new(pos, tri)
}

fn perforated_sheet(n: u32) -> TriMesh {
    let g = grid(n);
    let nu = n as usize;
    let mut keep = Vec::new();
    for j in 0..nu {
        for i in 0..nu {
            if !(i % 3 == 1 && j % 3 == 1) {
                let idx = 2 * (j * nu + i);
                keep.push(g.triangles[idx]);
                keep.push(g.triangles[idx + 1]);
            }
        }
    }
    let mut m = TriMesh::new(g.positions, keep);
    m.remove_unreferenced();
    m
}

#[test]
fn cli_game_multipart_1_vs_16_threads_and_single_part_byte_identical() {
    let d = test_dir("det_single");
    let mut parts = vec![
        icosphere(1.0, 3),
        icosphere(0.5, 2),
        translate(&icosphere(0.35, 2), 1.8, 0.0, 0.0),
    ];
    for i in 0..6 {
        parts.push(translate(&icosphere(0.015, 1), -1.8, (i as f64) * 0.2, 0.0));
    }
    let mp_path = d.join("multipart.glb");
    io::save_glb(&mp_path, &concat(&parts)).unwrap();
    let mp_s = mp_path.to_str().unwrap();

    let out1 = d.join("t1");
    let out16 = d.join("t16");
    let o1 = run_cli_threads(&["run", "builtin:game-multipart", mp_s, "-o", out1.to_str().unwrap(), "--set", "budget.tris=300"], 1);
    let o16 = run_cli_threads(&["run", "builtin:game_multipart", mp_s, "-o", out16.to_str().unwrap(), "--set", "budget.tris=300"], 16);
    // FYM-BH1: written; exit 4 exactly when the run reports a missed budget
    let written = |o: &std::process::Output| {
        let over = serde_json::from_slice::<Value>(&o.stdout).map(|j| j["budget_missed"] == true).unwrap_or(false);
        o.status.code() == Some(if over { 4 } else { 0 })
    };
    assert!(written(&o1), "{}", String::from_utf8_lossy(&o1.stderr));
    assert!(written(&o16), "{}", String::from_utf8_lossy(&o16.stderr));
    assert_eq!(std::fs::read(out1.join("out.glb")).unwrap(), std::fs::read(out16.join("out.glb")).unwrap());

    let sum: Value = serde_json::from_slice(&o1.stdout).unwrap();
    let steps = sum["steps"].as_array().unwrap();
    let cull_h = steps.iter().find(|s| s["step"] == "cull_hidden").unwrap();
    let cull_c = steps.iter().find(|s| s["step"] == "cull_crumbs").unwrap();
    assert_eq!(cull_h["report"]["counts"]["dropped_components"], 1);
    assert_eq!(cull_c["report"]["counts"]["dropped_components"], 6);
    assert!(sum["faces_out"].as_u64().unwrap() <= 300);

    // Single closed shell: byte-identical to builtin:decimate-vis.
    let single_path = d.join("single.glb");
    io::save_glb(&single_path, &icosphere(1.0, 3)).unwrap();
    let single_s = single_path.to_str().unwrap();
    let d_vis = d.join("vis");
    let d_mp = d.join("mp");
    let ov = run_cli(&["run", "builtin:decimate-vis", single_s, "-o", d_vis.to_str().unwrap(), "--set", "budget.tris=300"]);
    let om = run_cli(&["run", "builtin:game-multipart", single_s, "-o", d_mp.to_str().unwrap(), "--set", "budget.tris=300"]);
    assert!(ov.status.success() && om.status.success());
    assert_eq!(std::fs::read(d_vis.join("out.glb")).unwrap(), std::fs::read(d_mp.join("out.glb")).unwrap());

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn cli_game_multipart_breaks_stall_and_reports_refusals() {
    let d = test_dir("stall");
    let p = d.join("perf.glb");
    io::save_glb(&p, &perforated_sheet(21)).unwrap();
    let ps = p.to_str().unwrap();

    // Plain strict QEM stalls far above 120 tris (FYM-DC1: the CLI default now runs stall recovery; this compares with
    // the strict pass, as builtin:decimate still does).
    let plain_out = d.join("plain.glb");
    let op = run_cli(&["decimate", ps, "-o", plain_out.to_str().unwrap(), "--target-faces", "120", "--stall-recovery", "off"]);
    assert_eq!(op.status.code(), Some(4), "FYM-BH1: the stall exits 4: {}", String::from_utf8_lossy(&op.stderr));
    let plain_m = io::load(&plain_out).unwrap();
    assert!(plain_m.n_faces() > 240, "expected plain decimate stall, got {}", plain_m.n_faces());

    // builtin:game-multipart reaches within 5 % of 120 tris and reports refusal/stage counts.
    let mp_dir = d.join("mp");
    let om = run_cli(&["run", "builtin:game-multipart", ps, "-o", mp_dir.to_str().unwrap(), "--set", "budget.tris=120"]);
    assert!(om.status.success(), "{}", String::from_utf8_lossy(&om.stderr));
    let sum: Value = serde_json::from_slice(&om.stdout).unwrap();
    let faces_out = sum["faces_out"].as_u64().unwrap();
    assert!((110..=126).contains(&faces_out), "expected faces_out near 120, got {faces_out}");
    let dec = sum["steps"].as_array().unwrap().iter().find(|s| s["step"] == "decimate").unwrap();
    let cnt = &dec["report"]["counts"];
    assert!(
        cnt["refused_link_condition"].as_i64().unwrap()
            + cnt["refused_boundary_pinch"].as_i64().unwrap()
            + cnt["refused_normal_flip"].as_i64().unwrap()
            > 0
    );
    assert!(
        cnt["stage2_collapses"].as_i64().unwrap()
            + cnt["stage3_collapses"].as_i64().unwrap()
            + cnt["stage4_collapses"].as_i64().unwrap()
            > 0
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn cli_game_multipart_hostile_params_exit_2_one_line() {
    let d = test_dir("hostile");
    let missing = d.join("never_loaded.glb");
    let missing_s = missing.to_str().unwrap();
    let out_dir = d.join("never_created");
    let out_s = out_dir.to_str().unwrap();

    let cases: &[(&str, &str, &str)] = &[
        ("hidden_keep0", "cull_hidden.keep_largest=0", "keep_largest"),
        ("hidden_keep_hi", "cull_hidden.keep_largest=1025", "keep_largest"),
        ("hidden_share", "cull_hidden.min_vis_area_share=1.5", "min_vis_area_share"),
        ("crumbs_floor0", "cull_crumbs.min_component_tris=0", "min_component_tris"),
        ("crumbs_floor_hi", "cull_crumbs.min_component_tris=10001", "min_component_tris"),
        ("crumbs_diag_neg", "cull_crumbs.min_diag_edges=-1.0", "min_diag_edges"),
        ("dec_turn_hi", "decimate.stall_max_normal_turn_deg=200.0", "stall_max_normal_turn_deg"),
        ("dec_unknown", "decimate.bogus=1", "bogus"),
    ];
    for &(name, set_expr, needle) in cases {
        let o = run_cli(&["run", "builtin:game-multipart", missing_s, "-o", out_s, "--set", set_expr]);
        assert_eq!(o.status.code(), Some(2), "[{name}] stderr: {}", String::from_utf8_lossy(&o.stderr));
        let stderr = String::from_utf8_lossy(&o.stderr);
        let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 1, "[{name}] {stderr:?}");
        assert!(lines[0].starts_with("fymesher: ") && lines[0].contains(needle), "[{name}] {stderr:?}");
        assert!(!out_dir.exists(), "[{name}] out_dir created on pre-load failure");
    }
    let _ = std::fs::remove_dir_all(&d);
}
