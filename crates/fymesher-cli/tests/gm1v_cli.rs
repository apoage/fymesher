//! FYM-GM1v CLI end-to-end validation tests for `generated_consolidate.json` and `generated_consolidate_quad.json`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::{io, TriMesh};
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("gm1v_cli_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    Command::new("timeout").arg("300").arg(bin()).args(args).output().unwrap()
}

fn recipe(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/gallery").join(name)
}

#[test]
fn gm1v_cli_d1_consolidate_quad_checks_both_saved_meshes() {
    let d = test_dir("d1_cquad");
    let inp = d.join("ico.obj");
    io::save(&inp, &icosphere(1.0, 2)).unwrap();
    let out = d.join("out");
    let rec = recipe("generated_consolidate_quad.json");
    let o = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        inp.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--set",
        "budget.tris=120",
    ]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    let wt = &j["watertight_check"];
    assert_eq!(
        wt["meshes_checked"], 2,
        "generated_consolidate_quad saves consolidated.glb and quad/lod0_v01.glb: both must be watertight-checked: {wt}"
    );
    assert_eq!(wt["watertight"], true, "{wt}");
}

#[test]
fn gm1v_cli_d2a_consolidate_sub_weld_closed_thin_plate_exits_0_watertight() {
    let d = test_dir("d2a_plate");
    let pos = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 4e-7],
        [1.0, 0.0, 4e-7],
        [0.0, 1.0, 4e-7],
        [1.0, 1.0, 4e-7],
    ];
    let tris = vec![
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    let plate = TriMesh::new(pos, tris);
    assert!(topo_summary(&plate).watertight);
    let inp = d.join("plate.obj");
    io::save(&inp, &plate).unwrap();

    let out = d.join("out");
    let rec = recipe("generated_consolidate.json");
    let o = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "sub-weld closed thin plate must not collapse: {}", String::from_utf8_lossy(&o.stderr));
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(j["watertight_check"]["watertight"], true, "{j}");
    let saved = io::load(&out.join("consolidated.glb")).unwrap();
    assert!(topo_summary(&saved).watertight);
    assert_eq!(saved.n_faces(), 12);
}
