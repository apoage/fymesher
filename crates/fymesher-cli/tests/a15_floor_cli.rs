//! FYM-A15: `run --attributes` names the keep-UV floor on stderr when a decimation stops above its budget (exit code
//! unchanged), and says nothing new when the budget is reached. Synthetic input only.

use std::path::{Path, PathBuf};
use std::process::Command;

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::TriMesh;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_a15_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// 4 x 4 UV charts of 4 x 4 cells on the unit square (512 faces); UV layout floor 28 faces (see the core test).
fn chart_grid() -> (TriMesh, WedgeAttrs) {
    let (n, k) = (4usize, 4usize);
    let g = n * k;
    let mut pos = Vec::new();
    for j in 0..=g {
        for i in 0..=g {
            pos.push([i as f64 / g as f64, j as f64 / g as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (g + 1) + i) as u32;
    let (mut tris, mut uv0) = (Vec::new(), Vec::new());
    for j in 0..g {
        for i in 0..g {
            for t in [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]] {
                for &v in &t {
                    let p: [f64; 3] = pos[v as usize];
                    uv0.push([((p[0] + 0.1 * (i / k) as f64) / 1.5) as f32, ((p[1] + 0.1 * (j / k) as f64) / 1.5) as f32]);
                }
                tris.push(t);
            }
        }
    }
    (TriMesh::new(pos, tris), WedgeAttrs { uv0, ..Default::default() })
}

fn run(inp: &Path, d: &Path, target: usize) -> (i32, String, Value) {
    let rec = d.join(format!("r{target}.json"));
    std::fs::write(
        &rec,
        format!(
            r#"{{"recipe":1,"id":"a15","load":{{"weld":{{"mode":"raw"}}}},"steps":[
 {{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":{target}}}}},
 {{"do":"save","id":"o","path":"out.glb"}}]}}"#
        ),
    )
    .unwrap();
    let o = Command::new(bin()).args(["run", s(&rec), s(inp), "-o", s(&d.join(format!("o{target}"))), "--attributes"]).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    let j: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout not JSON ({e}); stderr: {err}"));
    (o.status.code().unwrap_or(-1), err, j)
}

#[test]
fn a15_cli_names_the_keep_uv_floor_on_stderr() {
    let d = test_dir("floor");
    let (m, w) = chart_grid();
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let (rc, err, j) = run(&inp, &d, 4);
    // FYM-BH1: was "exit code stays 0"; a floor above the budget x 1.1 exits 4 (output written, one budget line)
    assert_eq!(rc, 4, "exit 4 above the budget: {err}");
    assert_eq!(j["budget_missed"], true, "{j}");
    assert_eq!(err.lines().filter(|l| l.contains("budget missed: 28 faces for a budget of 4")).count(), 1, "{err}");
    // the A15 line itself (the FYM-BH1 budget line names the same cause as its stop reason)
    let lines: Vec<&str> = err.lines().filter(|l| l.starts_with("decimate: keep-UV floor")).collect();
    assert_eq!(lines.len(), 1, "one floor line: {err}");
    assert!(lines[0].contains("UV layout floor 28 faces (16 charts"), "{}", lines[0]);
    assert!(lines[0].contains("re-bake"), "{}", lines[0]);
    let k = &j["decimate"][0]["attributes"]["keep_uv_floor"];
    assert_eq!(k["layout_floor_faces"].as_u64(), Some(28), "{j}");
    assert_eq!(k["charts"].as_u64(), Some(16), "{j}");
    assert!(j["decimate"][0]["faces_out"].as_u64().unwrap() >= 28);
    // a reachable budget: no floor line, no floor report
    let (rc2, err2, j2) = run(&inp, &d, 400);
    assert_eq!(rc2, 0, "{err2}");
    assert!(!err2.contains("keep-UV floor"), "{err2}");
    assert!(j2["decimate"][0]["attributes"].get("keep_uv_floor").is_none(), "{j2}");
    let _ = std::fs::remove_dir_all(&d);
}
