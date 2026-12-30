//! FYM-D4v CLI regression tests for degenerate inputs & guides uncovered during the 12-input x 7-command fuzz matrix
//! and `Bvh::closest` caller audit: every invalid input must exit 2 with an error message on stderr, never 101 (panic)
//! and never hang / explode memory.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn cli_exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fymesher"))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_d4v_cli_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn d4v_cli_guide_check_huge_symmetry_offset_exits_2_not_101() {
    let d = test_dir("guide_sym");
    let cube_path = d.join("cube.obj");
    let guides_path = d.join("guides.json");
    fymesher_core::io::save_obj(&cube_path, &fymesher_core::primitives::cube()).unwrap();
    std::fs::write(&guides_path, r#"{"version":1,"symmetry":{"axis":"x","offset":1e200}}"#).unwrap();

    let out = Command::new(cli_exe())
        .args([
            "guide-check",
            cube_path.to_str().unwrap(),
            "--guides",
            guides_path.to_str().unwrap(),
            "--surface",
            cube_path.to_str().unwrap(),
            "--s0",
            "0.1",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&d);
    assert_eq!(out.status.code(), Some(2), "expected exit 2 (not panic 101), stderr: {stderr}");
    assert!(!stderr.trim().is_empty(), "stderr must explain the error");
}

#[test]
fn d4v_cli_remesh_huge_feature_stroke_exits_2_not_101() {
    let d = test_dir("guide_stroke");
    let cube_path = d.join("cube.obj");
    let guides_path = d.join("guides.json");
    let out_path = d.join("out.obj");
    fymesher_core::io::save_obj(&cube_path, &fymesher_core::primitives::cube()).unwrap();
    std::fs::write(
        &guides_path,
        r#"{"version":1,"strokes":[{"id":"s1","kind":"feature","points":[[1e200,0,0],[0.5,0.5,0.5]]}]}"#,
    )
    .unwrap();

    let out = Command::new(cli_exe())
        .args([
            "remesh",
            cube_path.to_str().unwrap(),
            "-o",
            out_path.to_str().unwrap(),
            "--target-faces",
            "100",
            "--guides",
            guides_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&d);
    assert_eq!(out.status.code(), Some(2), "expected exit 2 (not panic 101), stderr: {stderr}");
    assert!(!stderr.trim().is_empty(), "stderr must explain the error");
}

#[test]
fn d4v_cli_remesh_extreme_sliver_exits_2_fast() {
    let d = test_dir("sliver");
    let sliver_path = d.join("sliver.obj");
    let out_path = d.join("out.obj");
    std::fs::write(&sliver_path, "v 0 0 0\nv 1 0 0\nv 0.5 1e-15 0\nf 1 2 3\n").unwrap();

    let mut child = Command::new(cli_exe())
        .args(["remesh", sliver_path.to_str().unwrap(), "-o", out_path.to_str().unwrap(), "--target-faces", "8"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    let Some(st) = status else {
        let _ = std::fs::remove_dir_all(&d);
        panic!("fymesher remesh hung > 3s on extreme sliver instead of rejecting 1D split explosion");
    };
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&d);
    assert_eq!(st.code(), Some(2), "expected exit 2 on sliver split explosion, stderr: {stderr}");
    assert!(!stderr.trim().is_empty(), "stderr must explain the error");
}
