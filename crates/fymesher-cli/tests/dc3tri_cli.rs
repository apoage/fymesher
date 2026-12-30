//! Distinguish the written-volume and pre-decimation membership vetoes from other refusals.
use std::path::Path;
use std::process::{Command, Output};

fn test_dir(tag: &str) -> std::path::PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("dc3tri_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    dir
}

fn run(input: &Path, output: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .arg("decimate")
        .arg(input)
        .arg("-o")
        .arg(output)
        .args(["--target-faces", "4", "--keep-components"])
        .env_remove("FYMESHER_DECIMATE_TRACE")
        .output()
        .unwrap()
}

fn refused(input: &Path, output: &Path, reasons: &[&str]) {
    for existing in [false, true] {
        if existing {
            std::fs::write(output, b"untouched").unwrap();
        }
        let result = run(input, output);
        let err = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{result:?}");
        for &reason in reasons {
            assert!(err.contains(reason), "missing {reason:?}: {err}");
        }
        if existing {
            assert_eq!(std::fs::read(output).unwrap(), b"untouched");
        } else {
            assert!(!output.try_exists().unwrap());
        }
    }
}

#[test]
fn dc3tri_m2_glb_rounding_reverses_volume_without_flattening_faces() {
    let dir = test_dir("m2");
    let input = dir.join("input.obj");
    // Unit square in XY: 6V = Az + Dz - Bz - Cz. Offsets from 1e8 are
    // (3,5,0,3) -> (0,8,0,0) in f32: +1 -> -8. Every projected face has area 1/2.
    std::fs::write(&input, "v 1 1 100000003\nv 2 1 100000005\nv 1 2 100000000\nv 2 2 100000003\n\
        f 2 3 4\nf 1 4 3\nf 1 2 4\nf 1 3 2\n").unwrap();
    let obj = dir.join("control.obj");
    let result = run(&input, &obj);
    assert_eq!(result.status.code(), Some(0), "{result:?}");
    assert!(obj.is_file());
    let m = fymesher_core::io::load(&obj).unwrap();
    assert_eq!(m.n_faces(), 4, "expected 4-face control.obj");
    let w = fymesher_core::watertight::topo_summary(&m);
    assert!(w.watertight, "control.obj not watertight: {w:?}");
    let p0 = m.positions[0];
    let vol: f64 = m
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| {
                let p = m.positions[v as usize];
                [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]]
            });
            (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum();
    assert!(vol.is_finite() && vol > 0.0, "expected positive centered signed volume, got {vol}");
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let check = &report["keep_components"]["output_check"];
    assert_eq!(check["parts_checked"], 1);
    assert_eq!(check["precision"], "f64");
    assert!(check.get("seam_weld").is_none());
    refused(&input, &dir.join("out.glb"), &["--keep-components", "flat or inside out", "f32", "nothing written"]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dc3tri_m3a_lost_closed_part_is_refused_at_weld_not_after_qem() {
    let dir = test_dir("m3a");
    let input = dir.join("input.obj");
    // A one-ULP seam on vertex 4 triggers the weld. The separate closed
    // tetrahedron (6..9) loses all its faces in a single f32 cell.
    std::fs::write(&input, "v 1 1 0\nv 2 1 0\nv 1 2 0\nv 2 2 1\nv 2.0000000000000004 2 1\n\
        v 5 5 5\nv 5.000000001 5 5\nv 5 5.000000001 5\nv 5 5 5.000000001\n\
        f 2 3 5\nf 1 4 3\nf 1 2 4\nf 1 3 2\nf 7 8 9\nf 6 9 8\nf 6 7 9\nf 6 8 7\n").unwrap();
    refused(&input, &dir.join("out.obj"), &["--keep-components", "seam weld", "ambiguous", "before decimating", "nothing written"]);
    std::fs::remove_dir_all(dir).unwrap();
}
