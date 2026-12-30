//! FYM-BK6: `fymesher bake --high X --low X` bakes a mesh onto itself; bake.py refuses it, so does the CLI now
//! (exit 2, one stderr line, nothing written). `-o <input dir>` stays allowed (like decimate / uv / clean, which write
//! beside their input) while an output file that is an input is still refused.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;

fn cli_exe() -> &'static str {
    env!("CARGO_BIN_EXE_fymesher")
}

fn temp_dir(tag: &str) -> PathBuf {
    let base = std::env::var_os("TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("bk6_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn bake(high: &Path, low: &Path, out: &Path, extra: &[&str]) -> Output {
    Command::new(cli_exe())
        .args(["bake", "--high"])
        .arg(high)
        .arg("--low")
        .arg(low)
        .arg("-o")
        .arg(out)
        .args(["--auto-unwrap", "--size", "32", "--tile-size", "32", "--maps", "normal", "--no-glb", "--backend", "cpu"])
        .args(extra)
        .output()
        .unwrap()
}

fn assert_refused(o: &Output, out: &Path) {
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "stderr: {err}");
    assert!(err.contains("same file"), "stderr: {err}");
    assert_eq!(err.trim().lines().count(), 1, "one-line message expected: {err}");
    assert!(!out.exists(), "nothing may be written, found {}", out.display());
}

#[test]
fn bake_refuses_high_and_low_naming_one_file() {
    let d = temp_dir("same");
    let m = d.join("m.glb");
    fymesher_core::io::save_glb(&m, &icosphere(1.0, 2)).unwrap();
    let out = d.join("out");

    // plain
    assert_refused(&bake(&m, &m, &out, &[]), &out);
    // `./` path
    let dotted = d.join(".").join("m.glb");
    assert_refused(&bake(&m, &dotted, &out, &[]), &out);
    // via a symlink
    #[cfg(unix)]
    {
        let link = d.join("link.glb");
        std::os::unix::fs::symlink(&m, &link).unwrap();
        assert_refused(&bake(&m, &link, &out, &[]), &out);
        assert_refused(&bake(&link, &m, &out, &[]), &out);
    }
    // --probe-only has no output but is the same nonsense
    let probe = bake(&m, &m, &out, &["--probe-only"]);
    assert_eq!(probe.status.code(), Some(2), "{}", String::from_utf8_lossy(&probe.stderr));
}

#[test]
fn bake_into_the_input_dir_is_allowed_but_never_overwrites_an_input() {
    let d = temp_dir("dir");
    let hi = d.join("hi.glb");
    let lo = d.join("lo.glb");
    fymesher_core::io::save_glb(&hi, &icosphere(1.0, 3)).unwrap();
    fymesher_core::io::save_glb(&lo, &icosphere(1.0, 1)).unwrap();
    let before = std::fs::read(&hi).unwrap();
    let o = bake(&hi, &lo, &d, &[]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(d.join("bake_report.json").is_file());
    assert_eq!(std::fs::read(&hi).unwrap(), before, "input untouched");
}
