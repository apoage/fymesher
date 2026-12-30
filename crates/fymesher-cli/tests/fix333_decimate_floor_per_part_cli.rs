//! FYM-FIX333: the decimation volume stop protects EVERY closed part of a model, also when another part is open (before:
//! one open edge anywhere unbound the whole run), each against its own input volume. Open parts are not bound and are
//! counted in the report.

use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fix333").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// exit code, stdout JSON, stderr
fn fym(args: &[&str]) -> (i32, Value, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    let j = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {err}"));
    (o.status.code().unwrap(), j, err)
}

fn decimate(input: &Path, out: &Path, target: usize, extra: &[&str]) -> (i32, Value, String) {
    let t = target.to_string();
    let mut a = vec!["decimate", input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--target-faces", &t];
    a.extend_from_slice(extra);
    fym(&a)
}

/// `m` scaled by `s` and moved to `x` (inward = every face turned)
fn placed(mut m: TriMesh, s: f64, x: f64, inward: bool) -> TriMesh {
    for p in &mut m.positions {
        *p = [p[0] * s + x, p[1] * s, p[2] * s];
    }
    if inward {
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
    }
    m
}

fn joined(parts: &[TriMesh]) -> TriMesh {
    let mut out = parts[0].clone();
    for p in &parts[1..] {
        let off = out.positions.len() as u32;
        out.positions.extend_from_slice(&p.positions);
        out.triangles.extend(p.triangles.iter().map(|t| t.map(|v| v + off)));
    }
    out
}

fn holed(mut m: TriMesh) -> TriMesh {
    m.triangles.pop();
    m
}

fn save(d: &Path, m: &TriMesh) -> PathBuf {
    let p = d.join("in.obj");
    fymesher_core::io::save(&p, m).unwrap();
    p
}

/// signed volume of the faces of `path` whose corners all have `lo < x < hi`
fn volume_in(path: &Path, lo: f64, hi: f64) -> f64 {
    let m = fymesher_core::io::load(path).unwrap();
    m.triangles
        .iter()
        .map(|t| t.map(|v| m.positions[v as usize]))
        .filter(|t| t.iter().all(|p| p[0] > lo && p[0] < hi))
        .map(|[a, b, c]| (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0)
        .sum()
}

/// ratio of the part around `x` (radius `r`) in the output to the input
fn kept(input: &Path, out: &Path, x: f64, r: f64) -> f64 {
    volume_in(out, x - r, x + r) / volume_in(input, x - r, x + r)
}

fn stop_lines(err: &str) -> usize {
    err.lines().filter(|l| l.contains("of its volume") && l.contains("volume ratio")).count()
}

fn assert_counts_line(name: &str, err: &str, bound: usize, open: usize) {
    let want = format!("volume stop: {bound} closed part(s) bound, {open} open part(s) not protected");
    assert_eq!(err.matches(&want).count(), 1, "{name}: want '{want}' once: {err}");
}

/// A closed sphere beside a sphere with one missing face, on all five CLI paths.
#[test]
fn fix333_a_closed_part_beside_a_holed_part_is_bound_on_every_path() {
    for inward in [false, true] {
        let d = dir(if inward { "holed_in" } else { "holed" });
        let m = joined(&[placed(icosphere(1.0, 3), 1.0, 0.0, inward), holed(placed(icosphere(1.0, 2), 1.0, 10.0, false))]);
        let input = save(&d, &m);
        let weights = d.join("weights.json");
        std::fs::write(&weights, serde_json::json!({"face_weights": vec![1.0; m.triangles.len()]}).to_string()).unwrap();
        let controls = d.join("controls.json");
        std::fs::write(&controls, r#"{"version":1}"#).unwrap();
        let paths: [(&str, Vec<&str>); 5] = [
            ("plain", vec![]),
            ("weights", vec!["--weights", weights.to_str().unwrap()]),
            ("controls", vec!["--controls", controls.to_str().unwrap()]),
            ("keep", vec!["--keep-components"]),
            ("prepass", vec!["--prepass", "on", "--prepass-faces", "900"]),
        ];
        for (name, mut extra) in paths {
            let out = d.join(format!("{name}.obj"));
            let (code, j, err) = decimate(&input, &out, 8, &extra);
            let ratio = kept(&input, &out, 0.0, 3.0);
            assert!(ratio >= 0.8 - 1e-9, "{name}: the closed part keeps {ratio} of its volume (exit {code}): {err}");
            assert_eq!(code, 4, "{name}: {err}");
            assert_eq!(stop_lines(&err), 1, "{name}: {err}");
            assert_counts_line(name, &err, 1, 1);
            assert_eq!(j["stats"]["volume_parts"]["bound"], 1, "{name}: {j}");
            assert_eq!(j["stats"]["volume_parts"]["open"], 1, "{name}: {j}");
            let reported = j["stats"]["volume_floor"]["part_ratio"].as_f64().unwrap_or_else(|| panic!("{name}: {j}"));
            assert!((reported - ratio).abs() < 1e-3, "{name}: reported {reported}, file {ratio}");
            extra.push("--allow-volume-loss");
            let out = d.join(format!("{name}_loss.obj"));
            let (_, j, err) = decimate(&input, &out, 8, &extra);
            assert!(j["stats"].get("volume_floor").is_none(), "{name}: {j}");
            assert_eq!(stop_lines(&err), 0, "{name}: {err}");
            assert!(kept(&input, &out, 0.0, 3.0) < 0.8, "{name}");
        }
    }
}

/// Two closed parts: the small one is bound against its own volume, not against the total.
#[test]
fn fix333_a_small_closed_part_is_bound_on_its_own() {
    let d = dir("small");
    let input = save(&d, &joined(&[icosphere(1.0, 3), placed(icosphere(1.0, 2), 0.1, 10.0, false)]));
    let out = d.join("out.obj");
    // FYM-FIX345: 200 is now reached (the small part is frozen, the big one goes on); 8 is below both bounds
    let (code, j, err) = decimate(&input, &out, 8, &[]);
    let (big, small) = (kept(&input, &out, 0.0, 3.0), kept(&input, &out, 10.0, 3.0));
    assert!(big >= 0.8 - 1e-9 && small >= 0.8 - 1e-9, "big {big}, small {small} (exit {code}): {err}");
    assert_eq!(code, 4, "{err}");
    // wholly closed: no counts, as before
    assert!(j["stats"].get("volume_parts").is_none(), "{j}");
    assert!(!err.contains("not protected"), "{err}");
}

/// The recipe module follows the same rule; its step report carries the counts.
#[test]
fn fix333_the_decimate_recipe_binds_each_closed_part() {
    let d = dir("recipe");
    let input = save(&d, &joined(&[icosphere(1.0, 3), holed(placed(icosphere(1.0, 2), 1.0, 10.0, false))]));
    let out = d.join("run");
    let (code, j, err) =
        fym(&["run", "builtin:decimate", input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--set", "decimate.target_faces=8"]);
    let ratio = kept(&input, &out.join("out.glb"), 0.0, 3.0);
    assert!(ratio >= 0.8 - 1e-6, "the closed part keeps {ratio} of its volume (exit {code}): {err}");
    assert_eq!(code, 4, "{err}");
    assert_eq!(stop_lines(&err), 1, "{err}");
    let step = j["steps"].as_array().unwrap().iter().find(|s| s["step"] == "decimate").unwrap_or_else(|| panic!("{j}"));
    let parts = &step["report"]["detail"]["stats"]["volume_parts"];
    assert_eq!((parts["bound"].as_u64(), parts["open"].as_u64()), (Some(1), Some(1)), "{j}");
}
