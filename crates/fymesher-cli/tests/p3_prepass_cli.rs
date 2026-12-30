//! FYM-P3: `decimate --prepass off|on|auto` (grid vertex clustering, Lindstrom 2000, before the QEM) on small
//! synthetic stand-ins; one ignored big test (20 M faces) documented with its command.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_p3_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().unwrap()
}

fn json_of(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("stdout is not JSON ({e}): {}\nstderr: {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    })
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// icosphere(1, 6) = 81 920 faces, closed
fn sphere_input(d: &Path) -> PathBuf {
    let p = d.join("sphere.glb");
    fymesher_core::io::save_glb(&p, &icosphere(1.0, 6)).unwrap();
    p
}

#[test]
fn p3_prepass_on_reduces_first_and_stays_closed() {
    let d = test_dir("on");
    let inp = sphere_input(&d);
    let out = d.join("out.glb");
    let o = run(&["decimate", s(&inp), "-o", s(&out), "--target-faces", "2000", "--prepass", "on", "--prepass-faces", "10000"]);
    assert_eq!(o.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    let pre = &j["prepass"];
    assert_eq!(pre["ran"], Value::Bool(true), "{pre}");
    let r = &pre["report"];
    let fo = r["faces_out"].as_u64().unwrap();
    assert!((7000..=13000).contains(&fo), "prepass faces_out {fo}");
    let bound = r["error_bound"].as_f64().unwrap();
    let shift = r["max_vertex_shift"].as_f64().unwrap();
    assert!(bound > 0.0 && shift <= bound, "shift {shift} bound {bound}");
    // the cluster representatives of a sphere stay near the sphere (quadric optimum, not the cell centre)
    let m = fymesher_core::io::load(&out).unwrap();
    let worst = m.positions.iter().map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0).abs()).fold(0.0, f64::max);
    assert!(worst < 0.25 * bound, "radius error {worst} vs bound {bound}");
    assert_eq!(j["stats"]["faces_out"].as_u64(), Some(2000));
    assert_eq!(j["watertight_check"]["watertight"], Value::Bool(true), "{}", j["watertight_check"]);
}

#[test]
fn p3_prepass_off_and_auto_below_threshold_are_byte_identical_to_default() {
    let d = test_dir("ident");
    let inp = sphere_input(&d);
    let (a, b, c) = (d.join("a.glb"), d.join("b.glb"), d.join("c.glb"));
    let base = ["decimate", s(&inp), "--target-faces", "3000"];
    let oa = run(&[&base[..], &["-o", s(&a)]].concat());
    let ob = run(&[&base[..], &["-o", s(&b), "--prepass", "off"]].concat());
    let oc = run(&[&base[..], &["-o", s(&c), "--prepass", "auto"]].concat());
    for o in [&oa, &ob, &oc] {
        assert_eq!(o.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    }
    assert!(json_of(&oa).get("prepass").is_none(), "default output gained a prepass key");
    assert_eq!(json_of(&oc)["prepass"]["ran"], Value::Bool(false));
    let ba = std::fs::read(&a).unwrap();
    assert_eq!(ba, std::fs::read(&b).unwrap());
    assert_eq!(ba, std::fs::read(&c).unwrap());
}

#[test]
fn p3_prepass_auto_above_threshold_runs() {
    let d = test_dir("auto");
    let inp = sphere_input(&d);
    let out = d.join("o.glb");
    let o = run(&["decimate", s(&inp), "-o", s(&out), "--target-faces", "1000", "--prepass", "auto", "--prepass-threshold", "50000", "--prepass-faces", "8000"]);
    assert_eq!(o.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(json_of(&o)["prepass"]["ran"], Value::Bool(true));
}

#[test]
fn p3_prepass_refused_with_vertex_id_inputs() {
    let d = test_dir("refuse");
    let inp = sphere_input(&d);
    let w = d.join("w.json");
    std::fs::write(&w, "{}").unwrap();
    let o = run(&["decimate", s(&inp), "-o", s(&d.join("o.glb")), "--target-faces", "1000", "--prepass", "on", "--weights", s(&w)]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--prepass"), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!d.join("o.glb").exists());
}

/// Big case (ignored by default; needs a 20 M face input, ~6 GB peak RSS):
/// `cargo run --release -p fymesher-core --example bigmesh_gen -- <crane-spot obj> 20000000 0.003 1 $TMPDIR/organic_20m`
/// then `FYM_P3_BIG=$TMPDIR/organic_20m.glb FYMESHER_BIN=<release cli> cargo test --release -p fymesher-cli --test
/// p3_prepass_cli -- --ignored`. Asserts exit 0, closed output, under 5 minutes and under 18 GB peak RSS.
#[test]
#[ignore]
fn p3_big_twenty_million_prepass_decimate() {
    let inp = PathBuf::from(std::env::var("FYM_P3_BIG").expect("set FYM_P3_BIG to a ~20 M face .glb"));
    let d = test_dir("big");
    let out = d.join("big.glb");
    let t0 = std::time::Instant::now();
    let o = run(&["decimate", s(&inp), "-o", s(&out), "--target-faces", "100000", "--prepass", "on"]);
    let secs = t0.elapsed().as_secs_f64();
    assert_eq!(o.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    assert!(secs < 300.0, "took {secs} s");
    assert!(j["peak_rss_mb"].as_f64().unwrap() < 18_000.0, "{}", j["peak_rss_mb"]);
    assert_eq!(j["watertight_check"]["watertight"], Value::Bool(true));
}
