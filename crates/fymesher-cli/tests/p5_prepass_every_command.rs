//! FYM-P5: the shared pre-pass option (`--prepass off|on|auto`, `--prepass-faces`, `--prepass-threshold`,
//! `--prepass-crease-deg`) on every long command: quad, voxel, clean, visibility, run (decimate is FYM-P3's file).
//! Small synthetic stand-in: icosphere(1, 6), 81 920 faces, closed; the pre-pass reduces it to about 20 000.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_p5_{tag}_{}_{t}", std::process::id()));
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

fn sphere_input(d: &Path) -> PathBuf {
    let p = d.join("sphere.glb");
    fymesher_core::io::save_glb(&p, &icosphere(1.0, 6)).unwrap();
    p
}

const PRE: [&str; 4] = ["--prepass", "on", "--prepass-faces", "20000"];

/// The `prepass` object every command reports when the option is not off: it ran, its face count, its error bound.
fn check_prepass(j: &Value, what: &str) {
    let p = &j["prepass"];
    assert_eq!(p["ran"], Value::Bool(true), "{what}: {p}");
    assert_eq!(p["faces_in"].as_u64(), Some(81920), "{what}: {p}");
    let fo = p["faces_out"].as_u64().unwrap();
    assert!((14000..=26000).contains(&fo), "{what}: pre-pass faces {fo}");
    let b = p["error_bound"].as_f64().unwrap();
    assert!(b > 0.0 && b < 0.2, "{what}: error bound {b}");
    assert!(p["meaning"].as_str().is_some_and(|m| !m.is_empty()), "{what}: {p}");
}

fn ok(o: &Output, what: &str) -> Value {
    assert_eq!(o.status.code(), Some(0), "{what}: stderr: {}", String::from_utf8_lossy(&o.stderr));
    json_of(o)
}

#[test]
fn p5_quad_with_prepass() {
    let d = test_dir("quad");
    let inp = sphere_input(&d);
    let out = d.join("q");
    let j = ok(&run(&[&["quad", s(&inp), "--out", s(&out), "--budgets", "2000"][..], &PRE].concat()), "quad");
    check_prepass(&j, "quad");
    assert_eq!(j["watertight_check"]["watertight"], Value::Bool(true), "{}", j["watertight_check"]);
    let o = run(&["quad", s(&inp), "--out", s(&d.join("q2")), "--budgets", "2000", "--prepass", "on", "--work", s(&inp)]);
    assert_eq!(o.status.code(), Some(2), "--prepass with --work must be refused");
    assert!(String::from_utf8_lossy(&o.stderr).contains("--prepass"));
}

#[test]
fn p5_voxel_with_prepass() {
    let d = test_dir("voxel");
    let inp = sphere_input(&d);
    let j = ok(&run(&[&["voxel", s(&inp), "-o", s(&d.join("v.glb")), "--faces", "3000"][..], &PRE].concat()), "voxel");
    check_prepass(&j, "voxel");
    assert_eq!(j["faces_in"].as_u64(), j["prepass"]["faces_out"].as_u64());
    assert_eq!(j["watertight_check"]["watertight"], Value::Bool(true));
}

#[test]
fn p5_clean_with_prepass() {
    let d = test_dir("clean");
    let inp = sphere_input(&d);
    let j = ok(&run(&[&["clean", s(&inp), "-o", s(&d.join("c.glb"))][..], &PRE].concat()), "clean");
    check_prepass(&j, "clean");
    assert_eq!(j["tris_in"].as_u64(), j["prepass"]["faces_out"].as_u64(), "clean's counts refer to the reduced mesh");
    assert_eq!(j["watertight_check"]["watertight"], Value::Bool(true));
}

#[test]
fn p5_visibility_with_prepass_says_scores_are_per_reduced_face() {
    let d = test_dir("vis");
    let inp = sphere_input(&d);
    let sc = d.join("scores.json");
    let j = ok(&run(&[&["visibility", s(&inp), "--dirs", "16", "--scores", s(&sc)][..], &PRE].concat()), "visibility");
    check_prepass(&j, "visibility");
    assert_eq!(j["faces"].as_u64(), j["prepass"]["faces_out"].as_u64());
    let doc: Value = serde_json::from_slice(&std::fs::read(&sc).unwrap()).unwrap();
    assert_eq!(doc["face_order"], Value::String("prepass_output".into()));
    assert_eq!(doc["score"].as_array().unwrap().len() as u64, doc["faces"].as_u64().unwrap());
}

#[test]
fn p5_run_recipe_with_prepass_and_attributes_refused() {
    let d = test_dir("run");
    let inp = sphere_input(&d);
    let out = d.join("r");
    let j = ok(&run(&[&["run", "builtin:decimate", s(&inp), "-o", s(&out), "--set", "decimate.target_faces=3000"][..], &PRE].concat()), "run");
    check_prepass(&j, "run");
    assert_eq!(j["faces_in"].as_u64(), j["prepass"]["faces_out"].as_u64());
    let rj: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(rj["prepass"]["ran"], Value::Bool(true), "run.json carries the prepass report");
    assert_eq!(j["watertight_check"]["watertight"], Value::Bool(true), "{}", j["watertight_check"]);
    let o = run(&["run", "builtin:decimate", s(&inp), "-o", s(&d.join("r2")), "--attributes", "--prepass", "on"]);
    assert_eq!(o.status.code(), Some(2));
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(e.contains("--prepass") && e.contains("--attributes"), "{e}");
}

#[test]
fn p5_default_and_off_leave_every_command_unchanged() {
    // no `prepass` key without the option, and `off` / `auto` below the threshold write the same bytes as the default
    let d = test_dir("ident");
    let inp = sphere_input(&d);
    let (a, b, c) = (d.join("a.glb"), d.join("b.glb"), d.join("c.glb"));
    let base = ["voxel", s(&inp), "--faces", "2000"];
    let oa = ok(&run(&[&base[..], &["-o", s(&a)]].concat()), "voxel default");
    ok(&run(&[&base[..], &["-o", s(&b), "--prepass", "off"]].concat()), "voxel off");
    let oc = ok(&run(&[&base[..], &["-o", s(&c), "--prepass", "auto"]].concat()), "voxel auto");
    assert!(oa.get("prepass").is_none());
    assert_eq!(oc["prepass"]["ran"], Value::Bool(false));
    let ba = std::fs::read(&a).unwrap();
    assert_eq!(ba, std::fs::read(&b).unwrap());
    assert_eq!(ba, std::fs::read(&c).unwrap());
    let ca = ok(&run(&["clean", s(&inp), "-o", s(&d.join("ca.glb"))]), "clean default");
    assert!(ca.get("prepass").is_none());
    let va = ok(&run(&["visibility", s(&inp), "--dirs", "16"]), "visibility default");
    assert!(va.get("prepass").is_none());
}

#[test]
fn p5_crease_flag_validated_and_reported() {
    let d = test_dir("crease");
    let inp = sphere_input(&d);
    let o = run(&["decimate", s(&inp), "-o", s(&d.join("x.glb")), "--target-faces", "1000", "--prepass", "on", "--prepass-crease-deg", "200"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--prepass-crease-deg"), "{}", String::from_utf8_lossy(&o.stderr));
    let j = ok(&run(&["decimate", s(&inp), "-o", s(&d.join("y.glb")), "--target-faces", "1000", "--prepass", "on", "--prepass-faces", "20000", "--prepass-crease-deg", "60"]), "crease");
    assert_eq!(j["prepass"]["report"]["crease_deg"].as_f64(), Some(60.0));
    assert_eq!(j["watertight_check"]["watertight"], Value::Bool(true));
}

#[test]
fn p5v_threshold_boundary_per_face_exclusions_and_measured_defaults() {
    // FYM-P5v decision: only the `visibility` summary (without --scores / --glb / -o) runs `auto` by default above
    // `--prepass-threshold`; `voxel` flips back to `off` (thin wires / struts lost on Wright Flyer & multi-garment cells),
    // and decimate / quad / clean / run stay `off` unless asked. Also verifies exact equality `faces == threshold` does
    // NOT run `auto`, and every per-face output flag of `visibility` disables `default_auto`.
    let d = test_dir("defaults");
    let inp = sphere_input(&d); // 81,920 faces
    let lowt = ["--prepass-threshold", "50000", "--prepass-faces", "20000"];

    // visibility summary above threshold -> runs auto by default
    let vi = ok(&run(&[&["visibility", s(&inp), "--dirs", "16"][..], &lowt].concat()), "visibility default");
    assert_eq!(vi["prepass"]["ran"], Value::Bool(true), "{}", vi["prepass"]);
    assert_eq!(vi["prepass"]["mode"], Value::String("auto".into()));

    // exact equality (81,920 == 81,920) -> strictly `>`, must NOT run
    let vi_eq = ok(&run(&["visibility", s(&inp), "--dirs", "16", "--prepass-threshold", "81920", "--prepass-faces", "20000"]), "visibility eq threshold");
    assert!(vi_eq.get("prepass").is_none(), "auto must run only strictly above threshold: {vi_eq}");

    // each per-face output flag of visibility disables default_auto
    let vs = ok(&run(&[&["visibility", s(&inp), "--dirs", "16", "--scores", s(&d.join("sc.json"))][..], &lowt].concat()), "visibility scores");
    assert!(vs.get("prepass").is_none(), "per-face --scores must stay per input face by default");
    assert_eq!(vs["faces"].as_u64(), Some(81920));
    let vg = ok(&run(&[&["visibility", s(&inp), "--dirs", "16", "--glb", s(&d.join("vis.glb"))][..], &lowt].concat()), "visibility glb");
    assert!(vg.get("prepass").is_none(), "per-face --glb must stay per input face by default");
    let vo = ok(&run(&[&["visibility", s(&inp), "--dirs", "16", "-o", s(&d.join("vo.glb"))][..], &lowt].concat()), "visibility -o");
    assert!(vo.get("prepass").is_none(), "per-face -o must stay per input face by default");

    // voxel, decimate, clean, quad, run stay off by default above threshold
    let v = ok(&run(&[&["voxel", s(&inp), "-o", s(&d.join("v.glb")), "--faces", "2000"][..], &lowt].concat()), "voxel default");
    assert!(v.get("prepass").is_none(), "voxel flips to off by default (FYM-P5v thin-part rule): {v}");
    let de = ok(&run(&[&["decimate", s(&inp), "-o", s(&d.join("x.glb")), "--target-faces", "1000"][..], &lowt].concat()), "decimate default");
    assert!(de.get("prepass").is_none(), "decimate stays off by default");
    let cl = ok(&run(&[&["clean", s(&inp), "-o", s(&d.join("c.glb"))][..], &lowt].concat()), "clean default");
    assert!(cl.get("prepass").is_none(), "clean stays off by default");
}

#[test]
fn p5v_stderr_human_note_quad_report_and_origin_offset_cli() {
    let d = test_dir("p5v_fixes");
    let inp = sphere_input(&d);

    // 1. Every command that runs the pre-pass says so once on stderr in human words, and quad_report.json carries `prepass`.
    let qdir = d.join("q");
    let oq = run(&[&["quad", s(&inp), "--out", s(&qdir), "--budgets", "2000"][..], &PRE].concat());
    let _ = ok(&oq, "quad prepass");
    let qerr = String::from_utf8_lossy(&oq.stderr);
    assert_eq!(qerr.lines().filter(|l| l.contains("pre-pass reduced")).count(), 1, "quad stderr must report pre-pass once: {qerr}");
    let qr: Value = serde_json::from_slice(&std::fs::read(qdir.join("quad_report.json")).unwrap()).unwrap();
    assert_eq!(qr["prepass"]["ran"], Value::Bool(true), "quad_report.json must record prepass: {qr}");

    let ov = run(&[&["visibility", s(&inp), "--dirs", "16"][..], &PRE].concat());
    let _ = ok(&ov, "vis prepass");
    let verr = String::from_utf8_lossy(&ov.stderr);
    assert_eq!(verr.lines().filter(|l| l.contains("pre-pass reduced")).count(), 1, "vis stderr must report pre-pass once: {verr}");

    // 2. Fine closed .obj at +10,000 world offset stays closed through CLI `decimate --prepass on`.
    let mut small_off = icosphere(0.02, 5); // 20,480 faces, edge ~0.0012 (comparable to f32 ULP ~0.00098 at 10,000)
    for p in &mut small_off.positions {
        *p = [p[0] + 10_000.0, p[1] + 10_000.0, p[2] + 10_000.0];
    }
    let off_in = d.join("off10k.obj");
    let off_out = d.join("off10k_dec.obj");
    fymesher_core::io::save_obj(&off_in, &small_off).unwrap();
    let od = run(&["decimate", s(&off_in), "-o", s(&off_out), "--target-faces", "1000", "--prepass", "on", "--prepass-faces", "4000"]);
    let _ = ok(&od, "decimate off10k");
    let mut out_m = fymesher_core::io::load(&off_out).unwrap();
    for p in &mut out_m.positions {
        *p = [p[0] - 10_000.0, p[1] - 10_000.0, p[2] - 10_000.0];
    }
    let ts = fymesher_core::watertight::topo_summary(&out_m);
    assert!(ts.watertight, "decimate --prepass on at +10,000 opened the closed mesh: {ts:?}");
}
