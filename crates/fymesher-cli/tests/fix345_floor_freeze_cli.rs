//! FYM-FIX345: a closed part that reaches its volume floor is frozen and the rest of the model keeps reducing (before:
//! the first such part stopped the whole run). Exit 4 only when no allowed collapse is left.

use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fix345").join(name);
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

/// a sphere of 1280 faces beside a small one of 320, which reaches its floor first
fn big_and_small(d: &Path) -> PathBuf {
    save(d, &joined(&[icosphere(1.0, 3), placed(icosphere(1.0, 2), 0.1, 10.0, false)]))
}

#[test]
fn fix345_the_rest_keeps_reducing_to_the_budget() {
    let d = dir("goes_on");
    let input = big_and_small(&d);
    let weights = d.join("weights.json");
    std::fs::write(&weights, serde_json::json!({"face_weights": vec![1.0; 1600]}).to_string()).unwrap();
    let controls = d.join("controls.json");
    std::fs::write(&controls, r#"{"version":1}"#).unwrap();
    let paths: [(&str, Vec<&str>); 5] = [
        ("plain", vec![]),
        ("weights", vec!["--weights", weights.to_str().unwrap()]),
        ("controls", vec!["--controls", controls.to_str().unwrap()]),
        ("keep", vec!["--keep-components"]),
        ("prepass", vec!["--prepass", "on", "--prepass-faces", "900"]),
    ];
    for (name, extra) in paths {
        let out = d.join(format!("{name}.obj"));
        let (code, j, err) = decimate(&input, &out, 200, &extra);
        assert_eq!(code, 0, "{name}: {err}");
        assert!(fymesher_core::io::load(&out).unwrap().triangles.len() <= 200, "{name}");
        let (big, small) = (kept(&input, &out, 0.0, 3.0), kept(&input, &out, 10.0, 3.0));
        assert!(big >= 0.8 - 1e-9 && small >= 0.8 - 1e-9, "{name}: big {big}, small {small}");
        assert!(j["stats"].get("volume_floor").is_none(), "{name}: {j}");
    }
    let out = d.join("run");
    let (code, j, err) =
        fym(&["run", "builtin:decimate", input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--set", "decimate.target_faces=200"]);
    assert_eq!(code, 0, "recipe: {err}");
    let out = out.join("out.glb");
    assert!(fymesher_core::io::load(&out).unwrap().triangles.len() <= 200, "recipe");
    // (GLB stores f32)
    let (big, small) = (kept(&input, &out, 0.0, 3.0), kept(&input, &out, 10.0, 3.0));
    assert!(big >= 0.8 - 1e-6 && small >= 0.8 - 1e-6, "recipe: big {big}, small {small}");
    assert!(j["steps"].to_string().contains("\"stats\""), "recipe: {j}");
    assert!(!j.to_string().contains("\"volume_floor\""), "recipe: {j}");
}

/// The small part freezes, then the error bound of `stall_guard` stops the large one: the stop is the error bound's, with
/// its ordinary 10 % budget tolerance, and nothing says that the volume bound ended the run.
#[test]
fn fix345_an_error_bound_stop_is_not_a_volume_stop() {
    let d = dir("guard");
    let input = big_and_small(&d);
    // `builtin:decimate` without its `budget` block (which sets 2 %): the ordinary tolerance is 10 %
    let recipe = d.join("plain.json");
    std::fs::write(
        &recipe,
        r#"{"recipe":1,"id":"decimate","load":{"weld":{"mode":"exact"}},"steps":[
            {"do":"run","id":"decimate","module":"decimate.qem","params":{"target_faces":8}},
            {"do":"save","id":"out","path":"out.glb"}]}"#,
    )
    .unwrap();
    let run = |name: &str, target: usize, extra: &[&str]| {
        let out = d.join(name);
        let t = format!("decimate.target_faces={target}");
        let mut a = vec!["run", recipe.to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--set", &t];
        a.extend_from_slice(&["--set", r#"decimate.stall_guard={"max_error":0.005}"#]);
        a.extend_from_slice(extra);
        let (code, j, err) = fym(&a);
        (code, j, err, out.join("out.glb"))
    };
    for (name, extra) in [("plain", vec![]), ("controls", vec!["--set", r#"decimate.controls={"version":1}"#])] {
        let (code, j, err, out) = run(name, 8, &extra);
        assert_eq!(code, 4, "{name}: {err}");
        assert!(err.contains("error bound"), "{name}: {err}");
        for wrong in ["allow_volume_loss", "no other collapse", "volume bound", "of its volume"] {
            assert!(!err.contains(wrong) && !j.to_string().contains(wrong), "{name}: '{wrong}': {err}\n{j}");
        }
        assert!(!j.to_string().contains("\"volume_floor\""), "{name}: {j}");
        assert_eq!(j["budget_check"]["missed"][0]["tolerance"], 0.1, "{name}: {j}");
        // the case is the one meant: the small part is at its bound, the large one is not
        let (big, small) = (kept(&input, &out, 0.0, 3.0), kept(&input, &out, 10.0, 3.0));
        assert!((0.8 - 1e-6..0.85).contains(&small) && big > 0.85, "{name}: big {big}, small {small}");
        // the same stop within 10 % of the budget is no miss
        let faces = fymesher_core::io::load(&out).unwrap().triangles.len();
        let near = (faces * 10).div_ceil(11);
        assert!(near < faces, "{faces}");
        let (code, _, err, out) = run(&format!("{name}_near"), near, &extra);
        assert_eq!(code, 0, "{name} near {near}: {err}");
        assert_eq!(fymesher_core::io::load(&out).unwrap().triangles.len(), faces, "{name}");
        assert!(err.contains("error bound"), "{name}: {err}");
    }
}

#[test]
fn fix345_with_every_part_frozen_the_line_names_them() {
    let d = dir("all_frozen");
    let input = big_and_small(&d);
    let out = d.join("out.obj");
    let (code, j, err) = decimate(&input, &out, 8, &[]);
    assert_eq!(code, 4, "{err}");
    let faces = fymesher_core::io::load(&out).unwrap().triangles.len();
    let want = format!("2 part(s) frozen at that bound hold {faces} faces");
    assert_eq!(err.matches(&want).count(), 1, "want '{want}' once: {err}");
    assert_eq!(j["stats"]["volume_floor"]["parts_frozen"], 2, "{j}");
    assert_eq!(j["stats"]["volume_floor"]["faces_frozen"], faces, "{j}");
    let (big, small) = (kept(&input, &out, 0.0, 3.0), kept(&input, &out, 10.0, 3.0));
    assert!(big >= 0.8 - 1e-9 && small >= 0.8 - 1e-9, "big {big}, small {small}");
}

/// Beside an open part: only the closed one freezes (the open one is not bound and may reduce to nothing).
#[test]
fn fix345_an_open_part_is_not_frozen() {
    let d = dir("open");
    let input = save(&d, &joined(&[icosphere(1.0, 3), holed(placed(icosphere(1.0, 2), 1.0, 10.0, false))]));
    let out = d.join("out.obj");
    let (code, j, err) = decimate(&input, &out, 8, &[]);
    assert_eq!(code, 4, "{err}");
    let stop = &j["stats"]["volume_floor"];
    assert_eq!(stop["parts_frozen"], 1, "{j}");
    let faces = fymesher_core::io::load(&out).unwrap().triangles.len() as u64;
    assert!(stop["faces_frozen"].as_u64().unwrap() <= faces, "{faces}: {j}");
    assert!(kept(&input, &out, 0.0, 3.0) >= 0.8 - 1e-9);
}

/// A single-part model's report has no frozen counts (it is what it was).
#[test]
fn fix345_a_single_part_report_is_unchanged() {
    let d = dir("one");
    let input = save(&d, &icosphere(1.0, 3));
    let (code, j, err) = decimate(&input, &d.join("out.obj"), 8, &[]);
    assert_eq!(code, 4, "{err}");
    assert!(j["stats"]["volume_floor"].get("parts_frozen").is_none(), "{j}");
    assert!(!err.contains("frozen"), "{err}");
}

/// Frozen means frozen: the small part ends with the faces it has when it is reduced alone (where the first refusal ends
/// the run), although the run goes on in the large one. The ripples leave it collapses that would still pass the bound.
#[test]
fn fix345_a_frozen_part_takes_no_more_collapses() {
    let rippled = || {
        let mut m = icosphere(1.0, 2);
        for p in &mut m.positions {
            let r = 1.0 + 0.6 * (5.0 * p[0]).sin();
            *p = [p[0] * r, p[1] * r, p[2] * r];
        }
        placed(m, 0.1, 10.0, false)
    };
    let part_faces = |input: &Path, out: &Path| {
        let (code, _, err) = decimate(input, out, 8, &[]);
        assert_eq!(code, 4, "{err}");
        let m = fymesher_core::io::load(out).unwrap();
        m.triangles.iter().filter(|t| m.positions[t[0] as usize][0] > 5.0).count()
    };
    let d = dir("frozen_alone");
    let alone = part_faces(&save(&d, &rippled()), &d.join("out.obj"));
    let d = dir("frozen_beside");
    let beside = part_faces(&save(&d, &joined(&[icosphere(1.0, 3), rippled()])), &d.join("out.obj"));
    assert!(alone > 8, "{alone}");
    assert_eq!(beside, alone);
}
