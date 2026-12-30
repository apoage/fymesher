//! FYM-FIX319: decimation of a CLOSED input stops before the first collapse that would take the input's signed volume
//! below 80 %: exit 4, one stderr line, `stats.volume_floor`. `--allow-volume-loss` (recipes: `allow_volume_loss`)
//! restores the report-only behaviour. Every closed part is bound whichever way its faces are wound
//! (FYM-FIX331, FYM-FIX333); open parts are not.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fix319").join(name);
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

const OCT: &str = "v 1 0 0\nv -1 0 0\nv 0 1 0\nv 0 -1 0\nv 0 0 1\nv 0 0 -1\n\
                   f 1 3 5\nf 3 2 5\nf 2 4 5\nf 4 1 5\nf 3 1 6\nf 2 3 6\nf 4 2 6\nf 1 4 6\n";

/// the stop lines on stderr
fn stop_lines(err: &str) -> usize {
    err.lines().filter(|l| l.contains("of its volume") && l.contains("volume ratio")).count()
}

fn assert_stopped(name: &str, code: i32, j: &Value, err: &str, budget: usize) -> (u64, f64) {
    assert_eq!(code, 4, "{name}: {err}");
    assert_eq!(j["budget_missed"], true, "{name}: {j}");
    let faces = j["topology"]["faces"].as_u64().or_else(|| j["stats"]["faces_out"].as_u64()).unwrap();
    let ratio = j["stats"]["volume_floor"]["ratio"].as_f64().unwrap_or_else(|| panic!("{name}: no stats.volume_floor: {j}"));
    assert!(ratio >= 0.8, "{name}: ratio {ratio}");
    assert_eq!(j["stats"]["volume_floor"]["min_volume_ratio"], 0.8, "{name}: {j}");
    assert_eq!(stop_lines(err), 1, "{name}: {err}");
    assert!(err.contains(&format!("{faces} faces for a budget of {budget}")), "{name}: {err}");
    assert!(!err.contains("note: decimation:"), "{name}: {err}");
    (faces, ratio)
}

#[test]
fn fix319_a_closed_input_stops_on_every_path() {
    let d = dir("oct");
    let input = d.join("oct.obj");
    std::fs::write(&input, OCT).unwrap();
    let weights = d.join("weights.json");
    std::fs::write(&weights, serde_json::json!({"face_weights": vec![1.0; 8]}).to_string()).unwrap();
    let controls = d.join("controls.json");
    std::fs::write(&controls, r#"{"version":1}"#).unwrap();
    let paths: [(&str, Vec<&str>); 4] = [
        ("plain", vec![]),
        ("weights", vec!["--weights", weights.to_str().unwrap()]),
        ("controls", vec!["--controls", controls.to_str().unwrap()]),
        ("keep", vec!["--keep-components"]),
    ];
    let vol_in = str7_shells(&input).into_iter().sum::<f64>();
    for (name, mut extra) in paths {
        let out = d.join(format!("{name}.obj"));
        let (code, j, err) = decimate(&input, &out, 4, &extra);
        let (faces, reported_ratio) = assert_stopped(name, code, &j, &err, 4);
        assert!(faces > 4, "{name}");
        assert!(out.is_file(), "{name}: the mesh is written");
        let m_out = fymesher_core::io::load(&out).unwrap();
        assert_eq!(m_out.n_faces(), faces as usize, "{name}: reloaded face count disagrees with report");
        let vol_out = str7_shells(&out).into_iter().sum::<f64>();
        let file_ratio = vol_out / vol_in;
        assert!(file_ratio.is_finite() && file_ratio >= 0.80 - 1e-9, "{name}: reloaded signed volume ratio {file_ratio} < 0.80");
        assert!((file_ratio - reported_ratio).abs() < 1e-3, "{name}: reloaded ratio {file_ratio} vs reported {reported_ratio}");
        // accepted miss: exit 0, the mesh stays stopped
        let mut accept = extra.clone();
        accept.push("--allow-over-budget");
        let (code, _, err) = decimate(&input, &d.join(format!("{name}_acc.obj")), 4, &accept);
        assert_eq!(code, 0, "{name}: {err}");
        // the flag: continue to the budget and report
        extra.push("--allow-volume-loss");
        let loss = d.join(format!("{name}_loss.obj"));
        let (code, j, err) = decimate(&input, &loss, 4, &extra);
        assert_eq!(code, 0, "{name}: {err}");
        assert!(j["stats"].get("volume_floor").is_none(), "{name}: {j}");
        assert!(j["stats"]["volume"]["ratio"].as_f64().unwrap() < 0.8, "{name}: {j}");
        let loss_ratio = str7_shells(&loss).into_iter().sum::<f64>() / vol_in;
        assert!(loss_ratio.is_finite() && loss_ratio < 0.8, "{name}: reloaded loss ratio {loss_ratio} >= 0.8");
        assert_eq!(err.matches("note: decimation:").count(), 1, "{name}: {err}");
    }
}

#[test]
fn fix319_the_decimate_recipe_refuses_too() {
    let d = dir("recipe");
    let input = d.join("oct.obj");
    std::fs::write(&input, OCT).unwrap();
    let run = |out: &str, extra: &[&str]| {
        let out = d.join(out);
        let mut a = vec!["run", "builtin:decimate", input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--set", "decimate.target_faces=4"];
        a.extend_from_slice(extra);
        fym(&a)
    };
    let (code, j, err) = run("stop", &[]);
    assert_eq!(code, 4, "{err}");
    assert_eq!(j["budget_missed"], true, "{j}");
    assert_eq!(stop_lines(&err), 1, "{err}");
    let (code, _, err) = run("loss", &["--set", "decimate.allow_volume_loss=true"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(stop_lines(&err), 0, "{err}");
}

/// FYM-FIX331: a closed model wound inward as a whole is bound like an outward one, on every path and in the recipe;
/// `--allow-volume-loss` continues to the budget as before.
#[test]
fn fix331_a_wholly_inward_model_is_bound_on_every_path() {
    let d = dir("oct_inward");
    let input = d.join("oct.obj");
    // swap the last two corners of every face
    let inward: String = OCT
        .lines()
        .map(|l| match l.split_whitespace().collect::<Vec<_>>()[..] {
            ["f", a, b, c] => format!("f {a} {c} {b}\n"),
            _ => format!("{l}\n"),
        })
        .collect();
    std::fs::write(&input, inward).unwrap();
    let weights = d.join("weights.json");
    std::fs::write(&weights, serde_json::json!({"face_weights": vec![1.0; 8]}).to_string()).unwrap();
    let controls = d.join("controls.json");
    std::fs::write(&controls, r#"{"version":1}"#).unwrap();
    let paths: [(&str, Vec<&str>); 4] = [
        ("plain", vec![]),
        ("weights", vec!["--weights", weights.to_str().unwrap()]),
        ("controls", vec!["--controls", controls.to_str().unwrap()]),
        ("keep", vec!["--keep-components"]),
    ];
    for (name, mut extra) in paths {
        let (code, j, err) = decimate(&input, &d.join(format!("{name}.obj")), 4, &extra);
        let (faces, _) = assert_stopped(name, code, &j, &err, 4);
        assert!(faces > 4, "{name}");
        extra.push("--allow-volume-loss");
        let (code, j, err) = decimate(&input, &d.join(format!("{name}_loss.obj")), 4, &extra);
        assert_eq!(code, 0, "{name}: {err}");
        assert!(j["stats"].get("volume_floor").is_none(), "{name}: {j}");
        assert!(j["stats"]["volume"]["ratio"].as_f64().unwrap() < 0.8, "{name}: {j}");
    }
    let out = d.join("recipe");
    let base = ["run", "builtin:decimate", input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--set", "decimate.target_faces=4"];
    let (code, j, err) = fym(&base);
    assert_eq!(code, 4, "{err}");
    assert_eq!(j["budget_missed"], true, "{j}");
    assert_eq!(stop_lines(&err), 1, "{err}");
    let out = d.join("recipe_loss");
    let mut a = base.to_vec();
    a[4] = out.to_str().unwrap();
    a.extend(["--set", "decimate.allow_volume_loss=true"]);
    let (code, _, err) = fym(&a);
    assert_eq!(code, 0, "{err}");
}

/// Open inputs are outside the bound: 20 unit cubes without their top face give the same bytes with and without the flag.
#[test]
fn fix319_open_cubes_are_not_bound() {
    let d = dir("cubes");
    let quads = [[0, 2, 3, 1], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let mut s = String::new();
    for k in 0..20 {
        for i in 0..8 {
            s += &format!("v {} {} {}\n", (i & 1) + 3 * k, (i >> 1) & 1, (i >> 2) & 1);
        }
        for [a, b, c, e] in quads {
            let o = 8 * k + 1;
            s += &format!("f {} {} {}\nf {} {} {}\n", a + o, b + o, c + o, a + o, c + o, e + o);
        }
    }
    let input = d.join("cubes.obj");
    std::fs::write(&input, s).unwrap();
    let (code, j, err) = decimate(&input, &d.join("a.obj"), 20, &[]);
    assert!(j["stats"].get("volume_floor").is_none(), "{j}");
    assert_eq!(stop_lines(&err), 0, "{err}");
    let (code_flag, _, _) = decimate(&input, &d.join("b.obj"), 20, &["--allow-volume-loss"]);
    assert_eq!(code, code_flag, "{err}");
    assert_eq!(std::fs::read(d.join("a.obj")).unwrap(), std::fs::read(d.join("b.obj")).unwrap());
}

/// a model of the external bench cache; panics when absent (tests using this are `#[ignore]`d)
fn bench_model(rel: &str) -> PathBuf {
    let home = std::env::var_os("HOME").expect("HOME must be set for external bench cache test");
    let p = PathBuf::from(home).join(".cache/fymesher-bench").join(rel);
    assert!(p.is_file(), "external bench asset {} is missing", p.display());
    p
}

#[test]
#[ignore = "needs external bench cache (~/.cache/fymesher-bench/raw/gso-squirrel/model.obj)"]
fn fix319_gso_squirrel_stops() {
    let input = bench_model("raw/gso-squirrel/model.obj");
    let d = dir("squirrel");
    for budget in [674, 1100] {
        let (code, j, err) = decimate(&input, &d.join(format!("{budget}.obj")), budget, &[]);
        let (faces, ratio) = assert_stopped("squirrel", code, &j, &err, budget);
        assert!((1170..=1195).contains(&faces), "{budget}: {faces} faces, ratio {ratio}");
    }
    let (code, j, err) = decimate(&input, &d.join("loss.obj"), 674, &["--allow-volume-loss"]);
    assert_eq!(code, 0, "{err}");
    let ratio = j["stats"]["volume"]["ratio"].as_f64().unwrap();
    assert!((0.55..0.59).contains(&ratio), "ratio {ratio}");
}

#[test]
#[ignore = "needs external bench cache (~/.cache/fymesher-bench/converted/t10k-44950-mk7-extruder-part.obj)"]
fn fix319_cad_extruder_part_stops() {
    let input = bench_model("converted/t10k-44950-mk7-extruder-part.obj");
    let d = dir("extruder");
    let (code, j, err) = decimate(&input, &d.join("out.obj"), 53, &[]);
    let (faces, ratio) = assert_stopped("extruder", code, &j, &err, 53);
    assert!((100..=116).contains(&faces), "{faces} faces, ratio {ratio}");
}

/// crane-spot keeps 0.832 at 1 %: the bound changes nothing.
#[test]
#[ignore = "needs external bench cache (~/.cache/fymesher-bench/raw/crane-spot/spot_triangulated.obj)"]
fn fix319_crane_spot_keeps_its_bytes() {
    let input = bench_model("raw/crane-spot/spot_triangulated.obj");
    let d = dir("spot");
    let (code, j, err) = decimate(&input, &d.join("a.obj"), 59, &[]);
    assert_eq!(code, 0, "{err}");
    assert!(j["stats"].get("volume_floor").is_none(), "{j}");
    let (code, _, err) = decimate(&input, &d.join("b.obj"), 59, &["--allow-volume-loss"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(std::fs::read(d.join("a.obj")).unwrap(), std::fs::read(d.join("b.obj")).unwrap());
}

// ------------------------------------------------------------------------------------------------ FYM-STR7
/// Signed volume of each edge-connected component of the mesh in `path` (read back from the written file).
fn str7_shells(path: &Path) -> Vec<f64> {
    let m = fymesher_core::io::load(path).unwrap();
    let mut parent: Vec<usize> = (0..m.n_verts()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in &m.triangles {
        for k in 1..3 {
            let (a, b) = (find(&mut parent, t[0] as usize), find(&mut parent, t[k] as usize));
            parent[a] = b;
        }
    }
    let mut vol = std::collections::BTreeMap::new();
    for t in &m.triangles {
        let [a, b, c] = t.map(|v| m.positions[v as usize]);
        let v = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        *vol.entry(find(&mut parent, t[0] as usize)).or_insert(0.0) += v / 6.0;
    }
    let mut v: Vec<f64> = vol.into_values().collect();
    v.sort_by(|a: &f64, b| b.abs().total_cmp(&a.abs()));
    v
}

/// total volume kept, each shell counted with the sign it had in the input
fn str7_signed_ratio(input: &[f64], out: &[f64]) -> f64 {
    assert_eq!(input.len(), out.len(), "shell count: {input:?} -> {out:?}");
    input.iter().zip(out).map(|(i, o)| i.signum() * o).sum::<f64>() / input.iter().map(|i| i.abs()).sum::<f64>()
}

/// Decimate `m` to `budget` and judge the written file: every shell keeps its sign, the total volume (each shell with
/// its own input sign) stays at 80 % or more, and the run stops above the budget with exit 4 and says so.
fn str7_assert_floor(name: &str, m: &fymesher_core::TriMesh, budget: usize) {
    let d = dir(name);
    let input = d.join("in.obj");
    fymesher_core::io::save(&input, m).unwrap();
    let out = d.join("out.obj");
    let (code, j, err) = decimate(&input, &out, budget, &[]);
    let (want, got) = (str7_shells(&input), str7_shells(&out));
    let ratio = str7_signed_ratio(&want, &got);
    assert!(ratio >= 0.8, "{name}: signed volume ratio on the file {ratio}: {want:?} -> {got:?}");
    assert!(got.iter().zip(&want).all(|(g, w)| g.signum() == w.signum()), "{name}: a shell turned: {got:?}");
    let faces = fymesher_core::io::load(&out).unwrap().n_faces();
    assert!(faces < m.n_faces() && faces > budget, "{name}: {faces} faces");
    assert_eq!(code, 4, "{name}: {err}");
    assert_eq!(j["topology"]["faces"], faces, "{name}: report and file disagree: {j}");
    let reported = j["stats"]["volume_floor"]["ratio"].as_f64().unwrap_or_else(|| panic!("{name}: {j}"));
    assert!((reported - ratio).abs() < 1e-3, "{name}: reported ratio {reported}, file {ratio}");
}

/// an inward-wound cavity inside an outward shell stops like any closed input
#[test]
fn str6_m4_volume_floor_stops_an_inward_shell() {
    use fymesher_core::primitives::icosphere;
    let mut nested = icosphere(1.0, 2);
    let off = nested.positions.len() as u32;
    let cavity = icosphere(0.7, 2);
    nested.positions.extend_from_slice(&cavity.positions);
    nested.triangles.extend(cavity.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
    str7_assert_floor("nested_cavity", &nested, 16);
}

/// FYM-STR7 D1, fixed by FYM-FIX331: a closed mesh wound inward as a WHOLE is bounded like an outward one (before:
/// icosphere(1, 2) inverted, `--target-faces 8`: signed volume -4.047 -> -2.102 on the file, ratio 0.519, no stop).
#[test]
fn str7_volume_floor_stops_a_wholly_inward_mesh() {
    let mut inward = fymesher_core::primitives::icosphere(1.0, 2);
    for t in &mut inward.triangles {
        t.swap(1, 2);
    }
    str7_assert_floor("wholly_inward", &inward, 8);
}
