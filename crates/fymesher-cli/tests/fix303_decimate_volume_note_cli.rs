//! FYM-FIX303: `fymesher decimate` is never silent about losing volume: when the closed components end below 80 % of
//! their input volume (in total or one of them) `stats.volume` says so, and one stderr `note:` says when a closed input
//! does in total. Report only: the output is unchanged.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const NOTE: &str = "note: decimation:";

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fix303").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

type Mesh = (Vec<[f64; 3]>, Vec<[usize; 3]>);

/// `nu x nv` grid of quads from `p(i, j)`, closed in `u`; closed in `v` too when `wrap_v`.
fn grid(nu: usize, nv: usize, wrap_v: bool, p: impl Fn(usize, usize) -> [f64; 3]) -> Mesh {
    let rows = if wrap_v { nv } else { nv + 1 };
    let v = (0..rows).flat_map(|j| (0..nu).map(move |i| (i, j))).map(|(i, j)| p(i, j)).collect();
    let id = |i: usize, j: usize| (j % rows) * nu + i % nu;
    let mut f = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            f.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            f.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    (v, f)
}

const TAU: f64 = std::f64::consts::TAU;

fn torus(x: f64) -> Mesh {
    grid(96, 48, true, |i, j| {
        let (u, w) = (TAU * i as f64 / 96.0, TAU * j as f64 / 48.0);
        let r = 1.0 + 0.3 * w.cos();
        [x + r * u.cos(), r * u.sin(), 0.3 * w.sin()]
    })
}

/// Rings between two pole fans; `ring(t)` gives (radius, z) for t in (0, 1), bottom to top.
fn capped(nu: usize, rings: usize, z0: f64, z1: f64, ring: impl Fn(f64) -> (f64, f64)) -> Mesh {
    let (mut v, mut f) = grid(nu, rings - 1, false, |i, j| {
        let (r, z) = ring((j as f64 + 0.5) / rings as f64);
        let u = TAU * i as f64 / nu as f64;
        [r * u.cos(), r * u.sin(), z]
    });
    let (s, n) = (v.len(), v.len() + 1);
    v.push([0.0, 0.0, z0]);
    v.push([0.0, 0.0, z1]);
    for i in 0..nu {
        f.push([s, (i + 1) % nu, i]);
        f.push([n, (rings - 1) * nu + i, (rings - 1) * nu + (i + 1) % nu]);
    }
    (v, f)
}

fn sphere() -> Mesh {
    capped(96, 48, -1.0, 1.0, |t| {
        let a = std::f64::consts::PI * t;
        (a.sin(), -a.cos())
    })
}

fn cylinder() -> Mesh {
    capped(48, 24, -1.0, 1.0, |t| (1.0, 2.0 * t - 1.0))
}

fn write_obj(p: &Path, meshes: &[Mesh]) -> usize {
    let (mut s, mut base, mut faces) = (String::new(), 1, 0);
    for (v, f) in meshes {
        for x in v {
            s += &format!("v {} {} {}\n", x[0], x[1], x[2]);
        }
        for t in f {
            s += &format!("f {} {} {}\n", t[0] + base, t[1] + base, t[2] + base);
        }
        base += v.len();
        faces += f.len();
    }
    std::fs::write(p, s).unwrap();
    faces
}

fn decimate(input: &Path, out: &Path, target: usize, extra: &[&str]) -> (Value, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .arg("decimate")
        .arg(input)
        .arg("-o")
        .arg(out)
        .args(["--target-faces", &target.to_string()])
        .args(extra)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    let j = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {err}"));
    (j, err)
}

/// A closed octahedron decimated to 4 faces keeps far less than 80 % of its volume: the report names it, on the plain,
/// `--weights`, `--controls` and `--work` paths.
#[test]
fn fix303_a_closed_input_that_loses_volume_is_reported_on_every_path() {
    let d = dir("loss");
    // an octahedron at 4 faces: a tetrahedron inside it, the smallest honest loss
    let input = d.join("oct.obj");
    std::fs::write(&input, OCT).unwrap();
    let weights = d.join("weights.json");
    std::fs::write(&weights, serde_json::json!({"face_weights": vec![1.0; 8]}).to_string()).unwrap();
    let controls = d.join("controls.json");
    std::fs::write(&controls, r#"{"version":1}"#).unwrap();
    let paths: [(&str, Vec<&str>, &str); 4] = [
        ("plain", vec![], "stats"),
        ("weights", vec!["--weights", weights.to_str().unwrap()], "stats"),
        ("controls", vec!["--controls", controls.to_str().unwrap()], "stats"),
        ("work", vec!["--work", r#"{"creases":"none","fair":false}"#], "work"),
    ];
    for (name, extra, key) in paths {
        // FYM-FIX319: report only is what the flag keeps
        let extra: Vec<&str> = extra.into_iter().chain(["--allow-volume-loss"]).collect();
        let (j, err) = decimate(&input, &d.join(format!("{name}.obj")), 4, &extra);
        let ratio = j[key]["volume"]["ratio"].as_f64().unwrap_or_else(|| panic!("{name}: no {key}.volume.ratio: {j}"));
        assert!(ratio < 0.8, "{name}: ratio {ratio}");
        assert_eq!(err.matches(NOTE).count(), 1, "{name}: {err}");
    }
}

const OCT: &str = "v 1 0 0\nv -1 0 0\nv 0 1 0\nv 0 -1 0\nv 0 0 1\nv 0 0 -1\n\
                   f 1 3 5\nf 3 2 5\nf 2 4 5\nf 4 1 5\nf 3 1 6\nf 2 3 6\nf 4 2 6\nf 1 4 6\n";

/// A small part loses its volume while the total stays: `stats.volume.components` names it, and there is no note.
#[test]
fn fix303_a_component_that_loses_volume_is_listed() {
    let d = dir("parts");
    let small: Mesh = (
        [[3.02, 0.0, 0.0], [2.98, 0.0, 0.0], [3.0, 0.02, 0.0], [3.0, -0.02, 0.0], [3.0, 0.0, 0.02], [3.0, 0.0, -0.02]].to_vec(),
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]].to_vec(),
    );
    let input = d.join("two.obj");
    let n = write_obj(&input, &[torus(0.0), small]);
    // FYM-FIX333: the listing is report only; the small part's own bound is what the flag turns off
    let (j, err) = decimate(&input, &d.join("out.obj"), n / 50, &["--allow-volume-loss"]);
    let v = &j["stats"]["volume"];
    let parts = v["components"].as_array().unwrap_or_else(|| panic!("{j}"));
    assert_eq!(parts.len(), 2, "{j}");
    assert!(v["ratio"].as_f64().unwrap() > 0.8, "{j}");
    assert!(parts[0]["ratio"].as_f64().unwrap() > 0.8, "{j}");
    assert!(parts[1]["ratio"].as_f64().unwrap() < 0.8, "{j}");
    assert_eq!(parts[1]["faces_in"], 8, "{j}");
    assert!(!err.contains(NOTE), "{err}");
}

#[test]
fn fix303_no_note_for_sphere_cylinder_torus_at_one_percent() {
    let d = dir("shapes");
    for (name, mesh) in [("sphere", sphere()), ("cylinder", cylinder()), ("torus", torus(0.0))] {
        let input = d.join(format!("{name}.obj"));
        let n = write_obj(&input, &[mesh]);
        let (j, err) = decimate(&input, &d.join(format!("{name}_out.obj")), n / 100, &[]);
        assert!(j["stats"].get("volume").is_none(), "{name}: {j}");
        assert!(!err.contains(NOTE), "{name}: {err}");
    }
}

#[test]
fn fix303_an_open_input_never_gets_the_note() {
    let d = dir("open");
    let input = d.join("open.obj");
    // the octahedron without one face
    std::fs::write(
        &input,
        "v 1 0 0\nv -1 0 0\nv 0 1 0\nv 0 -1 0\nv 0 0 1\nv 0 0 -1\n\
         f 1 3 5\nf 3 2 5\nf 2 4 5\nf 4 1 5\nf 3 1 6\nf 2 3 6\nf 4 2 6\n",
    )
    .unwrap();
    let (j, err) = decimate(&input, &d.join("out.obj"), 3, &[]);
    assert!(j["stats"].get("volume").is_none(), "{j}");
    assert!(!err.contains(NOTE), "{err}");
}

/// gso-squirrel (closed, genus 98; bench cache, skipped when absent): at 1100 faces half the volume is gone, mostly in
/// strict QEM before any recovery.
#[test]
#[ignore = "needs external bench cache (~/.cache/fymesher-bench/raw/gso-squirrel/model.obj)"]
fn fix303_gso_squirrel_volume_loss_is_reported() {
    let home = std::env::var("HOME").expect("HOME must be set for external bench cache test");
    let input = PathBuf::from(home).join(".cache/fymesher-bench/raw/gso-squirrel/model.obj");
    assert!(input.is_file(), "external bench asset {} is missing", input.display());
    let d = dir("squirrel");
    let (j, err) = decimate(&input, &d.join("out.obj"), 1100, &["--allow-volume-loss"]);
    let ratio = j["stats"]["volume"]["ratio"].as_f64().unwrap_or_else(|| panic!("no stats.volume.ratio: {j}"));
    assert!((0.55..0.59).contains(&ratio), "ratio {ratio}");
    assert_eq!(err.matches(NOTE).count(), 1, "{err}");
}

/// FYM-FIX312: parts that disappear are named, open or closed, on the plain, `--weights` and `--controls` paths.
#[test]
fn fix312_decimate_names_open_parts_that_disappear() {
    let d = dir("vanish");
    // 20 unit cubes without their top face
    let cube: Mesh = (
        (0..8).map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64]).collect(),
        [[0, 2, 3, 1], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
            .iter()
            .flat_map(|&[a, b, c, e]: &[usize; 4]| [[a, b, c], [a, c, e]])
            .collect(),
    );
    let cubes: Vec<Mesh> = (0..20)
        .map(|k| (cube.0.iter().map(|p| [p[0] + 3.0 * k as f64, p[1], p[2]]).collect(), cube.1.clone()))
        .collect();
    let input = d.join("cubes.obj");
    let n = write_obj(&input, &cubes);
    let weights = d.join("weights.json");
    std::fs::write(&weights, serde_json::json!({"face_weights": vec![1.0; n]}).to_string()).unwrap();
    let controls = d.join("controls.json");
    std::fs::write(&controls, r#"{"version":1}"#).unwrap();
    for (name, extra) in [
        ("plain", vec![]),
        ("weights", vec!["--weights", weights.to_str().unwrap()]),
        ("controls", vec!["--controls", controls.to_str().unwrap()]),
    ] {
        let out = d.join(format!("{name}.obj"));
        let (_, err) = decimate(&input, &out, 20, &extra);
        let mut m = fymesher_core::io::load(&out).unwrap();
        m.weld(0.0);
        let left = fymesher_core::decimate::PartCensus::of(&m.positions, &m.triangles).n_parts();
        assert!(left < 20, "{name}: the fixture loses no part");
        let line = format!("{} of 20 input part(s) disappeared", 20 - left);
        assert_eq!(err.lines().filter(|l| l.contains(&line) && l.contains(" % of the input surface area")).count(), 1, "{name}: {err}");
    }
}
