//! FYM-T43: run-to-run determinism sweep. Each command line runs in two SEPARATE processes (1 thread vs 4 threads;
//! std's hasher is seeded per process, so both hash-order and thread-count dependence show up here) on three small
//! generated fixtures; exit 0 is required and every output file and stdout is compared byte for byte. Only the exact
//! allowlist of volatile JSON timing/RSS keys is masked; any other key containing `seconds` or `rss` fails the test.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

const THREADS: [&str; 2] = ["1", "4"];

const VOLATILE_KEYS_EXACT: &[&str] = &[
    // The 16 legacy_golden allowlisted timing/RSS keys:
    "seconds", "peak_rss_mb", "seconds_total", "seconds_constraints", "seconds_assemble", "seconds_factor", "seconds_solve",
    "seconds_smooth", "seconds_position", "seconds_extract", "seconds_field", "seconds_work", "seconds_features",
    "seconds_predecimate", "load_seconds", "solve_seconds",
    // Timing keys emitted by quad_flow and voxel (not covered by legacy_golden):
    "pos_dynamic_seconds", "pos_fixed_seconds", "seconds_flip", "seconds_flow",
    "seconds_project", "seconds_sign", "seconds_visibility",
];

fn root() -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("t43_sweep");
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn obj(pos: &[[f64; 3]], faces: &[Vec<u32>]) -> String {
    let mut s = String::new();
    for p in pos {
        s += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for f in faces {
        s += "f";
        for i in f {
            s += &format!(" {}", i + 1);
        }
        s += "\n";
    }
    s
}

fn tris(m: &fymesher_core::TriMesh) -> (Vec<[f64; 3]>, Vec<Vec<u32>>) {
    (m.positions.clone(), m.triangles.iter().map(|t| t.to_vec()).collect())
}

/// Three fixtures: a subdivided icosphere; two spheres of different size (multi-component); a torus (genus 1).
fn fixtures() -> Vec<(&'static str, String)> {
    let (p, f) = tris(&fymesher_core::primitives::icosphere(1.0, 3));
    let ico = obj(&p, &f);
    let (p1, f1) = tris(&fymesher_core::primitives::icosphere(1.0, 2));
    let (p2, f2) = tris(&fymesher_core::primitives::icosphere(0.6, 2));
    let mut pos = p1.clone();
    let mut faces = f1.clone();
    let off = pos.len() as u32;
    pos.extend(p2.iter().map(|q| [q[0] + 3.0, q[1], q[2]]));
    faces.extend(f2.iter().map(|t| t.iter().map(|i| i + off).collect()));
    let two = obj(&pos, &faces);
    let (nu, nv) = (32u32, 16u32);
    let mut tp = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (std::f64::consts::TAU * i as f64 / nu as f64, std::f64::consts::TAU * j as f64 / nv as f64);
            let r = 1.0 + 0.4 * v.cos();
            tp.push([r * u.cos(), r * u.sin(), 0.4 * v.sin()]);
        }
    }
    let mut tf = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b) = (i * nv + j, ((i + 1) % nu) * nv + j);
            let (c, d) = (((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv);
            tf.push(vec![a, b, c]);
            tf.push(vec![a, c, d]);
        }
    }
    vec![("ico.obj", ico), ("two.obj", two), ("torus.obj", obj(&tp, &tf))]
}

/// (name, argument template; `{in}` is the fixture file name, outputs go under `out/`).
fn cases() -> Vec<(&'static str, Vec<&'static str>)> {
    vec![
        ("quad_default", vec!["quad", "{in}", "--out", "out", "--budgets", "400,150", "--mode", "quad"]),
        (
            "quad_flow",
            vec!["quad", "{in}", "--out", "out", "--budgets", "400", "--mode", "quad", "--params", r#"{"integer_solver":"flow"}"#],
        ),
        ("decimate", vec!["decimate", "{in}", "-o", "out/d.obj", "--target-faces", "300"]),
        ("decimate_attributes", vec!["run", "builtin:decimate", "{in}", "-o", "out", "--attributes", "--set", "decimate.target_faces=300", "--save", "m.obj"]),
        ("run_decimate_vis", vec!["run", "builtin:decimate-vis", "{in}", "-o", "out", "--set", "decimate.target_faces=300", "--save", "m.obj"]),
        ("run_game_multipart", vec!["run", "builtin:game-multipart", "{in}", "-o", "out", "--set", "decimate.target_faces=400", "--save", "m.obj"]),
        ("voxel", vec!["voxel", "{in}", "-o", "out/v.obj", "--faces", "300"]),
        ("clean", vec!["clean", "{in}", "-o", "out/c.obj", "--report", "out/report.json"]),
    ]
}

/// The CLI under test; `FYMESHER_SWEEP_BIN` swaps in a wrapper (used once to show the sweep red on a deliberately
/// non-deterministic binary).
fn bin() -> String {
    std::env::var("FYMESHER_SWEEP_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_fymesher").to_string())
}

fn is_suspect(k: &str) -> bool {
    !VOLATILE_KEYS_EXACT.contains(&k) && (k.contains("seconds") || k.contains("rss"))
}

fn volatile_key(k: &str) -> bool {
    VOLATILE_KEYS_EXACT.contains(&k)
}

fn mask(v: &mut serde_json::Value, suspects: &mut BTreeSet<String>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, x) in m.iter_mut() {
                if volatile_key(k) {
                    *x = serde_json::Value::Null;
                } else {
                    if is_suspect(k) {
                        suspects.insert(k.clone());
                    }
                    mask(x, suspects);
                }
            }
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(|x| mask(x, suspects)),
        _ => {}
    }
}

/// Bytes that must be equal: JSON documents masked by exact allowlist and re-serialised, everything else raw.
fn norm(name: &str, bytes: Vec<u8>, suspects: &mut BTreeSet<String>) -> Vec<u8> {
    if name.ends_with(".json") || name == "<stdout>" {
        if let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            mask(&mut v, suspects);
            return serde_json::to_vec(&v).unwrap();
        }
    }
    bytes
}

fn walk(dir: &Path, base: &Path, out: &mut BTreeMap<String, Vec<u8>>, suspects: &mut BTreeSet<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, base, out, suspects);
        } else {
            let rel = p.strip_prefix(base).unwrap().to_string_lossy().to_string();
            out.insert(rel.clone(), norm(&rel, std::fs::read(&p).unwrap(), suspects));
        }
    }
}

fn one(case: &str, fixture: &str, text: &str, args: &[&str], threads: &str) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let cwd = root().join(format!("{case}_{}_t{threads}", fixture.trim_end_matches(".obj")));
    let _ = std::fs::remove_dir_all(&cwd);
    std::fs::create_dir_all(cwd.join("out")).unwrap();
    std::fs::write(cwd.join(fixture), text).unwrap();
    let a: Vec<String> = args.iter().map(|s| s.replace("{in}", fixture)).collect();
    let o = Command::new("timeout")
        .args(["-s", "KILL", "300"])
        .arg(bin())
        .args(&a)
        .env("RAYON_NUM_THREADS", threads)
        .current_dir(&cwd)
        .output()
        .unwrap();
    let code = o.status.code().unwrap_or(-1);
    let stderr = String::from_utf8_lossy(&o.stderr).into_owned();
    let mut suspects = BTreeSet::new();
    let mut m = BTreeMap::new();
    walk(&cwd, &cwd, &mut m, &mut suspects);
    m.remove(fixture);
    m.insert("<stdout>".into(), norm("<stdout>", o.stdout, &mut suspects));
    let _ = std::fs::remove_dir_all(&cwd);
    if code != 0 {
        return Err(format!("{case} on {fixture} (t={threads}): exited {code}: {stderr}"));
    }
    if !suspects.is_empty() {
        return Err(format!("{case} on {fixture} (t={threads}): unknown timing/rss keys {suspects:?}"));
    }
    Ok(m)
}

fn sweep(only: Option<&str>) {
    let mut bad = Vec::new();
    let mut checked = 0usize;
    for (case, args) in cases() {
        if only.is_some_and(|o| o != case) {
            continue;
        }
        for (fx, text) in fixtures() {
            let first = match one(case, fx, &text, &args, THREADS[0]) {
                Ok(m) => m,
                Err(e) => {
                    bad.push(e);
                    continue;
                }
            };
            for &threads in &THREADS[1..] {
                let next = match one(case, fx, &text, &args, threads) {
                    Ok(m) => m,
                    Err(e) => {
                        bad.push(e);
                        continue;
                    }
                };
                for k in first.keys().chain(next.keys()) {
                    if first.get(k) != next.get(k) {
                        bad.push(format!("{case} on {fx}: t={} vs t={threads}: {k} differs", THREADS[0]));
                    }
                }
            }
            checked += first.len();
        }
    }
    assert!(bad.is_empty(), "non-deterministic or failing outputs ({checked} files compared): {bad:#?}");
}

#[test]
fn every_command_gives_the_same_bytes_in_three_processes() {
    sweep(None);
}

/// The mask must not hide a real difference: a changed allowlisted timing is masked, a changed non-volatile number is
/// kept, and an unknown `seconds` / `rss` key is flagged as suspect.
#[test]
fn the_normaliser_masks_timing_only() {
    let (mut sa, mut sb, mut sc, mut sd) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let a = norm("r.json", br#"{"seconds":1.5,"x":{"peak_rss_mb":3,"n":7},"t":[{"seconds_total":2}]}"#.to_vec(), &mut sa);
    let b = norm("r.json", br#"{"seconds":9.5,"x":{"peak_rss_mb":4,"n":7},"t":[{"seconds_total":3}]}"#.to_vec(), &mut sb);
    let c = norm("r.json", br#"{"seconds":1.5,"x":{"peak_rss_mb":3,"n":8},"t":[{"seconds_total":2}]}"#.to_vec(), &mut sc);
    let d = norm("r.json", br#"{"bogus_seconds":1,"rss_kb":2}"#.to_vec(), &mut sd);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert!(sa.is_empty() && sb.is_empty() && sc.is_empty());
    assert_eq!(d, br#"{"bogus_seconds":1,"rss_kb":2}"#.to_vec());
    assert!(sd.contains("bogus_seconds") && sd.contains("rss_kb"), "{sd:?}");
}
