//! FYM-FIX295: the stall recovery of `fymesher decimate` may not shrink a closed component below 80 % of the volume it
//! had when the recovery started; it refuses those collapses, reports what it did and, when nothing else is legal,
//! stops above the budget (exit 4).

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fix295").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A closed genus-16 perforated plate (780 faces): a 13 x 13 x 1 voxel slab with 4 x 4 square holes of 2 x 2 voxels.
/// Strict QEM stalls at 182 faces; below that the stall recovery runs.
fn plate_obj(p: &Path) {
    let solid: BTreeSet<[i32; 3]> =
        (0..13).flat_map(|x| (0..13).map(move |y| [x, y, 0])).filter(|c| c[0] % 3 == 0 || c[1] % 3 == 0).collect();
    // outward quads of a unit voxel, per neighbour direction
    let sides: [([i32; 3], [[i32; 3]; 4]); 6] = [
        ([1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]),
        ([-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]),
        ([0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]),
        ([0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]),
        ([0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
        ([0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
    ];
    let mut ids: BTreeMap<[i32; 3], usize> = BTreeMap::new();
    let (mut verts, mut faces) = (String::new(), String::new());
    for c in &solid {
        for (d, quad) in &sides {
            if solid.contains(&[c[0] + d[0], c[1] + d[1], c[2] + d[2]]) {
                continue;
            }
            let q = quad.map(|o| {
                let v = [c[0] + o[0], c[1] + o[1], c[2] + o[2]];
                let next = ids.len() + 1;
                *ids.entry(v).or_insert_with(|| {
                    verts += &format!("v {} {} {}\n", v[0], v[1], v[2]);
                    next
                })
            });
            faces += &format!("f {} {} {}\nf {} {} {}\n", q[0], q[1], q[2], q[0], q[2], q[3]);
        }
    }
    std::fs::write(p, verts + &faces).unwrap();
}

/// Signed volume of an OBJ with triangle faces.
fn volume(p: &Path) -> f64 {
    let t = std::fs::read_to_string(p).unwrap();
    let mut v: Vec<[f64; 3]> = Vec::new();
    let mut six = 0.0;
    for l in t.lines() {
        let mut w = l.split_whitespace();
        match w.next() {
            Some("v") => {
                let x: Vec<f64> = w.take(3).map(|s| s.parse().unwrap()).collect();
                v.push([x[0], x[1], x[2]]);
            }
            Some("f") => {
                let i: Vec<usize> = w.map(|s| s.split('/').next().unwrap().parse::<usize>().unwrap() - 1).collect();
                assert_eq!(i.len(), 3, "triangles only: {l}");
                let (a, b, c) = (v[i[0]], v[i[1]], v[i[2]]);
                six += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
            }
            _ => {}
        }
    }
    six / 6.0
}

fn decimate(input: &Path, out: &Path, target: usize, extra: &[&str]) -> (Output, Value) {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .arg("decimate")
        .arg(input)
        .arg("-o")
        .arg(out)
        // FYM-FIX319: the recovery's own limit is under test: the whole-input bound off
        .args(["--target-faces", &target.to_string(), "--allow-volume-loss"])
        .args(extra)
        .output()
        .unwrap();
    let j = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {}", String::from_utf8_lossy(&o.stderr)));
    (o, j)
}

#[test]
fn fix295_recovery_keeps_the_volume_of_a_high_genus_part() {
    let d = dir("keep");
    let input = d.join("plate.obj");
    plate_obj(&input);
    // the recovery starts from the strict floor (stall recovery off)
    let floor = d.join("floor.obj");
    decimate(&input, &floor, 4, &["--stall-recovery", "off"]);
    let start = volume(&floor);
    for target in [109, 72, 36] {
        let out = d.join(format!("out{target}.obj"));
        let (o, j) = decimate(&input, &out, target, &[]);
        let ratio = volume(&out) / start;
        // 1e-9: the tool sums about a part-local origin, this test about (0,0,0)
        assert!(ratio >= 0.80 - 1e-9, "target {target}: exit {:?}, volume / recovery start = {ratio:.3}", o.status.code());
        let r = &j["stats"]["recovery"];
        assert!(r["collapses"].as_u64().unwrap() > 0, "{j}");
        assert!(r["refused_volume_drift"].as_u64().unwrap() > 0, "{j}");
        assert_eq!(r["min_volume_ratio"], 0.8, "{j}");
    }
}

#[test]
fn fix295_every_collapse_refused_is_an_honest_budget_miss() {
    let d = dir("miss");
    let input = d.join("plate.obj");
    plate_obj(&input);
    let out = d.join("out.obj");
    let (o, j) = decimate(&input, &out, 4, &[]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(4), "{err}");
    assert_eq!(j["budget_missed"], true, "{j}");
    assert!(j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap().contains("stall recovery refused"), "{j}");
    assert!(err.contains("note: stall recovery: target_faces 4 not reached"), "{err}");
    assert!(volume(&out) > 0.5 * volume(&input));
}

#[test]
fn fix295_no_recovery_field_when_strict_qem_reaches_the_budget() {
    let d = dir("inbudget");
    let input = d.join("plate.obj");
    plate_obj(&input);
    let (on, off) = (d.join("on.obj"), d.join("off.obj"));
    let (_, j) = decimate(&input, &on, 182, &[]);
    decimate(&input, &off, 182, &["--stall-recovery", "off"]);
    assert!(j["stats"].get("recovery").is_none(), "{j}");
    assert_eq!(std::fs::read(&on).unwrap(), std::fs::read(&off).unwrap());
}

#[test]
fn fix295_thread_count_does_not_change_the_bytes() {
    let d = dir("threads");
    let input = d.join("plate.obj");
    plate_obj(&input);
    let run = |n: &str| {
        let out = d.join(format!("t{n}.obj"));
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .env("RAYON_NUM_THREADS", n)
            .arg("decimate")
            .arg(&input)
            .arg("-o")
            .arg(&out)
            .args(["--target-faces", "36", "--allow-volume-loss"])
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(0));
        std::fs::read(out).unwrap()
    };
    assert_eq!(run("1"), run("16"));
}

const DRIFT_WHY: &str = "stall recovery refused collapses that take a component below 80 % of its volume";

/// The `--weights` / `--controls` branch of `decimate` reports the volume limit like the plain branch.
#[test]
fn fix295_weights_and_controls_report_the_refusals() {
    let d = dir("side");
    let input = d.join("plate.obj");
    plate_obj(&input);
    let n = std::fs::read_to_string(&input).unwrap().lines().filter(|l| l.starts_with("f ")).count();
    let weights = d.join("weights.json");
    std::fs::write(&weights, serde_json::json!({"face_weights": vec![1.0; n]}).to_string()).unwrap();
    let controls = d.join("controls.json");
    std::fs::write(&controls, r#"{"version":1}"#).unwrap();
    for (flag, side) in [("--weights", &weights), ("--controls", &controls)] {
        let out = d.join(format!("out{flag}.obj"));
        let (o, j) = decimate(&input, &out, 4, &[flag, side.to_str().unwrap()]);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(4), "{flag}: {err}");
        assert!(j["stats"]["recovery"]["refused_volume_drift"].as_u64().unwrap() > 0, "{flag}: {j}");
        assert!(err.contains("note: stall recovery: target_faces 4 not reached"), "{flag}: {err}");
        let why = j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap();
        assert!(why.contains(DRIFT_WHY), "{flag}: {why}");
    }
}

/// `decimate.qem_multipart` (one part and several) sums the recovery report over its parts; `run` names the limit.
#[test]
fn fix295_multipart_reports_the_refusals() {
    let d = dir("multipart");
    let one = d.join("plate.obj");
    plate_obj(&one);
    // two disjoint plates: the second is the first moved by 20 in x
    let text = std::fs::read_to_string(&one).unwrap();
    let nv = text.lines().filter(|l| l.starts_with("v ")).count();
    let mut second = String::new();
    for l in text.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        if w[0] == "v" {
            second += &format!("v {} {} {}\n", w[1].parse::<i32>().unwrap() + 20, w[2], w[3]);
        } else {
            let i: Vec<String> = w[1..].iter().map(|s| (s.parse::<usize>().unwrap() + nv).to_string()).collect();
            second += &format!("f {}\n", i.join(" "));
        }
    }
    let two = d.join("two.obj");
    std::fs::write(&two, format!("{text}{second}")).unwrap();

    let run = |input: &Path, out: &str, budget: usize| -> (Output, Value, Value) {
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .args(["run", "builtin:game-multipart"])
            .arg(input)
            .arg("-o")
            .arg(d.join(out))
            .args(["--set", &format!("budget.tris={budget}")])
            .output()
            .unwrap();
        let j: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {}", String::from_utf8_lossy(&o.stderr)));
        let rep = j["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["report"]["detail"]["report"].clone())
            .find(|r| r.get("components_stalled_final").is_some())
            .unwrap_or_else(|| panic!("no multipart report: {j}"));
        (o, j, rep)
    };
    let sum = |v: &Value| v.as_object().unwrap().values().map(|x| x.as_u64().unwrap()).sum::<u64>();
    for (parts, input, budget) in [(1, &one, 4), (2, &two, 12)] {
        let (o, j, rep) = run(input, &format!("out{parts}.glb"), budget);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(4), "{parts} part(s): {err}");
        assert_eq!(rep["components_in"], parts, "{rep}");
        // no refusal vanishes: every refused attempt is named by one of the three counters
        let drift = rep["recovery"]["refused_volume_drift"].as_u64().unwrap_or(0);
        assert!(drift > 0, "{rep}");
        assert_eq!(rep["refused"].as_u64().unwrap(), sum(&rep["refusals"]) + sum(&rep["recovery_refusals"]) + drift, "{rep}");
        assert!(rep["recovery"]["collapses"].as_u64().unwrap() > 0, "{rep}");
        assert_eq!(rep["recovery"]["min_volume_ratio"], 0.8, "{rep}");
        assert!(err.contains(&format!("note: stall recovery: target_faces {budget} not reached")), "{err}");
        let why = j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap();
        assert!(why.contains(DRIFT_WHY), "{why}");
    }
    // strict QEM reaches the budget: no recovery, no field, no note
    let (o, _, rep) = run(&one, "inbudget.glb", 400);
    assert!(rep.get("recovery").is_none(), "{rep}");
    assert!(!String::from_utf8_lossy(&o.stderr).contains("note: stall recovery"));
}

/// gso-squirrel (closed, genus 98; bench cache, skipped when absent): at 1100 faces one recovery collapse used to take
/// the volume from 0.567 to 0.339 of the input. The recovery starts at 0.571 (strict QEM's own loss).
#[test]
#[ignore = "needs external bench cache (~/.cache/fymesher-bench/raw/gso-squirrel/model.obj)"]
fn fix295_gso_squirrel_recovery_keeps_its_volume() {
    let home = std::env::var("HOME").expect("HOME must be set for external bench cache test");
    let input = PathBuf::from(home).join(".cache/fymesher-bench/raw/gso-squirrel/model.obj");
    assert!(input.is_file(), "external bench asset {} is missing", input.display());
    let d = dir("squirrel");
    let floor = d.join("floor.obj");
    decimate(&input, &floor, 1162, &["--stall-recovery", "off"]);
    let start = volume(&floor);
    for target in [1100, 674] {
        let out = d.join(format!("out{target}.obj"));
        let (o, j) = decimate(&input, &out, target, &[]);
        let ratio = volume(&out) / start;
        assert!(ratio >= 0.80, "target {target}: exit {:?}, volume / recovery start = {ratio:.3}", o.status.code());
        assert!(j["stats"]["recovery"]["refused_volume_drift"].as_u64().unwrap() > 0, "{j}");
    }
}
