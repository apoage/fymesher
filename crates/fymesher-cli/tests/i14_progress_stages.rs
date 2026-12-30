//! FYM-I14: the P1 progress + cancel protocol over the stages four later lanes added: P3's pre-pass
//! (`decimate --prepass`), C1's closing rounds (`clean` param `close: outer`), H1v's pierce-revert pass of the
//! fairing (`clean` param `fill: fair`), DG1's `diagnose` stages and I13's parallel quad scale ladder.
//!
//! - cancel table: the debug-only hook `FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE=<stage>` requests the cancel at the first
//!   tick made inside that stage, so a stage that does not tick never fires (the run then ends 0 and the row fails).
//!   Each row must exit 130 from a checkpoint (not the watchdog) in that stage within the P1 bound (1.5 s), leave no
//!   new output and no temp file, and keep a pre-existing output byte-identical;
//! - output-path rules of P1v on the new writers: `diagnose --json / --mark` and `decimate --prepass` refuse a
//!   symlink output and an output equal to the input (exit 2, nothing touched).

#![cfg(all(unix, debug_assertions))]

use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::TriMesh;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_i14_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_fymesher")
}

fn events(p: &Path) -> Vec<Value> {
    std::fs::read_to_string(p).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

fn append(a: &mut TriMesh, b: &TriMesh) {
    let off = a.n_verts() as u32;
    a.positions.extend_from_slice(&b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

/// C1's `through_body` fixture: a unit cube without its top face and a closed pillar through the hole.
fn pillar_fixture() -> TriMesh {
    let mut m = cube();
    m.triangles.retain(|t| !(t[0] == 4 && (t[1] == 5 || t[1] == 6)));
    let p = cube();
    let pillar = TriMesh::new(
        p.positions.iter().map(|q| [q[0] * 0.1 + 0.013, q[1] * 0.1 + 0.021, q[2] * 1.6]).collect(),
        p.triangles.clone(),
    );
    append(&mut m, &pillar);
    m
}

/// An icosphere (1,280 faces) with its cap (face centroid z > 0.75) cut off: one hole the seal fills.
fn capped_sphere() -> TriMesh {
    let s = icosphere(1.0, 3);
    let cz = |t: &[u32; 3]| (s.positions[t[0] as usize][2] + s.positions[t[1] as usize][2] + s.positions[t[2] as usize][2]) / 3.0;
    let mut m = TriMesh::new(s.positions.clone(), s.triangles.iter().copied().filter(|t| cz(t) <= 0.75).collect());
    m.remove_unreferenced();
    m
}

struct Row {
    stage: &'static str,
    /// arguments after the binary; `{in}` / `{out}` / `{out2}` are replaced
    args: &'static [&'static str],
    mesh: fn() -> TriMesh,
    /// the new outputs (relative to the row dir) that must not exist after the cancel
    outs: &'static [&'static str],
}

fn ico5() -> TriMesh {
    icosphere(1.0, 5) // 20,480 faces
}

fn ico2() -> TriMesh {
    icosphere(1.0, 2) // 320 faces
}

const ROWS: &[Row] = &[
    Row {
        stage: "prepass",
        args: &["decimate", "{in}", "-o", "{out}", "--target-faces", "500", "--prepass", "on", "--prepass-faces", "4000"],
        mesh: ico5,
        outs: &["out.obj"],
    },
    Row {
        stage: "prepass",
        args: &["voxel", "{in}", "-o", "{out}", "--faces", "500", "--prepass", "on", "--prepass-faces", "4000"],
        mesh: ico5,
        outs: &["out.obj"],
    },
    Row {
        stage: "prepass",
        args: &["clean", "{in}", "-o", "{out}", "--report", "{out2}", "--prepass", "on", "--prepass-faces", "4000"],
        mesh: ico5,
        outs: &["out.obj", "out2.json"],
    },
    Row {
        stage: "prepass",
        args: &["visibility", "{in}", "--dirs", "16", "--scores", "{out2}", "--glb", "{glb}", "-o", "{out}", "--prepass", "on", "--prepass-faces", "4000"],
        mesh: ico5,
        outs: &["out2.json", "mark.glb", "out.obj"],
    },
    Row {
        stage: "prepass",
        args: &["quad", "{in}", "--out", "{qdir}", "--budgets", "500", "--prepass", "on", "--prepass-faces", "4000"],
        mesh: ico5,
        outs: &["qdir"],
    },
    Row {
        stage: "prepass",
        args: &["run", "builtin:decimate", "{in}", "-o", "{qdir}", "--set", "decimate.target_faces=500", "--prepass", "on", "--prepass-faces", "4000"],
        mesh: ico5,
        outs: &["qdir"],
    },
    Row {
        stage: "clean.close",
        args: &["clean", "{in}", "-o", "{out}", "--report", "{out2}", "--params",
            r#"{"close":"outer","min_escapes":0,"strip":false,"strip_after_seal":false,"seal_max_edges":3,"passes":1}"#],
        mesh: pillar_fixture,
        outs: &["out.obj", "out2.json"],
    },
    Row {
        stage: "fill.pierce_revert",
        args: &["clean", "{in}", "-o", "{out}", "--params", r#"{"fill":"fair","min_escapes":0,"strip":false}"#],
        mesh: capped_sphere,
        outs: &["out.obj"],
    },
    // FYM-LOD351: the second ray map runs under its own name
    Row {
        stage: "clean.visibility_k2",
        args: &["clean", "{in}", "-o", "{out}"],
        mesh: ico5,
        outs: &["out.obj"],
    },
    Row {
        stage: "diagnose",
        args: &["diagnose", "{in}", "--json", "{out2}", "--mark", "{glb}"],
        mesh: pillar_fixture,
        outs: &["out2.json", "mark.glb"],
    },
    Row {
        stage: "integer",
        args: &["quad", "{in}", "--out", "{qdir}", "--budgets", "300"],
        mesh: ico5,
        outs: &["qdir"],
    },
    Row {
        stage: "bake.bvh",
        args: &["bake", "--high", "{in}", "--low", "{in2}", "-o", "{qdir}", "--auto-unwrap", "--size", "64", "--tile-size", "32", "--maps", "normal,height", "--no-glb", "--backend", "cpu"],
        mesh: ico2,
        outs: &["qdir"],
    },
    Row {
        stage: "bake.cage",
        args: &["bake", "--high", "{in}", "--low", "{in2}", "-o", "{qdir}", "--auto-unwrap", "--size", "64", "--tile-size", "32", "--maps", "normal,height", "--no-glb", "--backend", "cpu"],
        mesh: ico2,
        outs: &["qdir"],
    },
    Row {
        stage: "bake.tiles",
        args: &["bake", "--high", "{in}", "--low", "{in2}", "-o", "{qdir}", "--auto-unwrap", "--size", "64", "--tile-size", "32", "--maps", "normal,height", "--no-glb", "--backend", "cpu"],
        mesh: ico2,
        outs: &["qdir"],
    },
    Row {
        stage: "bake.write",
        args: &["bake", "--high", "{in}", "--low", "{in2}", "-o", "{qdir}", "--auto-unwrap", "--size", "64", "--tile-size", "32", "--maps", "normal,height", "--no-glb", "--backend", "cpu"],
        mesh: ico2,
        outs: &["qdir"],
    },
];

fn row_args(r: &Row, d: &Path, inp: &Path) -> Vec<std::ffi::OsString> {
    r.args
        .iter()
        .map(|a| match *a {
            "{in}" => inp.as_os_str().to_owned(),
            // FYM-BK6: bake refuses --high and --low naming one file, so these rows bake against a copy
            "{in2}" => {
                let c = d.join(format!("in2.{}", inp.extension().and_then(|e| e.to_str()).unwrap_or("obj")));
                if !c.exists() {
                    std::fs::copy(inp, &c).unwrap();
                }
                c.into_os_string()
            }
            "{out}" => d.join("out.obj").into_os_string(),
            "{out2}" => d.join("out2.json").into_os_string(),
            "{glb}" => d.join("mark.glb").into_os_string(),
            "{qdir}" => d.join("qdir").into_os_string(),
            s => s.into(),
        })
        .collect()
}

/// Run one row with the cancel hook; returns (exit code, wall time, events).
fn run_cancel(r: &Row, d: &Path, inp: &Path) -> (Option<i32>, Duration, Vec<Value>, String) {
    let tmp = d.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let ev = d.join("events.jsonl");
    let t0 = Instant::now();
    let mut child = Command::new(bin())
        .args(row_args(r, d, inp))
        .arg("--progress")
        .arg(&ev)
        .env("FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE", r.stage)
        .env("TMPDIR", &tmp)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let code = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st.code();
        }
        if t0.elapsed() > Duration::from_secs(600) {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let mut err = String::new();
    if let Some(mut e) = child.stderr.take() {
        use std::io::Read;
        let _ = e.read_to_string(&mut err);
    }
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0, "{}: temp files left in TMPDIR", r.stage);
    (code, t0.elapsed(), events(&ev), err)
}

#[test]
fn i14_cancel_inside_each_new_stage_exits_130_at_its_own_checkpoint() {
    // every row runs; the failures are collected so one run shows the verdict of each stage
    let mut report = Vec::new();
    let mut failed = Vec::new();
    for (ri, r) in ROWS.iter().enumerate() {
        let label = format!("{}[{}]", r.stage, r.args[0]);
        let d = dir(&format!("cancel_{ri}_{}", r.stage.replace('.', "_")));
        let inp = d.join("in.obj");
        fymesher_core::io::save(&inp, &(r.mesh)()).unwrap();
        let (code, wall, evs, err) = run_cancel(r, &d, &inp);
        let check = || -> Result<u64, String> {
            if code != Some(130) {
                return Err(format!("exit {code:?}, expected 130 (a stage without ticks never fires the hook); stderr tail: {}",
                    err.lines().rev().take(3).collect::<Vec<_>>().join(" | ")));
            }
            let last = evs.last().ok_or("no events")?;
            for (k, want) in [("event", Value::from("error")), ("reason", "cancelled".into()), ("exit_code", 130.into()),
                ("via", "checkpoint".into()), ("stage", r.stage.into())] {
                if last[k] != want {
                    return Err(format!("{k} = {}, expected {want}: {last}", last[k]));
                }
            }
            let lat = last["latency_ms"].as_u64().ok_or("no latency_ms")?;
            if lat > 1500 {
                return Err(format!("cancel latency {lat} ms > 1.5 s"));
            }
            for o in r.outs {
                if d.join(o).exists() {
                    return Err(format!("partial output left: {o}"));
                }
            }
            Ok(lat)
        };
        match check() {
            Ok(lat) => report.push(format!("{label}: ok, latency {lat} ms, wall {:.2} s", wall.as_secs_f64())),
            Err(e) => failed.push(format!("{label}: {e}")),
        }
        let _ = std::fs::remove_dir_all(&d);
    }
    eprintln!("{}", report.join("\n"));
    assert!(failed.is_empty(), "stages failing the cancel protocol:\n{}", failed.join("\n"));
}

/// A pre-existing output stays byte-identical when the run is cancelled in a new stage (`diagnose --json`,
/// `decimate --prepass -o`).
#[test]
fn i14_cancel_keeps_preexisting_outputs_of_the_new_writers() {
    let diag_row = ROWS.iter().find(|r| r.stage == "diagnose").unwrap();
    for (i, r) in [&ROWS[0], diag_row].into_iter().enumerate() {
        let d = dir(&format!("pre_{i}"));
        let inp = d.join("in.obj");
        fymesher_core::io::save(&inp, &(r.mesh)()).unwrap();
        let pre = if r.stage == "diagnose" { d.join("out2.json") } else { d.join("out.obj") };
        std::fs::write(&pre, b"pre-existing bytes\n").unwrap();
        let (code, _, evs, err) = run_cancel(r, &d, &inp);
        assert_eq!(code, Some(130), "{}: {err}", r.stage);
        assert_eq!(evs.last().unwrap()["via"], "checkpoint");
        assert_eq!(std::fs::read(&pre).unwrap(), b"pre-existing bytes\n", "{}: pre-existing output changed", r.stage);
        let left: Vec<_> = std::fs::read_dir(&d)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".fymesher-tmp"))
            .collect();
        assert!(left.is_empty(), "{}: atomic-write temps left: {left:?}", r.stage);
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn i14_new_writers_refuse_symlink_outputs_and_output_equal_to_input() {
    let d = dir("paths");
    let obj = d.join("in.obj");
    let glb = d.join("in.glb");
    fymesher_core::io::save(&obj, &pillar_fixture()).unwrap();
    fymesher_core::io::save(&glb, &pillar_fixture()).unwrap();
    let target = d.join("target.bin");
    std::fs::write(&target, b"target bytes").unwrap();
    let link_json = d.join("link.json");
    let link_glb = d.join("link.glb");
    let link_obj = d.join("link.obj");
    let dangling = d.join("dangling.glb");
    std::os::unix::fs::symlink(&target, &link_json).unwrap();
    std::os::unix::fs::symlink(&target, &link_glb).unwrap();
    std::os::unix::fs::symlink(&target, &link_obj).unwrap();
    std::os::unix::fs::symlink(d.join("nowhere.glb"), &dangling).unwrap();
    let obj_bytes = std::fs::read(&obj).unwrap();
    let glb_bytes = std::fs::read(&glb).unwrap();
    let p = |x: &PathBuf| x.as_os_str().to_owned();
    // FYM-BK6: bake refuses --high and --low naming one file, so --low is a copy
    let low = d.join("bake_low.obj");
    std::fs::copy(&obj, &low).unwrap();
    let cases: Vec<(&str, Vec<std::ffi::OsString>)> = vec![
        ("diagnose --json symlink", vec!["diagnose".into(), p(&obj), "--json".into(), p(&link_json)]),
        ("diagnose --mark symlink", vec!["diagnose".into(), p(&obj), "--mark".into(), p(&link_glb)]),
        ("diagnose --mark dangling symlink", vec!["diagnose".into(), p(&obj), "--mark".into(), p(&dangling)]),
        ("diagnose --json = input", vec!["diagnose".into(), p(&obj), "--json".into(), p(&obj)]),
        ("diagnose --mark = input", vec!["diagnose".into(), p(&glb), "--mark".into(), p(&glb)]),
        ("decimate --prepass -o symlink", vec!["decimate".into(), p(&obj), "-o".into(), p(&link_obj),
            "--target-faces".into(), "10".into(), "--prepass".into(), "on".into(), "--prepass-faces".into(), "20".into()]),
        ("decimate --prepass -o = input", vec!["decimate".into(), p(&obj), "-o".into(), p(&obj),
            "--target-faces".into(), "10".into(), "--prepass".into(), "on".into(), "--prepass-faces".into(), "20".into()]),
        ("bake -o symlink", vec!["bake".into(), "--high".into(), p(&obj), "--low".into(), p(&low), "-o".into(), p(&link_obj), "--auto-unwrap".into(), "--size".into(), "32".into(), "--backend".into(), "cpu".into()]),
        ("bake -o = input", vec!["bake".into(), "--high".into(), p(&obj), "--low".into(), p(&low), "-o".into(), p(&obj), "--auto-unwrap".into(), "--size".into(), "32".into(), "--backend".into(), "cpu".into()]),
    ];
    for (name, args) in cases {
        let o = Command::new(bin()).args(&args).env_remove("FYMESHER_PROGRESS").output().unwrap();
        assert_eq!(o.status.code(), Some(2), "{name}: {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(std::fs::read(&target).unwrap(), b"target bytes", "{name}: symlink target changed");
        assert_eq!(std::fs::read(&obj).unwrap(), obj_bytes, "{name}: input changed");
        assert_eq!(std::fs::read(&glb).unwrap(), glb_bytes, "{name}: input changed");
        assert!(std::fs::symlink_metadata(&dangling).unwrap().file_type().is_symlink(), "{name}");
        assert!(!d.join("nowhere.glb").exists(), "{name}: dangling symlink followed");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// `diagnose` takes the global `--progress`: a stream with the diagnose plan that ends with `done`.
#[test]
fn i14_diagnose_streams_progress() {
    let d = dir("diag_stream");
    let inp = d.join("in.obj");
    fymesher_core::io::save(&inp, &pillar_fixture()).unwrap();
    let ev = d.join("ev.jsonl");
    let o = Command::new(bin()).arg("diagnose").arg(&inp).arg("--json").arg(d.join("r.json")).arg("--progress").arg(&ev).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let evs = events(&ev);
    assert_eq!(evs.first().unwrap()["event"], "start");
    // (the `diagnose` stage's own events may fall into the 10 / s rate limit on a small input: the plan must still
    // count it, so stage_count is the diagnose plan's 3)
    assert_eq!(evs.first().unwrap()["stage_count"], 3, "{}", evs[0]);
    let last = evs.last().unwrap();
    assert_eq!(last["event"], "done", "{last}");
    assert_eq!(last["exit_code"], 0);
    for w in evs.windows(2) {
        assert!(w[0]["overall"].as_f64().unwrap() <= w[1]["overall"].as_f64().unwrap(), "{} -> {}", w[0], w[1]);
    }
    assert!(d.join("r.json").is_file());
    let _ = std::fs::remove_dir_all(&d);
}

/// FYM-LOD351: a clean stage is named when it STARTS. The first ray map is not reported as `clean.scene` (the BVH
/// build, which has no ticks), and while clean runs no share of the run or time left is claimed: the number of passes,
/// the seal and the closing rounds are not known in advance.
#[test]
fn lod351_clean_progress_names_the_running_stage_and_claims_no_eta() {
    let d = dir("lod351");
    let inp = d.join("in.obj");
    fymesher_core::io::save(&inp, &icosphere(1.0, 6)).unwrap(); // 81,920 faces
    let ev = d.join("events.jsonl");
    let run = |hook: &str| {
        Command::new(bin())
            .arg("clean")
            .arg(&inp)
            .arg("-o")
            .arg(d.join("out.obj"))
            .arg("--progress")
            .arg(&ev)
            .env("FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE", hook)
            .output()
            .unwrap()
    };
    let o = run("clean.scene");
    assert_eq!(o.status.code(), Some(0), "rays are still reported as clean.scene: {}", String::from_utf8_lossy(&o.stderr));
    let evs = events(&ev);
    let inside: Vec<&Value> = evs.iter().filter(|e| e["stage"].as_str().is_some_and(|s| s.starts_with("clean"))).collect();
    assert!(!inside.is_empty(), "{evs:?}");
    for e in inside {
        assert!(e["eta_s"].is_null() && e["detail"]["eta_unknown"] == true, "{e}");
        assert!(e["overall"].as_f64().unwrap() <= 0.07, "{e}");
    }
    assert_eq!(evs.last().unwrap()["overall"], 1.0);
    let _ = std::fs::remove_dir_all(&d);
}
