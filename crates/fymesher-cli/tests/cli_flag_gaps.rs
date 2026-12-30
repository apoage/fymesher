//! FYM-T36 + FYM-T36v: CLI flags and builtin recipes the GLM-F1 sweep found without a behaviour test.
//! Every test is a new behaviour or rejection check; synthetic meshes are written by the test; no wall-clock asserts.
//! Rejection contract (as in the other suites): exit 2, exactly one `fymesher:` stderr line naming the problem, and
//! no output file left behind.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;
use serde_json::Value;

const CUBE_OBJ: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("flag_gaps_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn write(d: &Path, name: &str, body: &str) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, body).unwrap();
    p
}

fn write_mesh(d: &Path, name: &str, m: &TriMesh) -> PathBuf {
    let mut body = String::new();
    for p in &m.positions {
        body += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for t in &m.triangles {
        body += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    write(d, name, &body)
}

fn ok_json(o: &Output) -> Value {
    assert!(o.status.success(), "failed: {}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {}", String::from_utf8_lossy(&o.stdout)))
}

/// exit 2, one `fymesher:` line containing `needle`, no panic.
fn rejects(o: &Output, needle: &str) {
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "expected exit 2; stderr={err:?}");
    assert!(!err.contains("panicked") && !err.contains("internal error"), "panic: {err}");
    assert!(err.contains(needle), "stderr lacks {needle:?}: {err}");
    assert_eq!(err.lines().filter(|l| l.starts_with("fymesher:")).count(), 1, "one fymesher: line: {err}");
}

fn run_json(o: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(o.join("run.json")).unwrap()).unwrap()
}

/// Closed N-sided prism with `rings` height segments and radius profile `radii` (len = rings + 1).
fn profiled_cylinder(n: usize, radii: &[(f64, f64)]) -> TriMesh {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let nr = radii.len();
    for &(z, r) in radii {
        for i in 0..n {
            let a = std::f64::consts::TAU * (i as f64) / (n as f64);
            pos.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let bot_c = pos.len() as u32;
    pos.push([0.0, 0.0, radii[0].0]);
    let top_c = pos.len() as u32;
    pos.push([0.0, 0.0, radii[nr - 1].0]);
    for r in 0..nr - 1 {
        let base0 = (r * n) as u32;
        let base1 = ((r + 1) * n) as u32;
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, b, c, d) = (base0 + i as u32, base0 + j as u32, base1 + j as u32, base1 + i as u32);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    let top_base = ((nr - 1) * n) as u32;
    for i in 0..n {
        let j = (i + 1) % n;
        tris.push([bot_c, j as u32, i as u32]);
        tris.push([top_c, top_base + i as u32, top_base + j as u32]);
    }
    TriMesh::new(pos, tris)
}

/// Subdivided closed unit cube: each of the 6 faces is a `k x k` grid of quads (2 tris each).
fn subdivided_cube(k: usize) -> TriMesh {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut map = std::collections::HashMap::<(i32, i32, i32), u32>::new();
    let mut vid = |x: i32, y: i32, z: i32| -> u32 {
        *map.entry((x, y, z)).or_insert_with(|| {
            let id = pos.len() as u32;
            pos.push([x as f64 / k as f64, y as f64 / k as f64, z as f64 / k as f64]);
            id
        })
    };
    let ki = k as i32;
    // 6 faces with outward CCW winding
    let mut add_face = |f: &dyn Fn(i32, i32) -> (i32, i32, i32)| {
        for j in 0..ki {
            for i in 0..ki {
                let p00 = f(i, j);
                let p10 = f(i + 1, j);
                let p11 = f(i + 1, j + 1);
                let p01 = f(i, j + 1);
                let (a, b, c, d) = (vid(p00.0, p00.1, p00.2), vid(p10.0, p10.1, p10.2), vid(p11.0, p11.1, p11.2), vid(p01.0, p01.1, p01.2));
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
    };
    add_face(&|i, j| (i, j, ki)); // +z
    add_face(&|i, j| (i, ki - j, 0)); // -z
    add_face(&|i, j| (ki, i, j)); // +x
    add_face(&|i, j| (0, ki - i, j)); // -x
    add_face(&|i, j| (ki - i, ki, j)); // +y
    add_face(&|i, j| (i, 0, j)); // -y
    TriMesh::new(pos, tris)
}

// ---------------------------------------------------------------- B1-B5, A20: bogus values + behaviour

#[test]
fn b1_remesh_bogus_mode_rejected_and_mode_switches_output() {
    let d = test_dir("b1");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let out = d.join("o.obj");
    let o = run(&["remesh", s(&cube), "-o", s(&out), "--target-faces", "50", "--mode", "nope"]);
    rejects(&o, "mode nope: tri | quad | quad-dominant");
    assert!(!out.exists());

    // behaviour side: --mode tri writes a single triangle mesh file; --mode quad-dominant writes a quad LOD directory
    let j_tri = ok_json(&run(&["remesh", s(&cube), "-o", s(&out), "--target-faces", "50", "--mode", "tri"]));
    assert!(out.is_file());
    assert!(j_tri.get("lods").is_none(), "tri output must not carry quad lods: {j_tri}");
    let m_tri = fymesher_core::io::load(&out).unwrap_or_else(|e| panic!("failed to reload {}: {e}", out.display()));
    assert!(m_tri.n_faces() > 0 && m_tri.n_faces() == j_tri["topology"]["faces"].as_u64().unwrap() as usize);
    assert!(fymesher_core::watertight::topo_summary(&m_tri).watertight, "cube tri remesh must remain closed");

    let ico = write_mesh(&d, "ico.obj", &icosphere(1.0, 2));
    let qdir = d.join("qdir");
    let j_qd = ok_json(&run(&["remesh", s(&ico), "-o", s(&qdir), "--target-faces", "96", "--mode", "quad-dominant"]));
    assert_eq!(j_qd["mode"], "quad-dominant");
    assert!(j_qd["lods"].as_array().is_some_and(|a| a.len() == 1), "{j_qd}");
    assert!(qdir.join("quad_report.json").is_file());
    let qobj = qdir.join("lod0_quads_v01.obj");
    assert!(qobj.is_file());
    let m_qd = fymesher_core::io::load(&qobj).unwrap_or_else(|e| panic!("failed to reload {}: {e}", qobj.display()));
    assert!(m_qd.n_faces() > 0 && fymesher_core::watertight::topo_summary(&m_qd).watertight, "quad-dominant output must be non-empty and closed");
}

#[test]
fn b2_features_bogus_mode_rejected_and_modes_differ() {
    let d = test_dir("b2");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let dump = d.join("f.json");
    let o = run(&["features", s(&cube), "--mode", "nope", "--dump", s(&dump)]);
    rejects(&o, "mode nope: dihedral | voting");
    assert!(!dump.exists());

    // behaviour: dihedral vs voting actually invoke different detectors on the same mesh
    let j_dih = ok_json(&run(&["features", s(&cube), "--mode", "dihedral", "--dump", s(&dump)]));
    assert_eq!(j_dih["mode"], "dihedral");
    let dumped: Value = serde_json::from_slice(&std::fs::read(&dump).unwrap()).unwrap();
    assert_eq!(dumped["mode"], "dihedral");
    assert_eq!(dumped["edges"].as_array().unwrap().len(), 12, "dihedral keeps exactly the 12 box edges");

    // A 12x12 plate bent across two gentle 25-deg steps (total 50-deg rounded crease): every interior edge has
    // dihedral <= 25 deg (< 35 deg), so --mode dihedral finds only boundary edges while --mode voting integrates
    // across 2 rings (50 deg > 35 deg) and detects interior crease edges as well.
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let n = 12usize;
    let t1 = 25.0f64.to_radians().tan();
    let t2 = 50.0f64.to_radians().tan();
    for j in 0..=n {
        for i in 0..=n {
            let z = if i <= 5 {
                0.0
            } else if i == 6 {
                t1
            } else {
                t1 + (i - 6) as f64 * t2
            };
            pos.push([i as f64, j as f64, z]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    for j in 0..n {
        for i in 0..n {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let bent = write_mesh(&d, "bent.obj", &TriMesh::new(pos, tris));
    let dump_d = d.join("bent_d.json");
    let dump_v = d.join("bent_v.json");
    let jd = ok_json(&run(&["features", s(&bent), "--mode", "dihedral", "--angle", "35", "--dump", s(&dump_d)]));
    let jv = ok_json(&run(&["features", s(&bent), "--mode", "voting", "--angle", "35", "--dump", s(&dump_v)]));
    assert_eq!(jd["mode"], "dihedral");
    assert_eq!(jv["mode"], "voting");
    let ed: Value = serde_json::from_slice(&std::fs::read(&dump_d).unwrap()).unwrap();
    let ev: Value = serde_json::from_slice(&std::fs::read(&dump_v).unwrap()).unwrap();
    assert_eq!(ed["edges"].as_array().unwrap().len(), 4 * n, "dihedral sees only the 4*n boundary edges");
    assert_ne!(ed["edges"], ev["edges"], "voting mode must detect the rounded crease that dihedral misses");
}

#[test]
fn b3_quad_bogus_backend_rejected_and_backend_selects_route() {
    let d = test_dir("b3");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let out = d.join("q");
    let o = run(&["quad", s(&cube), "--out", s(&out), "--budgets", "100", "--backend", "nope"]);
    rejects(&o, "backend nope: route-a | route-b");
    assert!(!out.exists());
    let out2 = d.join("r");
    let o = run(&["remesh", s(&cube), "-o", s(&out2), "--target-faces", "100", "--mode", "quad", "--backend", "nope"]);
    rejects(&o, "backend nope: route-a | route-b");
    assert!(!out2.exists());

    // behaviour side: route-a vs route-b selects the requested backend
    let ico = write_mesh(&d, "ico.obj", &icosphere(1.0, 3));
    let oa = d.join("qa");
    let ja = ok_json(&run(&[
        "quad", s(&ico), "--out", s(&oa), "--budgets", "192", "--backend", "route-a",
        "--params", r#"{"refit":{"samples":2000},"scale_ladder":[1.0]}"#,
    ]));
    assert!(ja["backend"].as_str().unwrap().starts_with("route-a"), "{ja}");
    assert!(!oa.join("route_b_report.json").exists());
    let qoa = oa.join("lod0_quads_v01.obj");
    let ma = fymesher_core::io::load(&qoa).unwrap_or_else(|e| panic!("failed to reload {}: {e}", qoa.display()));
    assert!(ma.n_faces() > 0 && fymesher_core::watertight::topo_summary(&ma).watertight, "route-a output must be non-empty and closed");

    #[cfg(feature = "route-b")]
    {
        let ob = d.join("qb");
        let jb = ok_json(&run(&[
            "quad", s(&ico), "--out", s(&ob), "--budgets", "192", "--backend", "route-b",
            "--params", r#"{"refit":{"samples":2000},"scale_ladder":[1.0]}"#,
            "--rb-params", r#"{"guard":"off","guard_samples":2000}"#,
        ]));
        assert!(jb["backend"].as_str().unwrap().starts_with("route-b"), "{jb}");
        assert!(ob.join("route_b_report.json").is_file(), "route-b must write route_b_report.json");
        let qob = ob.join("lod0_quads_v01.obj");
        let mb = fymesher_core::io::load(&qob).unwrap_or_else(|e| panic!("failed to reload {}: {e}", qob.display()));
        assert!(mb.n_faces() > 0 && fymesher_core::watertight::topo_summary(&mb).watertight, "route-b output must be non-empty and closed");
        assert_ne!(std::fs::read(&qoa).unwrap(), std::fs::read(&qob).unwrap(), "route-a and route-b outputs must differ");
    }
}

#[cfg(not(feature = "route-b"))]
#[test]
fn b4_route_b_without_the_feature_is_one_line() {
    let d = test_dir("b4");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let out = d.join("q");
    let o = run(&["quad", s(&cube), "--out", s(&out), "--budgets", "100", "--backend", "route-b"]);
    rejects(&o, "requires building fymesher-cli with --features route-b");
    assert!(!out.exists());
}

#[test]
fn a20_quad_mode_bogus_rejected_and_quad_vs_dominant_differs() {
    let d = test_dir("a20");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let out = d.join("q");
    let o = run(&["quad", s(&cube), "--out", s(&out), "--budgets", "100", "--mode", "quadx"]);
    rejects(&o, "quad mode quadx: quad | quad-dominant");
    assert!(!out.exists());

    // behaviour: with walk_len_dominant=0, --mode quad still runs the 64-step strip walk while --mode quad-dominant
    // skips it (quad_report.json records mode + walk_pairs_by_guard).
    let ico = write_mesh(&d, "ico.obj", &icosphere(1.0, 2));
    let p = r#"{"refit":{"samples":2000},"scale_ladder":[1.0],"walk_len_dominant":0}"#;
    let oq = d.join("mode_quad");
    let oqd = d.join("mode_dom");
    let jq = ok_json(&run(&["quad", s(&ico), "--out", s(&oq), "--budgets", "128", "--mode", "quad", "--params", p]));
    let jqd = ok_json(&run(&["quad", s(&ico), "--out", s(&oqd), "--budgets", "128", "--mode", "quad-dominant", "--params", p]));
    assert_eq!(jq["mode"], "quad");
    assert_eq!(jqd["mode"], "quad-dominant");
    let rq: Value = serde_json::from_slice(&std::fs::read(oq.join("quad_report.json")).unwrap()).unwrap();
    let rqd: Value = serde_json::from_slice(&std::fs::read(oqd.join("quad_report.json")).unwrap()).unwrap();
    assert_eq!(rq["report"]["mode"], "quad");
    assert_eq!(rqd["report"]["mode"], "quad-dominant");
    assert!(!rq["report"]["lods"][0]["walk_pairs_by_guard"].as_array().unwrap().is_empty(), "quad mode must run strip walk");
    assert!(rqd["report"]["lods"][0]["walk_pairs_by_guard"].as_array().unwrap().is_empty(), "quad-dominant with walk_len_dominant=0 must skip strip walk");
}

#[test]
fn b5_run_provenance_bogus_rejected_and_accepted_value_is_recorded() {
    let d = test_dir("b5");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let bad = d.join("bad");
    let o = run(&["run", "builtin:visibility", s(&cube), "-o", s(&bad), "--provenance", "nope"]);
    rejects(&o, "--provenance 'nope': expected scan|artist|generated|synthetic|unknown");
    assert!(!bad.join("run.json").exists());

    let def = d.join("def");
    let o = run(&["run", "builtin:visibility", s(&cube), "-o", s(&def)]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(run_json(&def)["provenance"], "unknown", "default provenance is unknown");

    for (given, want) in [("Scan", "scan"), ("synthetic", "synthetic")] {
        let o_dir = d.join(format!("ok_{want}"));
        let o = run(&["run", "builtin:visibility", s(&cube), "-o", s(&o_dir), "--provenance", given]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(run_json(&o_dir)["provenance"], want);
    }
}

// ---------------------------------------------------------------- B6: run --weld (all 4 branches)

/// Three triangles:
/// - exact duplicate vertex: v2 == v4 == (1, 0, 0)
/// - near duplicate vertex: v3 == (0, 1, 0) vs v5 == (0, 1.0005, 0)
/// - sliver triangle f 3 5 7 collapses when tolerance merges v3 and v5 (dropped by Tol, kept by KeepFaces).
const WELD_SLIVER_OBJ: &str = "\
v 0 0 0\n\
v 1 0 0\n\
v 0 1 0\n\
v 1 0 0\n\
v 0 1.0005 0\n\
v 1 1 0\n\
v 0 2 0\n\
f 1 2 3\n\
f 4 6 5\n\
f 3 5 7\n";

#[test]
fn b6_run_weld_value_semantics() {
    let d = test_dir("b6");
    let m = write(&d, "w.obj", WELD_SLIVER_OBJ);

    // 1. builtin:info (default load.weld = Exact): exercises Weld::Raw (<0), Weld::Exact (0), Weld::Tol (>0)
    let mut info_vf = Vec::new();
    for w in ["-1", "0", "0.01"] {
        let o_dir = d.join(format!("info_{w}"));
        let o = run(&["run", "builtin:info", s(&m), "-o", s(&o_dir), &format!("--weld={w}")]);
        assert!(o.status.success(), "info --weld={w}: {}", String::from_utf8_lossy(&o.stderr));
        let rj = run_json(&o_dir);
        info_vf.push((rj["steps"][0]["report"]["verts_out"].as_u64().unwrap(), rj["faces_in"].as_u64().unwrap()));
    }
    assert_eq!(
        info_vf,
        vec![(7, 3), (6, 3), (5, 2)],
        "builtin:info: Raw keeps 7v/3f, Exact merges exact dup -> 6v/3f, Tol merges near-dup and drops collapsed sliver -> 5v/2f"
    );

    // 2. builtin:visibility (default load.weld = KeepFaces): exercises Weld::Raw (<0) and Weld::KeepFaces(w) (>=0)
    let mut vis_vf = Vec::new();
    for w in ["-1", "0", "0.01"] {
        let o_dir = d.join(format!("vis_{w}"));
        let o = run(&["run", "builtin:visibility", s(&m), "-o", s(&o_dir), &format!("--weld={w}")]);
        assert!(o.status.success(), "vis --weld={w}: {}", String::from_utf8_lossy(&o.stderr));
        let rj = run_json(&o_dir);
        vis_vf.push((rj["steps"][0]["report"]["verts_out"].as_u64().unwrap(), rj["faces_in"].as_u64().unwrap()));
    }
    assert_eq!(
        vis_vf,
        vec![(7, 3), (6, 3), (5, 3)],
        "builtin:visibility KeepFaces welds vertices (7 -> 6 -> 5) without ever dropping the 3rd face"
    );
}

// ---------------------------------------------------------------- C1: run --explain

#[test]
fn c1_run_explain_prints_steps_and_run_json_carries_them() {
    let d = test_dir("c1");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let plain = d.join("plain");
    let o = run(&["run", "builtin:visibility", s(&cube), "-o", s(&plain)]);
    assert!(o.status.success());
    assert!(run_json(&plain).get("explain").is_none(), "no explain key without --explain");
    assert!(!String::from_utf8_lossy(&o.stderr).contains("step vis"));

    let ex = d.join("ex");
    let o = run(&["run", "builtin:visibility", s(&cube), "-o", s(&ex), "--explain"]);
    assert!(o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.lines().any(|l| l.starts_with("step vis (analysis.visibility): run;")), "stderr: {err}");
    let lines = run_json(&ex)["explain"].as_array().unwrap().clone();
    assert_eq!(lines.len(), 1);
    assert!(lines[0].as_str().unwrap().starts_with("step vis"));
}

// ---------------------------------------------------------------- C10: run --save forms

#[test]
fn c10_run_save_field_dirs_and_scores_write_named_files() {
    let d = test_dir("c10");
    let cube = write(&d, "cube.obj", CUBE_OBJ);

    // field_dirs=
    let out = d.join("o_dirs");
    let o = run(&["run", "builtin:field", s(&cube), "-o", s(&out), "--save", "field_dirs=mydirs.f32"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let len = std::fs::metadata(out.join("mydirs.f32")).expect("the named file is written").len();
    assert_eq!(len, 12 * 3 * 4, "12 cube faces x 3 f32 components = 144 bytes");
    let rj = run_json(&out);
    assert!(rj["saved"].to_string().contains("mydirs.f32"), "saved list: {}", rj["saved"]);

    // scores=
    let out_s = d.join("o_scores");
    let os = run(&["run", "builtin:visibility", s(&cube), "-o", s(&out_s), "--save", "scores=myscores.json"]);
    assert!(os.status.success(), "{}", String::from_utf8_lossy(&os.stderr));
    let sc: Value = serde_json::from_slice(&std::fs::read(out_s.join("myscores.json")).expect("scores written")).unwrap();
    assert_eq!(sc["score"].as_array().unwrap().len(), 12, "one visibility score per cube face");
    let rjs = run_json(&out_s);
    assert!(rjs["saved"].to_string().contains("myscores.json"), "saved list: {}", rjs["saved"]);
}

// ---------------------------------------------------------------- C4: visibility --seed

/// Open box with a small closed cube inside: the inner cube is only seen through the opening, so its score depends
/// on which directions are used.
fn open_box_with_inner_cube() -> String {
    let cube = |o: [f64; 3], sz: f64, top: bool, base: usize| {
        let (x, y, z) = (o[0], o[1], o[2]);
        let v = [
            [x, y, z], [x + sz, y, z], [x + sz, y + sz, z], [x, y + sz, z],
            [x, y, z + sz], [x + sz, y, z + sz], [x + sz, y + sz, z + sz], [x, y + sz, z + sz],
        ];
        let mut f: Vec<[usize; 3]> = vec![
            [0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ];
        if top {
            f.extend([[4, 5, 6], [4, 6, 7]]);
        }
        (v.to_vec(), f.into_iter().map(|t| t.map(|i| i + base)).collect::<Vec<_>>())
    };
    let (mut v, mut f) = cube([0.0, 0.0, 0.0], 10.0, false, 0);
    let (v2, f2) = cube([4.0, 4.0, 0.5], 2.0, true, 8);
    v.extend(v2);
    f.extend(f2);
    let mut s = String::new();
    for p in &v {
        s += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for t in &f {
        s += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    s
}

fn vis_scores(path: &Path, seed: &str) -> Vec<f64> {
    let j = ok_json(&run(&["visibility", s(path), "--dirs", "16", "--seed", seed]));
    j["hidden_share"]["component_rows"].as_array().unwrap().iter().map(|r| r["mean_score"].as_f64().unwrap()).collect()
}

#[test]
fn c4_visibility_seed_rotates_the_direction_set() {
    let d = test_dir("c4");
    let m = write(&d, "box.obj", &open_box_with_inner_cube());
    let (a, b, a2) = (vis_scores(&m, "1"), vis_scores(&m, "2"), vis_scores(&m, "1"));
    assert_eq!(a, a2, "same seed: identical scores");
    assert_ne!(a, b, "a different seed rotates the directions and changes what the inner cube sees");
}

// ---------------------------------------------------------------- C5: bench-score --seed

#[test]
fn c5_bench_score_seed_changes_sampled_metrics_deterministically() {
    let d = test_dir("c5");
    let r = write_mesh(&d, "ref.obj", &icosphere(1.0, 2));
    let c = write_mesh(&d, "cand.obj", &icosphere(1.0, 1));
    let score = |seed: &str| {
        let j = ok_json(&run(&["bench-score", s(&r), s(&c), "--samples", "200", "--seed", seed]));
        assert_eq!(j["params"]["seed"].as_u64().unwrap(), seed.parse::<u64>().unwrap());
        (
            j["truth_to_candidate"]["mean_vis"].as_f64().unwrap(),
            j["candidate_to_truth"]["mean_vis"].as_f64().unwrap(),
        )
    };
    let (a, b, a2) = (score("1"), score("2"), score("1"));
    assert_eq!(a, a2, "same seed must produce identical sampled distances");
    assert_ne!(a, b, "different seeds must draw different sample streams");
}

// ---------------------------------------------------------------- C7: voxel --sharp

#[test]
fn c7_voxel_sharp_moves_vertices_onto_the_cube_corners() {
    let d = test_dir("c7");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let moved = |extra: &[&str]| {
        let out = d.join(format!("v{}.glb", extra.len()));
        let mut a = vec!["voxel", s(&cube), "-o", s(&out), "--faces", "100"];
        a.extend_from_slice(extra);
        ok_json(&run(&a))["voxel"]["sharp_moved"].as_u64().unwrap()
    };
    assert_eq!(moved(&[]), 0, "off by default");
    assert!(moved(&["--sharp"]) > 0, "--sharp places vertices with the QEF");
}

// ---------------------------------------------------------------- C8: decimate --crease-deg / --crease-weight

#[test]
fn c8_decimate_crease_deg_and_crease_weight_affect_decimation() {
    let d = test_dir("c8");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let creases = |deg: &str| {
        let out = d.join(format!("d{deg}.obj"));
        ok_json(&run(&["decimate", s(&cube), "-o", s(&out), "--target-faces", "6", "--crease-deg", deg, "--allow-volume-loss"]))["stats"]["crease_edges"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(creases("0"), 12, "every box edge (90 deg) is a crease at a 0 deg threshold");
    assert_eq!(creases("100"), 0, "no 90 deg edge is a crease above 100 deg");

    // --crease-weight: on a subdivided cube with a small chamfer/step decimated hard, weight 0 lets crease vertices
    // drift whereas a high weight holds them tightly to the crease planes.
    let sub = write_mesh(&d, "sub.obj", &subdivided_cube(4));
    let out_lo = d.join("cw0.obj");
    let out_hi = d.join("cw10000.obj");
    let j_lo = ok_json(&run(&["decimate", s(&sub), "-o", s(&out_lo), "--target-faces", "20", "--crease-deg", "35", "--crease-weight", "0", "--allow-volume-loss"]));
    let j_hi = ok_json(&run(&["decimate", s(&sub), "-o", s(&out_hi), "--target-faces", "20", "--crease-deg", "35", "--crease-weight", "10000", "--allow-volume-loss"]));
    assert!(j_lo["stats"]["crease_edges"].as_u64().unwrap() > 0);
    assert!(j_hi["stats"]["crease_edges"].as_u64().unwrap() > 0);
    assert_ne!(
        std::fs::read(&out_lo).unwrap(),
        std::fs::read(&out_hi).unwrap(),
        "--crease-weight 0 vs 10000 must change decimation geometry"
    );
}

// ---------------------------------------------------------------- C6: dist --cand-bench-frame

#[test]
fn c6_dist_cand_bench_frame_maps_the_candidate_back() {
    let d = test_dir("c6");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let fr = write(&d, "fr.json", r#"{"frame": {"scale": 2.0, "offset": [1.0, 2.0, -3.0]}}"#);
    let same = ok_json(&run(&["dist", s(&cube), s(&cube), "--samples", "500"]));
    assert!(same["distance"]["hausdorff"].as_f64().unwrap() < 1e-9);
    let framed = ok_json(&run(&["dist", s(&cube), s(&cube), "--samples", "500", "--cand-bench-frame", s(&fr)]));
    let lo: Vec<f64> = framed["candidate_bbox"][0].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    let hi: Vec<f64> = framed["candidate_bbox"][1].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    assert!((lo[0] - 1.0).abs() < 1e-9 && (lo[1] - 2.0).abs() < 1e-9 && (lo[2] + 3.0).abs() < 1e-9, "offset applied to lo: {lo:?}");
    assert!((hi[0] - 1.5).abs() < 1e-9 && (hi[1] - 2.5).abs() < 1e-9 && (hi[2] + 2.5).abs() < 1e-9, "scale + offset applied to hi: {hi:?}");
    assert!(framed["distance"]["hausdorff"].as_f64().unwrap() > 3.0);

    // a bad frame file is a one-line rejection
    let bad = write(&d, "bad.json", "{}");
    let o = run(&["dist", s(&cube), s(&cube), "--cand-bench-frame", s(&bad)]);
    rejects(&o, "frame.scale");
}

// ---------------------------------------------------------------- C2 + C3: bench --only and --out

#[test]
fn c2_bench_only_selects_one_prop_and_a_miss_is_an_error() {
    let d = test_dir("c2");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let spec = write(
        &d,
        "bench.json",
        &format!(
            r#"{{"version": 1, "out_dir": "{}", "dist_samples": 500, "arms": ["tri_iso"],
 "props": [{{"id": "alpha", "short": "al", "class": "moulded", "clean_high": "{}", "budgets": [8]}},
           {{"id": "beta", "short": "be", "class": "organic", "clean_high": "{}", "budgets": [8]}}]}}"#,
            d.join("out").display(),
            cube.display(),
            cube.display()
        ),
    );
    let all = ok_json(&run(&["bench", s(&spec), "--dry-run"]));
    let one = ok_json(&run(&["bench", s(&spec), "--dry-run", "--only", "be"]));
    let (a, o) = (all.to_string(), one.to_string());
    assert!(a.contains("alpha") && a.contains("beta"), "{a}");
    assert!(o.contains("beta") && !o.contains("alpha"), "--only be keeps exactly one prop: {o}");
    let miss = run(&["bench", s(&spec), "--dry-run", "--only", "nope"]);
    rejects(&miss, "--only 'nope' matched no prop");
}

#[test]
fn c3_bench_out_overrides_spec_out_dir() {
    let d = test_dir("c3");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let default_out = d.join("spec_out");
    let override_out = d.join("override_out");
    let spec = write(
        &d,
        "bench.json",
        &format!(
            r#"{{"version": 1, "out_dir": "{}", "dist_samples": 500, "arms": ["tri_iso"],
 "props": [{{"id": "alpha", "short": "al", "class": "moulded", "clean_high": "{}", "budgets": [8]}}]}}"#,
            default_out.display(),
            cube.display()
        ),
    );
    let base = ok_json(&run(&["bench", s(&spec), "--dry-run"]));
    let moved = ok_json(&run(&["bench", s(&spec), "--dry-run", "--out", s(&override_out)]));
    assert_eq!(base["out_dir"].as_str().unwrap(), s(&default_out), "{base}");
    assert_eq!(moved["out_dir"].as_str().unwrap(), s(&override_out), "{moved}");
}

// ---------------------------------------------------------------- C9: golden-only builtin recipes

#[test]
fn c9_builtin_score_dist_mirror_asym_and_quad_all_recipes() {
    let d = test_dir("c9");
    let cube = write(&d, "cube.obj", CUBE_OBJ);
    let shifted = write(
        &d,
        "shifted.obj",
        "v 0.5 0 0\nv 1.5 0 0\nv 1.5 1 0\nv 0.5 1 0\nv 0.5 0 1\nv 1.5 0 1\nv 1.5 1 1\nv 0.5 1 1\n\
         f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
    );
    let centered = write(
        &d,
        "centered.obj",
        "v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 0.5 -0.5\nv -0.5 0.5 -0.5\n\
         v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5\n\
         f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
    );

    // builtin:score
    let os_same = d.join("score_same");
    let os_diff = d.join("score_diff");
    assert!(run(&["run", "builtin:score", s(&cube), "--candidate", s(&cube), "-o", s(&os_same)]).status.success());
    assert!(run(&["run", "builtin:score", s(&cube), "--candidate", s(&shifted), "-o", s(&os_diff)]).status.success());
    assert!(run_json(&os_same)["steps"][0]["report"]["quality"]["hausdorff"].as_f64().unwrap() < 1e-9);
    assert!(run_json(&os_diff)["steps"][0]["report"]["quality"]["hausdorff"].as_f64().unwrap() > 0.4);

    // builtin:dist
    let od_same = d.join("dist_same");
    let od_diff = d.join("dist_diff");
    assert!(run(&["run", "builtin:dist", s(&cube), "--candidate", s(&cube), "-o", s(&od_same), "--set", "dist.samples=500"]).status.success());
    assert!(run(&["run", "builtin:dist", s(&cube), "--candidate", s(&shifted), "-o", s(&od_diff), "--set", "dist.samples=500"]).status.success());
    assert!(run_json(&od_same)["steps"][0]["report"]["quality"]["hausdorff"].as_f64().unwrap() < 1e-9);
    assert!(run_json(&od_diff)["steps"][0]["report"]["quality"]["hausdorff"].as_f64().unwrap() > 0.4);

    // builtin:mirror-asym
    let om_sym = d.join("mirror_sym");
    let om_asym = d.join("mirror_asym");
    assert!(run(&["run", "builtin:mirror-asym", s(&centered), "-o", s(&om_sym), "--set", "mirror.samples=500"]).status.success());
    assert!(run(&["run", "builtin:mirror-asym", s(&cube), "-o", s(&om_asym), "--set", "mirror.samples=500"]).status.success());
    assert!(run_json(&om_sym)["steps"][0]["report"]["quality"]["hausdorff_rel"].as_f64().unwrap() < 1e-6);
    assert!(run_json(&om_asym)["steps"][0]["report"]["quality"]["hausdorff_rel"].as_f64().unwrap() > 0.2);

    // builtin:quad-all
    let ico = write_mesh(&d, "ico.obj", &icosphere(1.0, 2));
    let oq = d.join("quad_all");
    let o = run(&[
        "run", "builtin:quad-all", s(&ico), "-o", s(&oq),
        "--set", "budget.lods=[96]",
        "--set", "quad.refit.samples=2000",
        "--set", "quad.scale_ladder=[1.0]",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let qr: Value = serde_json::from_slice(&std::fs::read(oq.join("quad/quad_report.json")).unwrap()).unwrap();
    assert_eq!(qr["report"]["mode"], "quad");
    assert!(oq.join("quad/lod0_quads_v01.obj").is_file());
}

// ---------------------------------------------------------------- C11: quad --rb-params

#[cfg(feature = "route-b")]
#[test]
fn c11_quad_rb_params_changes_route_b_report() {
    let d = test_dir("c11");
    let ico = write_mesh(&d, "ico.obj", &icosphere(1.0, 3));
    let qp = r#"{"refit":{"samples":2000},"scale_ladder":[1.0]}"#;
    let o1 = d.join("rb1");
    let o2 = d.join("rb2");
    let j1 = ok_json(&run(&[
        "quad", s(&ico), "--out", s(&o1), "--budgets", "192", "--backend", "route-b",
        "--params", qp, "--rb-params", r#"{"guard":"off","guard_samples":2000,"select":true}"#,
    ]));
    let j2 = ok_json(&run(&[
        "quad", s(&ico), "--out", s(&o2), "--budgets", "192", "--backend", "route-b",
        "--params", qp, "--rb-params", r#"{"guard":"route-a","guard_samples":2000,"select":false}"#,
    ]));
    assert!(j1["backend"].as_str().unwrap().starts_with("route-b"));
    assert!(j2["backend"].as_str().unwrap().starts_with("route-b"));
    let r1: Value = serde_json::from_slice(&std::fs::read(o1.join("route_b_report.json")).unwrap()).unwrap();
    let r2: Value = serde_json::from_slice(&std::fs::read(o2.join("route_b_report.json")).unwrap()).unwrap();
    assert_eq!(r1["params"]["guard"], "off");
    assert_eq!(r2["params"]["guard"], "route-a");
    assert_eq!(r1["params"]["select"].as_bool(), Some(true));
    assert_eq!(r2["params"]["select"].as_bool(), Some(false));
    // guard="off" skips the route-a comparison distance; guard="route-a" computes it (or patch count differs with select=false).
    // FYM-T40 (mutant T11 of GLM-R10b: run_quad passed RouteBParams::default() to the driver): the lods differ in `seconds`
    // on every run, so a bare assert_ne passed with the flag ignored. Compare with the timings removed, and require
    // that a repeat of run 1 is identical to run 1 in that sense, so the difference below can only come from --rb-params.
    fn untimed(v: &Value) -> Value {
        match v {
            Value::Object(o) => Value::Object(o.iter().filter(|(k, _)| !k.contains("seconds")).map(|(k, x)| (k.clone(), untimed(x))).collect()),
            Value::Array(a) => Value::Array(a.iter().map(untimed).collect()),
            x => x.clone(),
        }
    }
    let o3 = d.join("rb3");
    ok_json(&run(&[
        "quad", s(&ico), "--out", s(&o3), "--budgets", "192", "--backend", "route-b",
        "--params", qp, "--rb-params", r#"{"guard":"off","guard_samples":2000,"select":true}"#,
    ]));
    let r3: Value = serde_json::from_slice(&std::fs::read(o3.join("route_b_report.json")).unwrap()).unwrap();
    assert_eq!(untimed(&r1["lods"]), untimed(&r3["lods"]), "the same --rb-params must give the same route_b_report lods (ignoring timings)");
    assert_ne!(untimed(&r1["lods"]), untimed(&r2["lods"]), "rb_params must change route_b_report lods (timings ignored)");
}

// ---------------------------------------------------------------- A18: field --parallel-nms CLI wiring

#[test]
fn a18_field_cli_parallel_nms_drops_parallel_chains() {
    let d = test_dir("a18");
    // Closed cylinder with a narrow stepped ridge band around the middle: creates two parallel sharp 90-deg circular
    // crease loops separated by 0.25 units (~1 mean edge length) that are distinct feature components.
    let m = profiled_cylinder(
        24,
        &[
            (0.0, 1.0),
            (0.5, 1.0),
            (1.0, 1.0),
            (1.0, 1.25),
            (1.25, 1.25),
            (1.25, 1.0),
            (1.75, 1.0),
            (2.25, 1.0),
        ],
    );
    let path = write_mesh(&d, "ridged.obj", &m);
    let o0 = d.join("nms0");
    let o5 = d.join("nms5");
    assert!(run(&[
        "field", s(&path), "--out", s(&o0), "--features", "dihedral", "--thin-bands", "0", "--parallel-nms", "0"
    ])
    .status
    .success());
    assert!(run(&[
        "field", s(&path), "--out", s(&o5), "--features", "dihedral", "--thin-bands", "0", "--parallel-nms", "5"
    ])
    .status
    .success());
    let r0: Value = serde_json::from_slice(&std::fs::read(o0.join("field_report.json")).unwrap()).unwrap();
    let r5: Value = serde_json::from_slice(&std::fs::read(o5.join("field_report.json")).unwrap()).unwrap();
    assert_eq!(r0["parallel_dropped"].as_u64().unwrap(), 0, "parallel-nms 0 drops nothing");
    assert!(r5["parallel_dropped"].as_u64().unwrap() > 0, "parallel-nms 5 must drop parallel ridge loops: {r5}");
    assert!(
        r5["feature_edges"].as_u64().unwrap() < r0["feature_edges"].as_u64().unwrap(),
        "feature_edges must decrease when parallel chains are dropped"
    );
}

// ---------------------------------------------------------------- Broken pipe on stdout (P2 CLI UX)

#[test]
fn broken_pipe_stdout_exits_quietly_without_panic() {
    let d = test_dir("epipe");
    let cube = write(&d, "cube.obj", CUBE_OBJ);

    // 1. Success path with closed stdout pipe: must exit 0 quietly with no panic or "internal error".
    let (r, w) = std::io::pipe().unwrap();
    drop(r);
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(["features", s(&cube), "--mode", "voting"])
        .stdout(Stdio::from(w))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "expected exit 0 on broken stdout pipe, got {:?}; stderr={err:?}", o.status.code());
    assert!(err.is_empty(), "expected empty stderr on broken stdout pipe, got {err:?}");

    // 2. Error path with closed stdout pipe: must still report the one-line user error with exit 2, no panic.
    let (r2, w2) = std::io::pipe().unwrap();
    drop(r2);
    let o2 = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(["features", s(&cube), "--mode", "nope"])
        .stdout(Stdio::from(w2))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    let err2 = String::from_utf8_lossy(&o2.stderr);
    assert_eq!(o2.status.code(), Some(2), "expected exit 2 on user error with broken stdout; stderr={err2:?}");
    assert!(!err2.contains("internal error") && !err2.contains("panicked"), "panic on broken pipe: {err2:?}");
    assert!(err2.contains("mode nope: dihedral | voting"), "stderr={err2:?}");
}
