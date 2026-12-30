//! FYM-UV1: `fymesher uv` and `uv.unwrap` in `run --attributes`: guarantees on the written file, positions untouched,
//! set 0 kept with --set 1, materials passed through, 3 processes give equal bytes, typed errors.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("uv1_cli_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["300", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

/// A closed cylinder with caps as OBJ with one material and a UV set (planar), 2 x 24 x 6 + 2 x 24 triangles.
fn cylinder_obj(d: &Path) -> PathBuf {
    let (n, rings) = (24u32, 6u32);
    let mut s = String::from("mtllib m.mtl\n");
    for r in 0..=rings {
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            s += &format!("v {} {} {}\n", a.cos(), a.sin(), 2.0 * r as f64 / rings as f64);
        }
    }
    s += "v 0 0 0\nv 0 0 2\nvt 0.25 0.5\nusemtl paint\n";
    let id = |r: u32, i: u32| r * n + (i % n) + 1;
    let (c0, c1) = ((rings + 1) * n + 1, (rings + 1) * n + 2);
    for r in 0..rings {
        for i in 0..n {
            s += &format!("f {}/1 {}/1 {}/1\n", id(r, i), id(r, i + 1), id(r + 1, i + 1));
            s += &format!("f {}/1 {}/1 {}/1\n", id(r, i), id(r + 1, i + 1), id(r + 1, i));
        }
    }
    for i in 0..n {
        s += &format!("f {c0}/1 {}/1 {}/1\n", id(0, i + 1), id(0, i));
        s += &format!("f {c1}/1 {}/1 {}/1\n", id(rings, i), id(rings, i + 1));
    }
    let p = d.join("cyl.obj");
    std::fs::write(&p, s).unwrap();
    std::fs::write(d.join("m.mtl"), "newmtl paint\nKd 0.2 0.4 0.6\n").unwrap();
    p
}

fn signed(t: &[[f32; 2]]) -> f64 {
    let p = |i: usize| [t[i][0] as f64, t[i][1] as f64];
    let (a, b, c) = (p(0), p(1), p(2));
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

/// Guarantees on UVs as written (V up): in [0, 1], no flipped triangle. Overlaps are covered by the core tests.
fn check_uv(uv: &[[f32; 2]], v_down: bool) {
    assert!(uv.iter().all(|q| (0.0..=1.0).contains(&q[0]) && (0.0..=1.0).contains(&q[1])));
    let up: Vec<[f32; 2]> = uv.iter().map(|q| if v_down { [q[0], 1.0 - q[1]] } else { *q }).collect();
    for (f, t) in up.chunks(3).enumerate() {
        assert!(signed(t) >= -1e-12, "face {f} flipped");
    }
}

#[test]
fn uv1_cli_obj_and_glb_outputs() {
    let d = test_dir("basic");
    let inp = cylinder_obj(&d);
    let (m_in, _) = fymesher_core::attrs::load_attrs(&inp).unwrap();
    for name in ["out.obj", "out.glb"] {
        let out = d.join(name);
        let r = run_cli(&["uv", inp.to_str().unwrap(), "-o", out.to_str().unwrap()]);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        let rep = &j["report"];
        assert_eq!((rep["flipped"].as_u64(), rep["overlapping"].as_u64(), rep["out_of_bounds"].as_u64()), (Some(0), Some(0), Some(0)), "{j}");
        assert!(rep["charts"].as_u64().unwrap() >= 2 && j["replaced_uv0"] == true, "{j}");
        let (m, w) = fymesher_core::attrs::load_attrs(&out).unwrap();
        // positions + triangles exactly as the input (watertight: seams only split UV wedges)
        let corners = |m: &fymesher_core::TriMesh| -> Vec<[u64; 3]> {
            m.triangles.iter().flat_map(|t| t.map(|v| m.positions[v as usize].map(|x| (x as f32).to_bits() as u64))).collect()
        };
        assert_eq!(corners(&m), corners(&m_in), "{name}: corner positions changed");
        assert_eq!(w.uv0.len(), 3 * m.n_faces());
        assert_eq!(w.materials.len(), 1);
        check_uv(&w.uv0, name.ends_with(".glb"));
        // a closed input stays closed after welding positions
        let mut mw = m.clone();
        mw.weld(0.0);
        assert_eq!(fymesher_core::topology_report(&mw).boundary_edges, 0, "{name}");
    }
}

#[test]
fn uv1_cli_set1_keeps_set0_and_three_processes_equal_bytes() {
    let d = test_dir("set1");
    let inp = cylinder_obj(&d);
    let glb0 = d.join("in.glb");
    let r = run_cli(&["uv", inp.to_str().unwrap(), "-o", glb0.to_str().unwrap()]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (_, w0) = fymesher_core::attrs::load_attrs(&glb0).unwrap();
    let mut bytes = Vec::new();
    for k in 0..3 {
        let out = d.join(format!("lm{k}.glb"));
        let threads = ["1", "4", "16"][k];
        let r = Command::new("timeout")
            .args(["300", env!("CARGO_BIN_EXE_fymesher"), "uv", glb0.to_str().unwrap(), "-o", out.to_str().unwrap(), "--set", "1", "--texture-size", "512", "--margin-px", "2"])
            .env("RAYON_NUM_THREADS", threads)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        bytes.push(std::fs::read(&out).unwrap());
        let (_, w) = fymesher_core::attrs::load_attrs(&out).unwrap();
        assert_eq!(w.uv0, w0.uv0, "set 0 must stay untouched");
        assert_eq!(w.uv_extra.len(), 1);
        check_uv(&w.uv_extra[0], true);
    }
    assert!(bytes[0] == bytes[1] && bytes[1] == bytes[2], "1 / 4 / 16 threads gave different bytes");
}

#[test]
fn uv1_cli_errors() {
    let d = test_dir("err");
    let inp = cylinder_obj(&d);
    let cases: [(&[&str], &str); 4] = [
        (&["--set", "1", "-o", "x.obj"], "--set 1 needs a .glb output"),
        (&["--set", "2", "-o", "x.glb"], "--set"),
        (&["--max-stretch", "0.5", "-o", "x.glb"], "must be a finite number >= 1"),
        (&["--texture-size", "8", "-o", "x.glb"], "texture-size"),
    ];
    for (extra, want) in cases {
        let mut args = vec!["uv", inp.to_str().unwrap()];
        let o = d.join(extra[extra.len() - 1]);
        args.extend(&extra[..extra.len() - 1]);
        args.push(o.to_str().unwrap());
        let r = run_cli(&args);
        assert_eq!(r.status.code(), Some(2), "{args:?}");
        let e = String::from_utf8_lossy(&r.stderr);
        assert!(e.contains(want), "{args:?}: {e}");
    }
    // set 1 without an input set 0 (OBJ without vt)
    let bare = d.join("bare.obj");
    std::fs::write(&bare, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    let r = run_cli(&["uv", bare.to_str().unwrap(), "-o", d.join("b.glb").to_str().unwrap(), "--set", "1"]);
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("needs UV set 0"));
}

#[test]
fn uv1_run_attributes_recipe_ends_with_uv_unwrap() {
    let d = test_dir("run");
    let inp = cylinder_obj(&d);
    std::fs::write(
        d.join("r.json"),
        r#"{"recipe":1,"id":"uv","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"uv","module":"uv.unwrap","params":{"set":0,"uv":{"texture_size":512}}},{"do":"save","id":"g","path":"o.glb"},{"do":"save","id":"j","path":"o.obj"}]}"#,
    )
    .unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", d.join("r.json").to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["uv"][0]["report"]["flipped"], 0, "{j}");
    let (_, wg) = fymesher_core::attrs::load_attrs(&out.join("o.glb")).unwrap();
    let (_, wo) = fymesher_core::attrs::load_attrs(&out.join("o.obj")).unwrap();
    check_uv(&wg.uv0, true);
    check_uv(&wo.uv0, false);
    // the same UVs in both files, in each format's convention
    for (a, b) in wg.uv0.iter().zip(&wo.uv0) {
        assert_eq!(a[0], b[0]);
        assert_eq!(1.0 - a[1], b[1]);
    }
}

/// FYM-UV1m: `uv` moves no positions, so a closed input stays closed (UV seams are wedges, not cracks): exit 0,
/// `watertight_check.opened` false, for an OBJ and a GLB output.
#[test]
fn uv1m_closed_input_gives_a_closed_output_exit_0() {
    let d = test_dir("wt");
    let inp = cylinder_obj(&d);
    for name in ["o.glb", "o.obj"] {
        let out = d.join(name);
        let r = run_cli(&["uv", inp.to_str().unwrap(), "-o", out.to_str().unwrap()]);
        assert_eq!(r.status.code(), Some(0), "{name}: {}", String::from_utf8_lossy(&r.stderr));
        let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        let wt = &j["watertight_check"];
        assert_eq!(wt["opened"], serde_json::json!(false), "{name}: {j}");
        assert_eq!(wt["allow_open"], serde_json::json!(false), "{name}: {j}");
    }
}

#[test]
fn uv2v_run_attributes_two_uv_sets_flips_both_for_glb() {
    // A recipe that unwraps set 0 (diffuse) and then set 1 (lightmap) before saving a .glb must flip V (1 - v)
    // on BOTH generated UV sets, not only the last `uv.unwrap` step's set.
    let d = test_dir("two_sets");
    let inp = cylinder_obj(&d);
    std::fs::write(
        d.join("r2.json"),
        r#"{"recipe":1,"id":"uv2sets","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"u0","module":"uv.unwrap","params":{"set":0,"uv":{"texture_size":512}}},{"do":"run","id":"u1","module":"uv.unwrap","params":{"set":1,"uv":{"texture_size":256,"margin_px":4}}},{"do":"save","id":"g","path":"o.glb"},{"do":"save","id":"j","path":"o.obj"}]}"#,
    )
    .unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", d.join("r2.json").to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (_, wg) = fymesher_core::attrs::load_attrs(&out.join("o.glb")).unwrap();
    let (_, wo) = fymesher_core::attrs::load_attrs(&out.join("o.obj")).unwrap();
    assert_eq!(wg.uv_extra.len(), 1, "expected TEXCOORD_1 in o.glb");
    check_uv(&wg.uv0, true);
    check_uv(&wg.uv_extra[0], true);
    check_uv(&wo.uv0, false);
    for (a, b) in wg.uv0.iter().zip(&wo.uv0) {
        assert_eq!(a[0], b[0]);
        assert_eq!(1.0 - a[1], b[1]);
    }
}
