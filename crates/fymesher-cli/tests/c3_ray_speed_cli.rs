//! FYM-C3: the clean visibility speed-ups are exact. The hinted occlusion walk (`FYMESHER_CLEAN_RAY_HINT`, hint height
//! `FYMESHER_CLEAN_RAY_HINT_UP`), the 8-wide walk
//! (`FYMESHER_CLEAN_RAY_WIDE`, FYM-PERF350) and the escape memo of later passes (`FYMESHER_CLEAN_ESCAPE_MEMO`) change the order in
//! which rays and tree nodes are tried, never a verdict: every setting writes the same mesh bytes and report.
//! Fixture: an open outer shell over an inner shell (a hole lets inner faces escape in pass 0; the seal closes it,
//! so later passes see other verdicts than pass 0 for the same faces: the memo's first ray can be blocked later).

use std::path::PathBuf;
use std::process::Command;

use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_c3_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fixture() -> TriMesh {
    let mut m = icosphere(1.0, 4);
    // a hole in the outer shell (faces with centroid z > 0.8)
    let p = m.positions.clone();
    m.triangles.retain(|t| (p[t[0] as usize][2] + p[t[1] as usize][2] + p[t[2] as usize][2]) / 3.0 <= 0.8);
    let inner = icosphere(0.85, 3);
    let off = m.n_verts() as u32;
    m.positions.extend(inner.positions.iter().map(|q| [q[0] + 0.01, q[1] - 0.02, q[2] + 0.03]));
    m.triangles.extend(inner.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    // a third, fully hidden shell: hidden faces take the full k1 + k2 ray sets on both sides
    let core = icosphere(0.5, 3);
    let off = m.n_verts() as u32;
    m.positions.extend(core.positions.iter().copied());
    m.triangles.extend(core.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    m
}

fn strip_secs(v: &mut Value) {
    match v {
        Value::Object(o) => {
            o.retain(|k, _| !(k.contains("seconds") || k.contains("peak_rss") || k == "output" || k == "path" || k == "input"));
            for x in o.values_mut() {
                strip_secs(x);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(strip_secs),
        _ => {}
    }
}

#[test]
fn c3_ray_speedups_do_not_change_a_byte() {
    let d = test_dir("rays");
    let inp = d.join("in.obj");
    fymesher_core::io::save_obj(&inp, &fixture()).unwrap();
    // the 8-wide walk is the default (FYM-PERF350); the hint height only acts on the hinted binary walk (WIDE=0)
    const VARS: [&str; 4] =
        ["FYMESHER_CLEAN_RAY_HINT", "FYMESHER_CLEAN_ESCAPE_MEMO", "FYMESHER_CLEAN_RAY_HINT_UP", "FYMESHER_CLEAN_RAY_WIDE"];
    // values in the order of `VARS`, "" = unset
    let settings: [(&str, [&str; 4]); 7] = [
        ("plain", ["0", "0", "", ""]),
        ("default", ["", "", "", ""]),
        ("wide_no_memo", ["1", "0", "", "1"]),
        ("hinted", ["1", "1", "4", "0"]),
        ("up0", ["1", "1", "0", "0"]),
        ("up12", ["1", "0", "12", "0"]),
        ("memo_only", ["0", "1", "4", ""]),
    ];
    let mut first: Option<(Vec<u8>, Value)> = None;
    for (tag, env) in settings {
        let out = d.join(format!("{tag}.glb"));
        let rep = d.join(format!("{tag}.json"));
        let mut c = Command::new(bin());
        c.args(["clean", inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--report", rep.to_str().unwrap(), "--allow-open"]);
        for (k, v) in VARS.iter().zip(env) {
            if v.is_empty() {
                c.env_remove(k);
            } else {
                c.env(k, v);
            }
        }
        let o = c.output().unwrap();
        assert!(o.status.success(), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
        let bytes = std::fs::read(&out).unwrap();
        let mut j: Value = serde_json::from_slice(&std::fs::read(&rep).unwrap()).unwrap();
        strip_secs(&mut j);
        let passes = j["passes"].as_array().map_or(0, Vec::len);
        assert!(passes >= 2, "{tag}: the fixture must run more than one pass (memo in use), got {passes}");
        match &first {
            None => first = Some((bytes, j)),
            Some((b0, j0)) => {
                assert!(*b0 == bytes, "{tag}: mesh bytes differ from the plain walk");
                assert_eq!(*j0, j, "{tag}: report differs from the plain walk");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}
