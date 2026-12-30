//! FYM-DC3: `fymesher decimate --keep-components` (opt-in). Every check reads the WRITTEN mesh: its edge-connected
//! components, their closure / winding / signed volume and which input torus each one sits on (the tori are 4 units
//! apart along x, so a component's bbox centre names its torus).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_dc3_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn run(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().expect("spawn fymesher")
}

/// The FYM-DC2 fixture written like BH1v's `%.12g` writer: n tori R=1 r=0.3, 16 x 8 quads, x offset 4.
fn write_tori(p: &Path, n: usize) {
    let (nu, nv) = (16usize, 8usize);
    let mut o = String::new();
    for k in 0..n {
        for i in 0..nu {
            let u = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            for j in 0..nv {
                let v = 2.0 * std::f64::consts::PI * j as f64 / nv as f64;
                let c = [4.0 * k as f64 + (1.0 + 0.3 * v.cos()) * u.cos(), (1.0 + 0.3 * v.cos()) * u.sin(), 0.3 * v.sin()];
                o += &format!("v {:.11e} {:.11e} {:.11e}\n", c[0], c[1], c[2]);
            }
        }
    }
    for k in 0..n {
        let base = k * nu * nv + 1;
        for i in 0..nu {
            for j in 0..nv {
                let a = base + i * nv + j;
                let b = base + i * nv + (j + 1) % nv;
                let c = base + ((i + 1) % nu) * nv + j;
                let d = base + ((i + 1) % nu) * nv + (j + 1) % nv;
                o += &format!("f {a} {c} {b}\nf {b} {c} {d}\n");
            }
        }
    }
    std::fs::write(p, o).unwrap();
}

/// (torus slot, faces, signed volume, closed + consistent) per edge-connected component of a written OBJ.
fn components(p: &Path) -> Vec<(i64, usize, f64, bool)> {
    let txt = std::fs::read_to_string(p).unwrap();
    let mut vs: Vec<[f64; 3]> = Vec::new();
    let mut fs: Vec<[usize; 3]> = Vec::new();
    for l in txt.lines() {
        let t: Vec<&str> = l.split_whitespace().collect();
        match t.first() {
            Some(&"v") => vs.push([t[1].parse().unwrap(), t[2].parse().unwrap(), t[3].parse().unwrap()]),
            Some(&"f") => fs.push([0, 1, 2].map(|k| t[k + 1].split('/').next().unwrap().parse::<usize>().unwrap() - 1)),
            _ => {}
        }
    }
    let mut par: Vec<usize> = (0..fs.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut edges: std::collections::BTreeMap<(usize, usize), Vec<(usize, bool)>> = Default::default();
    for (f, t) in fs.iter().enumerate() {
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            edges.entry((x.min(y), x.max(y))).or_default().push((f, x < y));
        }
    }
    let mut bad_face = vec![false; fs.len()];
    for l in edges.values() {
        for w in l.windows(2) {
            let (a, b) = (find(&mut par, w[0].0), find(&mut par, w[1].0));
            par[a.max(b)] = a.min(b);
        }
        if l.len() != 2 || l[0].1 == l[1].1 {
            for &(f, _) in l {
                bad_face[f] = true;
            }
        }
    }
    let mut comp: std::collections::BTreeMap<usize, (Vec<usize>, f64, bool)> = Default::default();
    for (f, &bad) in bad_face.iter().enumerate() {
        let r = find(&mut par, f);
        let e = comp.entry(r).or_insert((Vec::new(), 0.0, true));
        e.0.push(f);
        e.2 &= !bad;
    }
    // signed volume about the component's own vertex mean (FYM-DC3f: not the world origin)
    for (faces, vol, _) in comp.values_mut() {
        let n = (faces.len() * 3) as f64;
        let o = [0, 1, 2].map(|k| faces.iter().flat_map(|&f| fs[f].iter().map(move |&i| (i, k))).map(|(i, k)| vs[i][k]).sum::<f64>() / n);
        for &f in faces.iter() {
            let [a, b, c] = fs[f].map(|i| [vs[i][0] - o[0], vs[i][1] - o[1], vs[i][2] - o[2]]);
            *vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
        }
    }
    let mut out: Vec<(i64, usize, f64, bool)> = comp
        .values()
        .map(|(faces, vol, closed)| {
            let xs: Vec<f64> = faces.iter().flat_map(|&f| fs[f].iter().map(|&i| vs[i][0])).collect();
            let (lo, hi) = xs.iter().fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
            (((lo + hi) / 2.0 / 4.0).round() as i64, faces.len(), *vol, *closed)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    out
}

fn decimate(dir: &Path, inp: &Path, name: &str, n: usize, extra: &[&str]) -> (Output, PathBuf) {
    let out = dir.join(name);
    let nn = n.to_string();
    let mut args = vec!["decimate", s(inp), "-o", s(&out), "--target-faces", nn.as_str()];
    args.extend_from_slice(extra);
    (run(&args), out)
}

fn json_ok(o: &Output) -> Value {
    assert!(o.status.success(), "exit {:?}\nstderr: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).expect("stdout is JSON")
}

/// FYM-BH1: a written mesh that misses its budget exits 4 (`budget_missed`); 0 when it meets it
fn json_written(o: &Output) -> Value {
    let j: Value = serde_json::from_slice(&o.stdout).expect("stdout is JSON");
    let want = if j.get("budget_missed") == Some(&Value::Bool(true)) { 4 } else { 0 };
    assert_eq!(o.status.code(), Some(want), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    j
}

#[test]
fn dc3_cli_keep_components_keeps_every_torus() {
    let dir = test_dir("keep");
    for n in [3usize, 8] {
        let inp = dir.join(format!("tori{n}.obj"));
        write_tori(&inp, n);
        // the default deleted tori on this input (FYM-DC2) until the recovery's volume limit (FYM-FIX295)
        let (o, out) = decimate(&dir, &inp, &format!("def{n}.obj"), 4, &[]);
        let j = json_written(&o);
        assert!(j.get("keep_components").is_none() && j["qem"].get("keep_components").is_none(), "{j}");
        let slots: std::collections::BTreeSet<i64> = components(&out).iter().map(|c| c.0).collect();
        assert_eq!(slots, (0..n as i64).collect(), "the default keeps every torus (FYM-FIX295)");

        let (o, out) = decimate(&dir, &inp, &format!("keep{n}.obj"), 4, &["--keep-components", "--allow-volume-loss"]);
        let j = json_written(&o);
        let comps = components(&out);
        let slots: std::collections::BTreeSet<i64> = comps.iter().map(|c| c.0).collect();
        assert_eq!(slots, (0..n as i64).collect(), "every torus has a component in the written mesh: {comps:?}");
        for &(slot, f, v, closed) in &comps {
            assert!(f >= 4 && v > 0.0 && closed, "torus {slot}: faces {f} volume {v} closed {closed}");
        }
        let faces: usize = comps.iter().map(|c| c.1).sum();
        let kc = &j["keep_components"];
        assert_eq!(j["qem"]["keep_components"], true, "{j}");
        assert_eq!(kc["closed_parts_in"], n, "{kc}");
        assert_eq!(kc["closed_parts_out"], n, "{kc}");
        assert_eq!(kc["closed_parts_out_closed"], n, "{kc}");
        assert_eq!(kc["closed_parts_out_sign_lost"], 0, "{kc}");
        assert_eq!(kc["faces_out"], faces, "{kc}");
        assert_eq!(j["stats"]["faces_out"], faces);
        assert_eq!(kc["target_faces"], 4);
        assert_eq!(kc["target_met"], false, "{kc}");
        assert!(kc["refused_empties_part"].as_u64().unwrap() > 0, "{kc}");
        assert!(String::from_utf8_lossy(&o.stderr).contains("target_faces 4 not reached"), "the unmet budget is announced");
        assert_eq!(o.status.code(), Some(4), "FYM-BH1: the unmet budget exits 4 with the mesh written");
        assert_eq!(j["budget_missed"], true, "{j}");
        assert_eq!(kc["output_check"]["parts_checked"], n, "{kc}");
        assert_eq!(j["watertight_check"]["watertight"], true);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dc3_cli_feasible_control_is_byte_identical() {
    let dir = test_dir("feasible");
    let inp = dir.join("tori3.obj");
    write_tori(&inp, 3);
    let (o0, p0) = decimate(&dir, &inp, "a.obj", 192, &[]);
    let (o1, p1) = decimate(&dir, &inp, "b.obj", 192, &["--keep-components"]);
    json_ok(&o0);
    let j = json_ok(&o1);
    assert_eq!(std::fs::read(&p0).unwrap(), std::fs::read(&p1).unwrap(), "a feasible budget is unchanged by the guard");
    assert_eq!(j["keep_components"]["target_met"], true);
    assert_eq!(j["keep_components"]["closed_parts_out"], 3);
    assert_eq!(j["keep_components"]["refused_empties_part"], 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dc3_cli_keep_components_refuses_unsupported_modes() {
    let dir = test_dir("refuse");
    let inp = dir.join("tori3.obj");
    write_tori(&inp, 3);
    let side = dir.join("side.json");
    std::fs::write(&side, r#"{"version":1}"#).unwrap();
    let w = dir.join("w.json");
    std::fs::write(&w, "{}").unwrap();
    let cases: Vec<(&str, Vec<&str>)> = vec![
        ("--stall-recovery off", vec!["--stall-recovery", "off"]),
        ("--work", vec!["--work", "{}"]),
        ("--weights", vec!["--weights", s(&w)]),
        ("--controls", vec!["--controls", s(&side)]),
        ("--prepass", vec!["--prepass", "on"]),
    ];
    for (i, (what, extra)) in cases.iter().enumerate() {
        let mut e = extra.clone();
        e.push("--keep-components");
        let (o, out) = decimate(&dir, &inp, &format!("r{i}.obj"), 4, &e);
        assert_eq!(o.status.code(), Some(2), "{what}: must be refused (exit 2), not ignored");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("--keep-components") && err.contains(what), "{what}: {err}");
        assert!(!out.exists(), "{what}: nothing written");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
