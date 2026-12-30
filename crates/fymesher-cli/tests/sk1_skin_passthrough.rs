//! FYM-SK1: `run --attributes` carries a glTF skin (JOINTS_0 / WEIGHTS_0 [+ _1], the skin with its inverse bind
//! matrices, the node hierarchy, the animations) through weld and decimate; the posed output equals the posed input;
//! hostile skins exit 2 with one line or are repaired with a note; inputs without a skin are unaffected.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("sk1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["120", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

fn glb_bytes(js: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut o = Vec::new();
    o.extend_from_slice(b"glTF");
    o.extend_from_slice(&2u32.to_le_bytes());
    o.extend_from_slice(&(total as u32).to_le_bytes());
    o.extend_from_slice(&(j.len() as u32).to_le_bytes());
    o.extend_from_slice(b"JSON");
    o.extend_from_slice(&j);
    o.extend_from_slice(&(b.len() as u32).to_le_bytes());
    o.extend_from_slice(b"BIN\0");
    o.extend_from_slice(&b);
    o
}

fn read_glb(p: &Path) -> (Value, Vec<u8>) {
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[0..4], b"glTF");
    let jl = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let js: Value = serde_json::from_slice(&b[20..20 + jl]).unwrap();
    let rest = &b[20 + jl..];
    let bin = if rest.len() >= 8 { rest[8..].to_vec() } else { Vec::new() };
    (js, bin)
}

/// Accessor `i` as f64 rows (FLOAT / UNSIGNED_BYTE / UNSIGNED_SHORT / UNSIGNED_INT, tightly packed or strided).
fn acc(js: &Value, bin: &[u8], i: usize) -> Vec<Vec<f64>> {
    let a = &js["accessors"][i];
    let n = match a["type"].as_str().unwrap() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        t => panic!("{t}"),
    };
    let ct = a["componentType"].as_u64().unwrap();
    let cs = match ct {
        5121 => 1,
        5123 => 2,
        5125 | 5126 => 4,
        _ => panic!("{ct}"),
    };
    let v = &js["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
    let start = v["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = v["byteStride"].as_u64().map_or(n * cs, |s| s as usize);
    let norm = a["normalized"].as_bool().unwrap_or(false);
    (0..a["count"].as_u64().unwrap() as usize)
        .map(|k| {
            (0..n)
                .map(|c| {
                    let at = start + k * stride + c * cs;
                    let x = match ct {
                        5121 => bin[at] as f64,
                        5123 => u16::from_le_bytes(bin[at..at + 2].try_into().unwrap()) as f64,
                        5125 => u32::from_le_bytes(bin[at..at + 4].try_into().unwrap()) as f64,
                        _ => f32::from_le_bytes(bin[at..at + 4].try_into().unwrap()) as f64,
                    };
                    match (norm, ct) {
                        (true, 5121) => x / 255.0,
                        (true, 5123) => x / 65535.0,
                        _ => x,
                    }
                })
                .collect()
        })
        .collect()
}

type M4 = [[f64; 4]; 4]; // column-major m[col][row]

fn mul(a: &M4, b: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            c[col][row] = (0..4).map(|k| a[k][row] * b[col][k]).sum();
        }
    }
    c
}

fn node_local(n: &Value, rot_override: Option<[f64; 4]>) -> M4 {
    if let Some(m) = n.get("matrix") {
        let f: Vec<f64> = m.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        return std::array::from_fn(|c| std::array::from_fn(|r| f[4 * c + r]));
    }
    let g = |k: &str, d: &[f64]| -> Vec<f64> { n.get(k).map_or(d.to_vec(), |v| v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()) };
    let t = g("translation", &[0.0; 3]);
    let q = rot_override.map_or_else(|| g("rotation", &[0.0, 0.0, 0.0, 1.0]), |q| q.to_vec());
    let s = g("scale", &[1.0; 3]);
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
        [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
        [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]; // r[col][row]
    let mut m = [[0.0; 4]; 4];
    for c in 0..3 {
        for row in 0..3 {
            m[c][row] = r[c][row] * s[c];
        }
    }
    m[3] = [t[0], t[1], t[2], 1.0];
    m
}

/// World matrices with node `rot_node` rotated by `rot` (the fixture's animation at t = 1).
fn worlds(js: &Value, rot: Option<(usize, [f64; 4])>) -> Vec<M4> {
    let nodes = js["nodes"].as_array().unwrap();
    let mut parent = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in n.get("children").and_then(Value::as_array).into_iter().flatten() {
            parent[c.as_u64().unwrap() as usize] = Some(i);
        }
    }
    let local: Vec<M4> = nodes.iter().enumerate().map(|(i, n)| node_local(n, rot.filter(|r| r.0 == i).map(|r| r.1))).collect();
    (0..nodes.len())
        .map(|mut i| {
            let mut m = local[i];
            while let Some(p) = parent[i] {
                m = mul(&local[p], &m);
                i = p;
            }
            m
        })
        .collect()
}

/// Posed vertices (linear blend skinning, glTF 2.0 3.7.3) of every skinned primitive, or world-transformed positions.
fn posed(js: &Value, bin: &[u8], rot: Option<(usize, [f64; 4])>) -> Vec<[f64; 3]> {
    let w = worlds(js, rot);
    let mut out = Vec::new();
    for (ni, n) in js["nodes"].as_array().unwrap().iter().enumerate() {
        let Some(mi) = n.get("mesh").and_then(Value::as_u64) else { continue };
        for p in js["meshes"][mi as usize]["primitives"].as_array().unwrap() {
            let at = &p["attributes"];
            let pos = acc(js, bin, at["POSITION"].as_u64().unwrap() as usize);
            let mats: Option<Vec<M4>> = n.get("skin").and_then(Value::as_u64).map(|si| {
                let sk = &js["skins"][si as usize];
                let joints: Vec<usize> = sk["joints"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let ibm: Vec<M4> = match sk.get("inverseBindMatrices").and_then(Value::as_u64) {
                    Some(i) => acc(js, bin, i as usize).iter().map(|f| std::array::from_fn(|c| std::array::from_fn(|r| f[4 * c + r]))).collect(),
                    None => vec![std::array::from_fn(|c| std::array::from_fn(|r| if c == r { 1.0 } else { 0.0 })); joints.len()],
                };
                joints.iter().zip(&ibm).map(|(&j, b)| mul(&w[j], b)).collect()
            });
            let mut infl: Vec<Vec<(usize, f64)>> = vec![Vec::new(); pos.len()];
            let mut set = 0;
            while let (Some(j), Some(wt)) = (at.get(format!("JOINTS_{set}")).and_then(Value::as_u64), at.get(format!("WEIGHTS_{set}")).and_then(Value::as_u64)) {
                let (jj, ww) = (acc(js, bin, j as usize), acc(js, bin, wt as usize));
                for v in 0..pos.len() {
                    for k in 0..4 {
                        infl[v].push((jj[v][k] as usize, ww[v][k]));
                    }
                }
                set += 1;
            }
            for (v, p) in pos.iter().enumerate() {
                let h = [p[0], p[1], p[2], 1.0];
                let app = |m: &M4| -> [f64; 3] { std::array::from_fn(|r| (0..4).map(|c| m[c][r] * h[c]).sum()) };
                let q = match &mats {
                    Some(ms) => {
                        let mut s = [0.0; 3];
                        for &(j, wt) in &infl[v] {
                            if wt != 0.0 {
                                let x = app(&ms[j]);
                                for k in 0..3 {
                                    s[k] += wt * x[k];
                                }
                            }
                        }
                        s
                    }
                    None => app(&w[ni]),
                };
                out.push(q);
            }
        }
    }
    out
}

const BEND: [f64; 4] = [0.0, 0.0, std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2]; // 90 deg about z

/// A 3 x 9 vertex strip along +y (32 faces), mesh node 0 translated by (10, 0, 0) and scaled 2 (its transform is
/// ignored by skinning: the output must still pose identically), joints: node 1 (root, at the origin) and node 2
/// (elbow, y = 4, child of 1); weights blend between y = 3 and y = 5; inverse bind matrices; one animation rotating
/// the elbow by 90 deg about z (t 0 -> 1). `mutate` edits the JSON (and may append to the BIN via the returned
/// closure-free path: use `extra_bin`).
fn fixture(mutate: &dyn Fn(&mut Value, &mut Vec<u8>)) -> (Value, Vec<u8>) {
    let (nx, ny) = (3usize, 9usize);
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accs = Vec::new();
    let mut push = |bin: &mut Vec<u8>, bytes: &[u8], acc_json: Value| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let from = bin.len();
        bin.extend_from_slice(bytes);
        views.push(json!({"buffer": 0, "byteOffset": from, "byteLength": bytes.len()}));
        let mut a = acc_json;
        a["bufferView"] = (views.len() - 1).into();
        accs.push(a);
        accs.len() - 1
    };
    let f32b = |xs: &[f32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (mut pos, mut j0, mut w0, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for y in 0..ny {
        for x in 0..nx {
            pos.extend_from_slice(&[x as f32 * 0.5, y as f32, 0.1 * (x as f32) * (y as f32 * 0.7).sin()]);
            let t = ((y as f32 - 3.0) / 2.0).clamp(0.0, 1.0);
            j0.extend_from_slice(&[0u16, 1, 0, 0]);
            w0.extend_from_slice(&[1.0 - t, t, 0.0, 0.0]);
        }
    }
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            let a = (y * nx + x) as u32;
            let (b, c, d) = (a + 1, a + nx as u32, a + nx as u32 + 1);
            idx.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    let n = (nx * ny) as u64;
    let p_acc = push(&mut bin, &f32b(&pos), json!({"componentType": 5126, "count": n, "type": "VEC3", "min": [0.0, 0.0, -1.0], "max": [1.0, 8.0, 1.0]}));
    let j_acc = push(&mut bin, &j0.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), json!({"componentType": 5123, "count": n, "type": "VEC4"}));
    let w_acc = push(&mut bin, &f32b(&w0), json!({"componentType": 5126, "count": n, "type": "VEC4"}));
    let i_acc = push(&mut bin, &idx.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), json!({"componentType": 5125, "count": idx.len(), "type": "SCALAR"}));
    // IBM: root identity, elbow translate(0, -4, 0)
    let ibm: Vec<f32> = [[1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.], [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., -4., 0., 1.]].concat();
    let ibm_acc = push(&mut bin, &f32b(&ibm), json!({"componentType": 5126, "count": 2, "type": "MAT4"}));
    let t_acc = push(&mut bin, &f32b(&[0.0, 1.0]), json!({"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]}));
    let r_acc = push(&mut bin, &f32b(&[0.0, 0.0, 0.0, 1.0, BEND[0] as f32, BEND[1] as f32, BEND[2] as f32, BEND[3] as f32]), json!({"componentType": 5126, "count": 2, "type": "VEC4"}));
    let mut js = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "strip", "mesh": 0, "skin": 0, "translation": [10.0, 0.0, 0.0], "scale": [2.0, 2.0, 2.0]},
            {"name": "root", "children": [2]},
            {"name": "elbow", "translation": [0.0, 4.0, 0.0]}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc}, "indices": i_acc, "mode": 4}]}],
        "skins": [{"joints": [1, 2], "skeleton": 1, "inverseBindMatrices": ibm_acc, "name": "rig"}],
        "animations": [{"name": "bend", "samplers": [{"input": t_acc, "output": r_acc, "interpolation": "LINEAR"}], "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]}],
        "buffers": [{"byteLength": 0}],
        "bufferViews": views,
        "accessors": accs
    });
    mutate(&mut js, &mut bin);
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    js["buffers"][0]["byteLength"] = bin.len().into();
    (js, bin)
}

fn write_fixture(d: &Path, mutate: &dyn Fn(&mut Value, &mut Vec<u8>)) -> PathBuf {
    let (js, bin) = fixture(mutate);
    let p = d.join("in.glb");
    std::fs::write(&p, glb_bytes(&js, &bin)).unwrap();
    p
}

fn recipe(d: &Path, steps: &str) -> PathBuf {
    let p = d.join("r.json");
    std::fs::write(&p, format!(r#"{{"recipe":1,"id":"sk1","load":{{"weld":{{"mode":"raw"}}}},"steps":[{steps}]}}"#)).unwrap();
    p
}

const WELD: &str = r#"{"do":"run","id":"c","module":"clean.t210","params":{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"seal":false,"passes":1}}"#;

fn run_attrs(d: &Path, inp: &Path, steps: &str) -> (Output, PathBuf) {
    let rec = recipe(d, steps);
    let out = d.join("out");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    (r, out)
}

fn max_posed_err(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    // every vertex of b against its nearest vertex of a (the fixture's vertices are 0.5 apart)
    b.iter()
        .map(|q| a.iter().map(|p| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()).fold(f64::INFINITY, f64::min))
        .fold(0.0, f64::max)
}

#[test]
fn sk1_weld_round_trip_keeps_the_skin_and_poses_identically() {
    let d = test_dir("rt");
    let inp = write_fixture(&d, &|_, _| {});
    let (r, out) = run_attrs(&d, &inp, &format!(r#"{WELD},{{"do":"save","path":"out.glb"}}"#));
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(rep["skin"], json!({"joints": 2, "influence_sets": 1, "animations": 1}), "{rep}");
    let (ji, bi) = read_glb(&inp);
    let (jo, bo) = read_glb(&out.join("out.glb"));
    assert_eq!(jo["skins"].as_array().unwrap().len(), 1);
    assert_eq!(jo["skins"][0]["joints"], json!([1, 2]));
    assert_eq!(jo["skins"][0]["skeleton"], json!(1));
    assert_eq!(jo["animations"][0]["channels"][0]["target"], json!({"node": 2, "path": "rotation"}));
    let mesh_node = jo["nodes"].as_array().unwrap().iter().position(|n| n.get("mesh").is_some()).unwrap();
    assert_eq!(jo["nodes"][mesh_node]["skin"], json!(0));
    assert!(jo["scenes"][0]["nodes"].as_array().unwrap().contains(&json!(mesh_node)));
    assert!(jo["nodes"][0].get("mesh").is_none() && jo["nodes"][0].get("skin").is_none());
    for rot in [None, Some((2usize, BEND))] {
        let (pi, po) = (posed(&ji, &bi, rot), posed(&jo, &bo, rot));
        assert_eq!(po.len(), pi.len());
        let e = max_posed_err(&pi, &po);
        assert!(e < 1e-5 * 8.0, "posed error {e} at {rot:?}");
    }
    // weights sum to 1, joints in range
    let p = &jo["meshes"][0]["primitives"][0]["attributes"];
    let ww = acc(&jo, &bo, p["WEIGHTS_0"].as_u64().unwrap() as usize);
    let jj = acc(&jo, &bo, p["JOINTS_0"].as_u64().unwrap() as usize);
    assert!(ww.iter().all(|w| (w.iter().sum::<f64>() - 1.0).abs() < 1e-6));
    assert!(jj.iter().flatten().all(|&j| j < 2.0));
    // the output loads again with its skin, and a second round trip keeps the posed mesh
    let d2 = test_dir("rt2");
    let (r2, out2) = run_attrs(&d2, &out.join("out.glb"), r#"{"do":"save","path":"out.glb"}"#);
    assert!(r2.status.success(), "{}", String::from_utf8_lossy(&r2.stderr));
    let (j2, b2) = read_glb(&out2.join("out.glb"));
    assert!(max_posed_err(&pi_of(&ji, &bi), &posed(&j2, &b2, Some((2, BEND)))) < 8e-5);
}

fn pi_of(js: &Value, bin: &[u8]) -> Vec<[f64; 3]> {
    posed(js, bin, Some((2, BEND)))
}

#[test]
fn sk1_decimate_keeps_valid_influences_and_skin_weight_is_reported() {
    for sw in ["0", "1.0"] {
        let d = test_dir(&format!("dec{sw}"));
        let inp = write_fixture(&d, &|_, _| {});
        let steps = format!(
            r#"{WELD},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":12,"attributes":{{"skin_weight":{sw}}}}}}},{{"do":"save","path":"out.glb"}}"#
        );
        let (r, out) = run_attrs(&d, &inp, &steps);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
        assert!(rep["faces"].as_u64().unwrap() <= 32);
        let reported = rep["decimate"][0]["attributes"].get("skin_weight").cloned();
        if sw == "0" {
            assert_eq!(reported, None);
        } else {
            assert_eq!(reported, Some(json!(1.0)));
        }
        let (jo, bo) = read_glb(&out.join("out.glb"));
        let p = &jo["meshes"][0]["primitives"][0]["attributes"];
        let ww = acc(&jo, &bo, p["WEIGHTS_0"].as_u64().unwrap() as usize);
        let jj = acc(&jo, &bo, p["JOINTS_0"].as_u64().unwrap() as usize);
        assert!(ww.iter().all(|w| (w.iter().sum::<f64>() - 1.0).abs() < 1e-6 && w.iter().all(|x| *x >= 0.0)));
        assert!(jj.iter().flatten().all(|&j| j < 2.0));
        // every output vertex keeps the influences of an input vertex at a kept position (gltfpack: the kept vertex
        // carries them): a vertex at mesh y <= 2 is bound to the root only, y >= 6 to the elbow only (the mesh node's
        // scale 2 is baked: world y = 2 x mesh y)
        let pos = acc(&jo, &bo, p["POSITION"].as_u64().unwrap() as usize);
        for (k, q) in pos.iter().enumerate() {
            let y = q[1] / 2.0;
            if y <= 2.0 + 1e-6 {
                assert!(jj[k][0] == 0.0 && (ww[k][0] - 1.0).abs() < 1e-6, "vertex at y={y}: {:?} {:?}", jj[k], ww[k]);
            }
            if y >= 6.0 - 1e-6 {
                assert!(jj[k][0] == 1.0 && (ww[k][0] - 1.0).abs() < 1e-6, "vertex at y={y}: {:?} {:?}", jj[k], ww[k]);
            }
        }
    }
}

#[test]
fn sk1_skin_weight_range_is_checked() {
    let d = test_dir("swrange");
    let inp = write_fixture(&d, &|_, _| {});
    for bad in ["-1", "1e9", "\"x\""] {
        let steps = format!(r#"{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":12,"attributes":{{"skin_weight":{bad}}}}}}},{{"do":"save","path":"out.glb"}}"#);
        let (r, _) = run_attrs(&d, &inp, &steps);
        assert_eq!(r.status.code(), Some(2), "{bad}: {}", String::from_utf8_lossy(&r.stderr));
        assert!(String::from_utf8_lossy(&r.stderr).contains("skin_weight"), "{}", String::from_utf8_lossy(&r.stderr));
    }
}

fn set_vec4_f32(js: &Value, bin: &mut [u8], acc_i: usize, v: usize, vals: [f32; 4]) {
    let view = &js["bufferViews"][js["accessors"][acc_i]["bufferView"].as_u64().unwrap() as usize];
    let at = view["byteOffset"].as_u64().unwrap() as usize + 16 * v;
    for (k, x) in vals.iter().enumerate() {
        bin[at + 4 * k..at + 4 * k + 4].copy_from_slice(&x.to_le_bytes());
    }
}

fn set_vec4_u16(js: &Value, bin: &mut [u8], acc_i: usize, v: usize, vals: [u16; 4]) {
    let view = &js["bufferViews"][js["accessors"][acc_i]["bufferView"].as_u64().unwrap() as usize];
    let at = view["byteOffset"].as_u64().unwrap() as usize + 8 * v;
    for (k, x) in vals.iter().enumerate() {
        bin[at + 2 * k..at + 2 * k + 2].copy_from_slice(&x.to_le_bytes());
    }
}

#[test]
fn sk1_hostile_skins_exit_2_with_one_line_and_write_nothing() {
    type Mutate = Box<dyn Fn(&mut Value, &mut Vec<u8>)>;
    let cases: Vec<(&str, Mutate, &str)> = vec![
        ("joint_oob", Box::new(|js, bin| set_vec4_u16(js, bin, 1, 4, [7, 0, 0, 0])), "joint index 7 >= 2"),
        ("zero_weights", Box::new(|js, bin| set_vec4_f32(js, bin, 2, 4, [0.0; 4])), "all skin weights 0"),
        ("negative", Box::new(|js, bin| set_vec4_f32(js, bin, 2, 4, [1.5, -0.5, 0.0, 0.0])), "negative"),
        ("nan", Box::new(|js, bin| set_vec4_f32(js, bin, 2, 4, [f32::NAN, 0.0, 0.0, 0.0])), "NaN"),
        ("joints_float", Box::new(|js, _| js["accessors"][1]["componentType"] = 5126.into()), "JOINTS_0 accessor"),
        ("ibm_count", Box::new(|js, _| js["accessors"][4]["count"] = 1.into()), "inverse bind matrices"),
    ];
    for (tag, m, want) in cases {
        let d = test_dir(&format!("hostile_{tag}"));
        let inp = write_fixture(&d, m.as_ref());
        let (r, out) = run_attrs(&d, &inp, r#"{"do":"save","path":"out.glb"}"#);
        let err = String::from_utf8_lossy(&r.stderr).to_string();
        assert_eq!(r.status.code(), Some(2), "{tag}: {err}");
        assert!(err.contains(want), "{tag}: {err}");
        assert_eq!(err.trim_end().lines().count(), 1, "{tag}: {err}");
        assert!(!out.join("out.glb").exists(), "{tag}");
    }
}

#[test]
fn sk1_repairs_are_documented_notes() {
    // weights not normalised -> renormalised; no inverseBindMatrices -> identity (glTF default)
    let d = test_dir("repair");
    let inp = write_fixture(&d, &|js, bin| {
        for v in 0..27 {
            let view = &js["bufferViews"][js["accessors"][2]["bufferView"].as_u64().unwrap() as usize];
            let at = view["byteOffset"].as_u64().unwrap() as usize + 16 * v;
            for k in 0..4 {
                let x = f32::from_le_bytes(bin[at + 4 * k..at + 4 * k + 4].try_into().unwrap()) * 2.0;
                bin[at + 4 * k..at + 4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
        js["skins"][0].as_object_mut().unwrap().remove("inverseBindMatrices");
    });
    let (r, out) = run_attrs(&d, &inp, r#"{"do":"save","path":"out.glb"}"#);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
    let notes: Vec<&str> = rep["notes"].as_array().unwrap().iter().map(|n| n.as_str().unwrap()).collect();
    assert!(notes.iter().any(|n| n.contains("skin weights of 27 vertices renormalised")), "{notes:?}");
    assert!(notes.iter().any(|n| n.contains("no inverseBindMatrices")), "{notes:?}");
    let (jo, bo) = read_glb(&out.join("out.glb"));
    let p = &jo["meshes"][0]["primitives"][0]["attributes"];
    let ww = acc(&jo, &bo, p["WEIGHTS_0"].as_u64().unwrap() as usize);
    assert!(ww.iter().all(|w| (w.iter().sum::<f64>() - 1.0).abs() < 1e-6));
    // identity IBMs on the input + baked node transform: output IBMs are W^-1 and pose like the input with normalised
    // weights (the doubled-weight input itself poses at twice the blend, so the reference is the same fixture with
    // only the inverse bind matrices removed)
    let dref = test_dir("repair_ref");
    let refp = write_fixture(&dref, &|js, _| {
        js["skins"][0].as_object_mut().unwrap().remove("inverseBindMatrices");
    });
    let (ji, bi) = read_glb(&refp);
    assert!(max_posed_err(&posed(&ji, &bi, Some((2, BEND))), &posed(&jo, &bo, Some((2, BEND)))) < 8e-5);
}

#[test]
fn sk1_eight_influences_are_carried_as_joints_1() {
    let d = test_dir("eight");
    let inp = write_fixture(&d, &|js, bin| {
        // JOINTS_1 / WEIGHTS_1 on every vertex: 4 more influences of the same two joints (split weights)
        let n = 27usize;
        let jv: Vec<u8> = (0..n).flat_map(|_| [1u16, 0, 0, 0]).flat_map(|x| x.to_le_bytes()).collect();
        let wv: Vec<u8> = (0..n).flat_map(|_| [0.0f32, 0.0, 0.0, 0.0]).flat_map(|x| x.to_le_bytes()).collect();
        for (bytes, ty) in [(jv, 5123), (wv, 5126)] {
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let from = bin.len();
            bin.extend_from_slice(&bytes);
            let views = js["bufferViews"].as_array_mut().unwrap();
            views.push(json!({"buffer": 0, "byteOffset": from, "byteLength": bytes.len()}));
            let v = views.len() - 1;
            let accs = js["accessors"].as_array_mut().unwrap();
            accs.push(json!({"bufferView": v, "componentType": ty, "count": n, "type": "VEC4"}));
        }
        let na = js["accessors"].as_array().unwrap().len();
        js["meshes"][0]["primitives"][0]["attributes"]["JOINTS_1"] = (na - 2).into();
        js["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_1"] = (na - 1).into();
        // vertex 13 (y = 4): weights 0.25 / 0.25 in set 0, 0.5 on joint 1 in set 1
        let w1 = na - 1;
        set_vec4_f32(js, bin, 2, 13, [0.25, 0.25, 0.0, 0.0]);
        set_vec4_f32(js, bin, w1, 13, [0.5, 0.0, 0.0, 0.0]);
    });
    let (r, out) = run_attrs(&d, &inp, &format!(r#"{WELD},{{"do":"save","path":"out.glb"}}"#));
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(rep["skin"]["influence_sets"], json!(2));
    let (jo, bo) = read_glb(&out.join("out.glb"));
    let p = &jo["meshes"][0]["primitives"][0]["attributes"];
    assert!(p.get("JOINTS_1").is_some() && p.get("WEIGHTS_1").is_some(), "{p}");
    let (ji, bi) = read_glb(&inp);
    assert!(max_posed_err(&posed(&ji, &bi, Some((2, BEND))), &posed(&jo, &bo, Some((2, BEND)))) < 8e-5);
}

#[test]
fn sk1_partial_skin_and_morph_targets_are_dropped_with_a_warning() {
    // a second, unskinned mesh node: the skin is dropped (a table is never partial), stated on stderr
    let d = test_dir("partial");
    let inp = write_fixture(&d, &|js, _| {
        js["nodes"].as_array_mut().unwrap().push(json!({"mesh": 1, "translation": [0.0, 0.0, 5.0]}));
        js["scenes"][0]["nodes"].as_array_mut().unwrap().push(json!(3));
        let prim = js["meshes"][0]["primitives"][0].clone();
        let mut p2 = prim.clone();
        p2["attributes"].as_object_mut().unwrap().retain(|k, _| k == "POSITION");
        p2["targets"] = json!([{"POSITION": 0}]);
        js["meshes"].as_array_mut().unwrap().push(json!({"primitives": [p2]}));
    });
    let (r, out) = run_attrs(&d, &inp, r#"{"do":"save","path":"out.glb"}"#);
    let err = String::from_utf8_lossy(&r.stderr).to_string();
    assert!(r.status.success(), "{err}");
    assert!(err.contains("warning: gltf: skin dropped: only 32 of 64 faces are skinned"), "{err}");
    assert!(err.contains("warning: gltf: morph targets of 1 primitive(s) dropped"), "{err}");
    let (jo, _) = read_glb(&out.join("out.glb"));
    assert!(jo.get("skins").is_none() && jo.get("animations").is_none());
    let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert!(rep.get("skin").is_none());
}

#[test]
fn sk1_obj_output_drops_the_skin_with_a_note() {
    let d = test_dir("obj");
    let inp = write_fixture(&d, &|_, _| {});
    let (r, _) = run_attrs(&d, &inp, r#"{"do":"save","path":"out.obj"}"#);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(String::from_utf8_lossy(&r.stderr).contains("warning: obj: skin"));
}

#[test]
fn sk1_without_attributes_the_skin_is_ignored_as_before() {
    // the default path reads POSITION only: same bytes as the same fixture with the skin removed
    let d = test_dir("noattrs");
    let inp = write_fixture(&d, &|_, _| {});
    let d2 = test_dir("noattrs_noskin");
    let inp2 = write_fixture(&d2, &|js, _| {
        js["nodes"][0].as_object_mut().unwrap().remove("skin");
        js["meshes"][0]["primitives"][0]["attributes"].as_object_mut().unwrap().retain(|k, _| k == "POSITION");
        js.as_object_mut().unwrap().remove("skins");
        js.as_object_mut().unwrap().remove("animations");
    });
    let mut outs = Vec::new();
    for (dd, i) in [(&d, &inp), (&d2, &inp2)] {
        let rec = recipe(dd, r#"{"do":"save","path":"out.glb"}"#);
        let out = dd.join("out");
        let r = run_cli(&["run", rec.to_str().unwrap(), i.to_str().unwrap(), "-o", out.to_str().unwrap()]);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        outs.push(std::fs::read(out.join("out.glb")).unwrap());
    }
    assert_eq!(outs[0], outs[1]);
}

#[test]
fn sk1_skin_weight_has_no_effect_without_a_skin() {
    let mut outs = Vec::new();
    for sw in ["", r#","attributes":{"skin_weight":1.0}"#] {
        let d = test_dir(&format!("noskin_sw{}", sw.len()));
        let inp = write_fixture(&d, &|js, _| {
            js["nodes"][0].as_object_mut().unwrap().remove("skin");
            js["meshes"][0]["primitives"][0]["attributes"].as_object_mut().unwrap().retain(|k, _| k == "POSITION");
            js.as_object_mut().unwrap().remove("skins");
            js.as_object_mut().unwrap().remove("animations");
        });
        let steps = format!(r#"{WELD},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":12{sw}}}}},{{"do":"save","path":"out.glb"}}"#);
        let (r, out) = run_attrs(&d, &inp, &steps);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        outs.push(std::fs::read(out.join("out.glb")).unwrap());
    }
    assert_eq!(outs[0], outs[1]);
}

fn push_acc(js: &mut Value, bin: &mut Vec<u8>, bytes: &[u8], acc_json: Value) -> usize {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let from = bin.len();
    bin.extend_from_slice(bytes);
    let views = js["bufferViews"].as_array_mut().unwrap();
    views.push(json!({"buffer": 0, "byteOffset": from, "byteLength": bytes.len()}));
    let v = views.len() - 1;
    let mut a = acc_json;
    a["bufferView"] = v.into();
    let accs = js["accessors"].as_array_mut().unwrap();
    accs.push(a);
    accs.len() - 1
}

#[test]
fn sk1v_eight_distinct_influences_preserve_joints1_and_pose() {
    let d = test_dir("eight_distinct");
    let inp = write_fixture(&d, &|js, bin| {
        // 8 distinct joints: nodes 1..=8 (mesh is node 0)
        js["nodes"] = json!([
            {"name": "strip", "mesh": 0, "skin": 0},
            {"name": "j0", "children": [2, 3, 4, 5, 6, 7, 8]},
            {"name": "j1", "translation": [0.0, 1.0, 0.0]},
            {"name": "j2", "translation": [0.0, 2.0, 0.0]},
            {"name": "j3", "translation": [0.0, 3.0, 0.0]},
            {"name": "j4", "translation": [1.0, 4.0, 0.0]},
            {"name": "j5", "translation": [0.0, 5.0, 2.0]},
            {"name": "j6", "translation": [-1.5, 6.0, 0.5]},
            {"name": "j7", "translation": [2.0, 7.0, -1.0]}
        ]);
        js["scenes"] = json!([{"nodes": [0, 1]}]);
        let n = 27usize;
        let j0_b: Vec<u8> = (0..n).flat_map(|_| [0u16, 1, 2, 3]).flat_map(u16::to_le_bytes).collect();
        let w0_b: Vec<u8> = (0..n).flat_map(|_| [0.25f32, 0.20, 0.15, 0.12]).flat_map(f32::to_le_bytes).collect();
        let j1_b: Vec<u8> = (0..n).flat_map(|_| [4u16, 5, 6, 7]).flat_map(u16::to_le_bytes).collect();
        let w1_b: Vec<u8> = (0..n).flat_map(|_| [0.10f32, 0.08, 0.06, 0.04]).flat_map(f32::to_le_bytes).collect();
        let id16 = [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.];
        let ibm_b: Vec<u8> = (0..8).flat_map(|_| id16).flat_map(f32::to_le_bytes).collect();
        let j0_a = push_acc(js, bin, &j0_b, json!({"componentType": 5123, "count": n, "type": "VEC4"}));
        let w0_a = push_acc(js, bin, &w0_b, json!({"componentType": 5126, "count": n, "type": "VEC4"}));
        let j1_a = push_acc(js, bin, &j1_b, json!({"componentType": 5123, "count": n, "type": "VEC4"}));
        let w1_a = push_acc(js, bin, &w1_b, json!({"componentType": 5126, "count": n, "type": "VEC4"}));
        let ibm_a = push_acc(js, bin, &ibm_b, json!({"componentType": 5126, "count": 8, "type": "MAT4"}));
        let at = js["meshes"][0]["primitives"][0]["attributes"].as_object_mut().unwrap();
        at.insert("JOINTS_0".into(), j0_a.into());
        at.insert("WEIGHTS_0".into(), w0_a.into());
        at.insert("JOINTS_1".into(), j1_a.into());
        at.insert("WEIGHTS_1".into(), w1_a.into());
        js["skins"] = json!([{"joints": [1, 2, 3, 4, 5, 6, 7, 8], "skeleton": 1, "inverseBindMatrices": ibm_a}]);
        js["animations"][0]["channels"][0]["target"]["node"] = 7.into(); // joint index 6 (in JOINTS_1!)
    });
    let (r, out) = run_attrs(&d, &inp, &format!(r#"{WELD},{{"do":"save","path":"out.glb"}}"#));
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (jo, bo) = read_glb(&out.join("out.glb"));
    let p = &jo["meshes"][0]["primitives"][0]["attributes"];
    let jj0 = acc(&jo, &bo, p["JOINTS_0"].as_u64().unwrap() as usize);
    let jj1 = acc(&jo, &bo, p["JOINTS_1"].as_u64().unwrap() as usize);
    let ww0 = acc(&jo, &bo, p["WEIGHTS_0"].as_u64().unwrap() as usize);
    let ww1 = acc(&jo, &bo, p["WEIGHTS_1"].as_u64().unwrap() as usize);
    for (((j0, j1), w0), w1) in jj0.iter().zip(&jj1).zip(&ww0).zip(&ww1) {
        assert_eq!(j0.as_slice(), &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(j1.as_slice(), &[4.0, 5.0, 6.0, 7.0], "JOINTS_1 must hold joints 4..=7");
        let sum: f64 = w0.iter().chain(w1).sum();
        assert!((sum - 1.0).abs() < 1e-6, "weight sum {sum}");
    }
    // Rotate node 7 (joint index 6, exclusively in JOINTS_1) and verify posed geometry matches input
    let (ji, bi) = read_glb(&inp);
    let err = max_posed_err(&posed(&ji, &bi, Some((7, BEND))), &posed(&jo, &bo, Some((7, BEND))));
    assert!(err < 1e-4, "posed error rotating JOINTS_1 joint: {err}");
}

#[test]
fn sk1v_more_than_eight_influences_drops_smallest_and_renormalises() {
    let d = test_dir("nine_trunc");
    let inp = write_fixture(&d, &|js, bin| {
        // 9 distinct joints: nodes 1..=9; input weights sum to 1.00 exact (8 * 0.12 + 0.04 = 1.00)
        js["nodes"] = json!([
            {"name": "strip", "mesh": 0, "skin": 0},
            {"name": "j0", "children": [2, 3, 4, 5, 6, 7, 8, 9]},
            {"name": "j1"}, {"name": "j2"}, {"name": "j3"}, {"name": "j4"},
            {"name": "j5"}, {"name": "j6"}, {"name": "j7"}, {"name": "j8"}
        ]);
        js["scenes"] = json!([{"nodes": [0, 1]}]);
        let n = 27usize;
        let j0_b: Vec<u8> = (0..n).flat_map(|_| [0u16, 1, 2, 3]).flat_map(u16::to_le_bytes).collect();
        let w0_b: Vec<u8> = (0..n).flat_map(|_| [0.12f32; 4]).flat_map(f32::to_le_bytes).collect();
        let j1_b: Vec<u8> = (0..n).flat_map(|_| [4u16, 5, 6, 7]).flat_map(u16::to_le_bytes).collect();
        let w1_b: Vec<u8> = (0..n).flat_map(|_| [0.12f32; 4]).flat_map(f32::to_le_bytes).collect();
        let j2_b: Vec<u8> = (0..n).flat_map(|_| [8u16, 0, 0, 0]).flat_map(u16::to_le_bytes).collect();
        let w2_b: Vec<u8> = (0..n).flat_map(|_| [0.04f32, 0.0, 0.0, 0.0]).flat_map(f32::to_le_bytes).collect();
        let j0_a = push_acc(js, bin, &j0_b, json!({"componentType": 5123, "count": n, "type": "VEC4"}));
        let w0_a = push_acc(js, bin, &w0_b, json!({"componentType": 5126, "count": n, "type": "VEC4"}));
        let j1_a = push_acc(js, bin, &j1_b, json!({"componentType": 5123, "count": n, "type": "VEC4"}));
        let w1_a = push_acc(js, bin, &w1_b, json!({"componentType": 5126, "count": n, "type": "VEC4"}));
        let j2_a = push_acc(js, bin, &j2_b, json!({"componentType": 5123, "count": n, "type": "VEC4"}));
        let w2_a = push_acc(js, bin, &w2_b, json!({"componentType": 5126, "count": n, "type": "VEC4"}));
        let at = js["meshes"][0]["primitives"][0]["attributes"].as_object_mut().unwrap();
        at.insert("JOINTS_0".into(), j0_a.into());
        at.insert("WEIGHTS_0".into(), w0_a.into());
        at.insert("JOINTS_1".into(), j1_a.into());
        at.insert("WEIGHTS_1".into(), w1_a.into());
        at.insert("JOINTS_2".into(), j2_a.into());
        at.insert("WEIGHTS_2".into(), w2_a.into());
        js["skins"] = json!([{"joints": [1, 2, 3, 4, 5, 6, 7, 8, 9], "skeleton": 1}]);
    });
    let (r, out) = run_attrs(&d, &inp, &format!(r#"{WELD},{{"do":"save","path":"out.glb"}}"#));
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
    let notes: Vec<&str> = rep["notes"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
    assert!(notes.iter().any(|n| n.contains("truncated to 8")), "{notes:?}");
    assert!(notes.iter().any(|n| n.contains("renormalised to sum 1")), "{notes:?}");
    let (jo, bo) = read_glb(&out.join("out.glb"));
    let p = &jo["meshes"][0]["primitives"][0]["attributes"];
    let ww0 = acc(&jo, &bo, p["WEIGHTS_0"].as_u64().unwrap() as usize);
    let ww1 = acc(&jo, &bo, p["WEIGHTS_1"].as_u64().unwrap() as usize);
    for (w0, w1) in ww0.iter().zip(&ww1) {
        let sum: f64 = w0.iter().chain(w1).sum();
        assert!((sum - 1.0).abs() < 1e-6, "weights must be renormalised after dropping smallest influence: sum={sum}");
        for &w in w0.iter().chain(w1) {
            assert!((w - 0.125).abs() < 1e-6, "expected 0.12/0.96 = 0.125, got {w}");
        }
    }
}

#[test]
fn sk1v_kept_endpoint_and_orphan_wedge_group_carry_kept_skin() {
    // 4-triangle fan over [0,1]x[0,1] around interior center (0.5, 0.5, 0), with 4 distinct materials (one per
    // triangle). Outer corners v0..v3 are bound to joint 0 (weight 1); interior center v4 is bound to joint 1 (weight 1).
    // With `protect_seams: false` and `target_faces: 2`, collapsing any spoke `(v_k, v4)` places at outer boundary
    // corner `v_k` (`da = 0 < db`), and BOTH surviving triangles have materials distinct from the two collapsed
    // triangles incident to `v_k`, so their wedge groups have NO live corner at `v_k` (`own == None`) and must inherit
    // `v_k`'s skin via `at_kept` (`joint 0, weight 1.0`). Kills both M1 (inverted endpoint) and M5 (dropped orphan skin).
    let d = test_dir("orphan_wedge");
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accs = Vec::new();
    let mut push = |bytes: &[u8], a: Value| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let from = bin.len();
        bin.extend_from_slice(bytes);
        views.push(json!({"buffer": 0, "byteOffset": from, "byteLength": bytes.len()}));
        let mut a = a;
        a["bufferView"] = (views.len() - 1).into();
        accs.push(a);
        accs.len() - 1
    };
    let corners = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let center = [0.5f32, 0.5, 0.0];
    let mut prims = Vec::new();
    for k in 0..4usize {
        let pos_f = [corners[k], corners[(k + 1) % 4], center];
        let pos_b: Vec<u8> = pos_f.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        let j_b: Vec<u8> = [[0u16, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]].iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        let w_b: Vec<u8> = [[1.0f32, 0.0, 0.0, 0.0]; 3].iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        let i_b: Vec<u8> = [0u32, 1, 2].iter().flat_map(|x| x.to_le_bytes()).collect();
        let pa = push(&pos_b, json!({"componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}));
        let ja = push(&j_b, json!({"componentType": 5123, "count": 3, "type": "VEC4"}));
        let wa = push(&w_b, json!({"componentType": 5126, "count": 3, "type": "VEC4"}));
        let ia = push(&i_b, json!({"componentType": 5125, "count": 3, "type": "SCALAR"}));
        prims.push(json!({"attributes": {"POSITION": pa, "JOINTS_0": ja, "WEIGHTS_0": wa}, "indices": ia, "material": k, "mode": 4}));
    }
    let js = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"mesh": 0, "skin": 0}, {"name": "j0", "children": [2]}, {"name": "j1"}],
        "meshes": [{"primitives": prims}],
        "materials": [{"name": "m0"}, {"name": "m1"}, {"name": "m2"}, {"name": "m3"}],
        "skins": [{"joints": [1, 2], "skeleton": 1}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": views,
        "accessors": accs
    });
    let inp = d.join("in.glb");
    std::fs::write(&inp, glb_bytes(&js, &bin)).unwrap();
    let steps = format!(
        r#"{WELD},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":2,"attributes":{{"protect_seams":false}}}}}},{{"do":"save","path":"out.glb"}}"#
    );
    let (r, out) = run_attrs(&d, &inp, &steps);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(rep["faces"], json!(2), "{rep}");
    let (jo, bo) = read_glb(&out.join("out.glb"));
    let out_prims = jo["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(out_prims.len(), 2);
    for pr in out_prims {
        let at = &pr["attributes"];
        let jj = acc(&jo, &bo, at["JOINTS_0"].as_u64().unwrap() as usize);
        let ww = acc(&jo, &bo, at["WEIGHTS_0"].as_u64().unwrap() as usize);
        for (j, w) in jj.iter().zip(&ww) {
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6, "dropped/unnormalised skin: {w:?}");
            assert_eq!(j[0], 0.0, "surviving outer corner must carry kept endpoint joint 0, got {j:?}");
            assert!((w[0] - 1.0).abs() < 1e-6, "expected weight 1.0 on joint 0, got {w:?}");
        }
    }
}

#[test]
fn sk1v_hostile_unpaired_joints_cycles_ibm_and_multi_instance() {
    type Mutate = Box<dyn Fn(&mut Value, &mut Vec<u8>)>;
    let err_cases: Vec<(&str, Mutate, &str)> = vec![
        (
            "joints0_no_weights0",
            Box::new(|js, _| {
                js["meshes"][0]["primitives"][0]["attributes"].as_object_mut().unwrap().remove("WEIGHTS_0");
            }),
            "JOINTS_0 without WEIGHTS_0",
        ),
        (
            "weights0_no_joints0",
            Box::new(|js, _| {
                js["meshes"][0]["primitives"][0]["attributes"].as_object_mut().unwrap().remove("JOINTS_0");
            }),
            "WEIGHTS_0 without JOINTS_0",
        ),
        (
            "joints1_no_weights1",
            Box::new(|js, bin| {
                let jb = vec![0u8; 27 * 8];
                let j1 = push_acc(js, bin, &jb, json!({"componentType": 5123, "count": 27, "type": "VEC4"}));
                js["meshes"][0]["primitives"][0]["attributes"]["JOINTS_1"] = j1.into();
            }),
            "JOINTS_1 without WEIGHTS_1",
        ),
        (
            "non_contiguous_joints2",
            Box::new(|js, bin| {
                let jb = vec![0u8; 27 * 8];
                let wb = vec![0u8; 27 * 16];
                let j2 = push_acc(js, bin, &jb, json!({"componentType": 5123, "count": 27, "type": "VEC4"}));
                let w2 = push_acc(js, bin, &wb, json!({"componentType": 5126, "count": 27, "type": "VEC4"}));
                js["meshes"][0]["primitives"][0]["attributes"]["JOINTS_2"] = j2.into();
                js["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_2"] = w2.into();
            }),
            "sets must be contiguous",
        ),
        (
            "disconnected_joint_cycle",
            Box::new(|js, _| {
                js["scenes"] = json!([{"nodes": [0]}]);
                js["nodes"][1]["children"] = json!([2]);
                js["nodes"][2]["children"] = json!([1]);
            }),
            "cycle in the node hierarchy",
        ),
        (
            "duplicate_joint_node",
            Box::new(|js, _| {
                js["skins"][0]["joints"] = json!([1, 1]);
            }),
            "more than once",
        ),
        (
            "ibm_wrong_type",
            Box::new(|js, _| {
                js["accessors"][4]["type"] = "VEC4".into();
            }),
            "MAT4 FLOAT",
        ),
        (
            "ibm_span_oob",
            Box::new(|js, bin| {
                js["accessors"][4]["byteOffset"] = (bin.len() + 64).into();
            }),
            "outside its buffer",
        ),
    ];
    for (tag, m, want) in err_cases {
        let d = test_dir(&format!("sk1v_h_{tag}"));
        let inp = write_fixture(&d, m.as_ref());
        let before = std::fs::read(&inp).unwrap();
        let (r, out) = run_attrs(&d, &inp, r#"{"do":"save","path":"out.glb"}"#);
        let err = String::from_utf8_lossy(&r.stderr).to_string();
        assert_eq!(r.status.code(), Some(2), "{tag}: {err}");
        assert!(err.contains(want), "{tag}: want '{want}', got '{err}'");
        assert_eq!(err.trim_end().lines().count(), 1, "{tag}: {err}");
        assert!(!out.join("out.glb").exists(), "{tag}");
        assert_eq!(std::fs::read(&inp).unwrap(), before, "{tag}: input modified");
    }

    // Skinned mesh instanced by two nodes with identical transforms -> warning + skin dropped cleanly
    let d_inst = test_dir("sk1v_inst_same_tf");
    let inp_inst = write_fixture(&d_inst, &|js, _| {
        let clone = js["nodes"][0].clone();
        js["nodes"].as_array_mut().unwrap().push(clone);
        let ni = js["nodes"].as_array().unwrap().len() - 1;
        js["scenes"][0]["nodes"].as_array_mut().unwrap().push(ni.into());
    });
    let (r_inst, out_inst) = run_attrs(&d_inst, &inp_inst, r#"{"do":"save","path":"out.glb"}"#);
    let err_inst = String::from_utf8_lossy(&r_inst.stderr).to_string();
    assert!(r_inst.status.success(), "{err_inst}");
    assert!(err_inst.contains("warning: gltf: skin dropped: a skinned mesh is instanced by more than one node"), "{err_inst}");
    let (jo_inst, _) = read_glb(&out_inst.join("out.glb"));
    assert!(jo_inst.get("skins").is_none());
}

#[test]
fn sk1v_content_hash_folds_skin_only_when_present_and_threads_are_deterministic() {
    use fymesher_core::asset::{Asset, Provenance, Surface};
    use fymesher_core::attrs::skin::{GltfSkinSource, SkinW};
    use fymesher_core::attrs::WedgeAttrs;
    use fymesher_core::TriMesh;
    use std::sync::Arc;

    let mesh = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
    );
    let base_w = WedgeAttrs {
        uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        ..Default::default()
    };
    let mut a = Asset::from_mesh(mesh.clone(), Provenance::Synthetic);
    let h_plain = a.content_hash();
    a.replace_surface_with_attrs(Surface::Tri(Arc::new(mesh.clone())), base_w.clone()).unwrap();
    let h_uv_only = a.content_hash();
    assert_ne!(h_uv_only, h_plain);

    let src = Arc::new(GltfSkinSource {
        sets: 1,
        skin: json!({"joints": [0, 1]}),
        n_joints: 2,
        ibm: vec![[0.0; 16]; 2],
        nodes: vec![json!({}), json!({})],
        roots: vec![0],
        animations: Vec::new(),
        accessors: Vec::new(),
    });
    let sw0 = SkinW {
        weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ..Default::default()
    };
    let mut w_skin = base_w.clone();
    w_skin.skin = vec![sw0; 3];
    w_skin.skin_src = Some(src);
    a.replace_surface_with_attrs(Surface::Tri(Arc::new(mesh.clone())), w_skin.clone()).unwrap();
    let h_skin0 = a.content_hash();
    assert_ne!(h_skin0, h_uv_only, "skin must fold into content_hash when present");

    let mut w_skin_j1 = w_skin.clone();
    w_skin_j1.skin[0].joints[0] = 1;
    a.replace_surface_with_attrs(Surface::Tri(Arc::new(mesh.clone())), w_skin_j1).unwrap();
    assert_ne!(a.content_hash(), h_skin0, "joint index change must alter content_hash");

    // Empty skin table again -> exact match with pre-skin UV-only hash
    a.replace_surface_with_attrs(Surface::Tri(Arc::new(mesh)), base_w).unwrap();
    assert_eq!(a.content_hash(), h_uv_only, "empty skin table must not alter content_hash");

    // 1 vs 16 threads determinism on skinned CLI decimate
    let d = test_dir("det_1v16");
    let inp = write_fixture(&d, &|_, _| {});
    let rec = recipe(
        &d,
        &format!(r#"{WELD},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":12}}}},{{"do":"save","path":"out.glb"}}"#),
    );
    let mut bytes = Vec::new();
    for (tag, th) in [("t1", "1"), ("t16a", "16"), ("t16b", "16")] {
        let out = d.join(tag);
        let r = Command::new("timeout")
            .args(["120", env!("CARGO_BIN_EXE_fymesher"), "run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"])
            .env("RAYON_NUM_THREADS", th)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        bytes.push(std::fs::read(out.join("out.glb")).unwrap());
    }
    assert_eq!(bytes[0], bytes[1], "1 thread vs 16 threads must be byte-identical");
    assert_eq!(bytes[1], bytes[2], "two 16-thread runs must be byte-identical");

    // Combination with newly merged seam_mode: "free" + normal_weight + skin_weight + stall_guard
    let d_free = test_dir("free_nw_sw_sg");
    let inp_free = write_fixture(&d_free, &|js, bin| {
        let mut uvs = Vec::new();
        let mut nrms = Vec::new();
        for y in 0..9usize {
            for x in 0..3usize {
                let u = if x == 2 { 0.8f32 } else { x as f32 * 0.25 };
                let v = y as f32 / 8.0;
                uvs.extend_from_slice(&u.to_le_bytes());
                uvs.extend_from_slice(&v.to_le_bytes());
                for c in [0.0f32, 0.0, 1.0] {
                    nrms.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        let uv_acc = push_acc(js, bin, &uvs, json!({"componentType": 5126, "count": 27, "type": "VEC2"}));
        let n_acc = push_acc(js, bin, &nrms, json!({"componentType": 5126, "count": 27, "type": "VEC3"}));
        js["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = uv_acc.into();
        js["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = n_acc.into();
    });
    let steps_free = format!(
        r#"{WELD},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":12,"stall_guard":true,"attributes":{{"seam_mode":"free","normal_weight":0.03,"skin_weight":0.1}}}}}},{{"do":"save","path":"out.glb"}}"#
    );
    let (r_free, out_free) = run_attrs(&d_free, &inp_free, &steps_free);
    assert!(r_free.status.success(), "{}", String::from_utf8_lossy(&r_free.stderr));
    let rep_free: Value = serde_json::from_slice(&r_free.stdout).unwrap();
    let ar = &rep_free["decimate"][0]["attributes"];
    assert_eq!(ar["seam_mode"], json!("free"), "{rep_free}");
    assert_eq!(ar["stall_guard"], json!(true), "{rep_free}");
    assert!((ar["normal_weight"].as_f64().unwrap() - 0.03).abs() < 1e-9, "{rep_free}");
    assert!((ar["skin_weight"].as_f64().unwrap() - 0.1).abs() < 1e-9, "{rep_free}");
    let (jo_free, bo_free) = read_glb(&out_free.join("out.glb"));
    assert!(jo_free.get("skins").is_some());
    let ww = acc(&jo_free, &bo_free, jo_free["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"].as_u64().unwrap() as usize);
    for w in &ww {
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6, "unnormalised weight in free mode: {w:?}");
    }
}

/// FYM-I10 overlap test (`FYM-A10v` path safety x `FYM-SK1v` glTF skin passthrough):
/// loading a skinned `.gltf` whose `images[].uri` (whether bound to a material, unreferenced without primitive
/// materials, or paired with morph targets) or external skin `buffers[].uri` leaves the input directory exits 2 with a
/// single line on stderr and writes nothing, while an inside-directory textured skinned `.gltf` carries both its skin
/// and embedded texture cleanly.
#[test]
fn i10_skinned_gltf_outside_image_uri_exits_2_one_line_nothing_written() {
    const PNG_1X1: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
        0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x00, 0x05, 0x00, 0x01, 0xff,
        0x89, 0x99, 0x3d, 0x1d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    let write_skinned_gltf = |ind: &Path, img_uri: &str, buf_uri: &str, bind_mat: bool, with_morph: bool| -> PathBuf {
        let (js, bin) = fixture(&|js, bin| {
            let mut uvs = Vec::with_capacity(27 * 8);
            for i in 0..27usize {
                let (u, v) = ((i % 3) as f32 * 0.5, (i / 3) as f32 / 8.0);
                uvs.extend_from_slice(&u.to_le_bytes());
                uvs.extend_from_slice(&v.to_le_bytes());
            }
            let uv_acc = push_acc(js, bin, &uvs, json!({"componentType": 5126, "count": 27, "type": "VEC2"}));
            js["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = uv_acc.into();
            js["images"] = json!([{"uri": img_uri}]);
            if bind_mat {
                js["textures"] = json!([{"source": 0}]);
                js["materials"] = json!([{"name": "rig_mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]);
                js["meshes"][0]["primitives"][0]["material"] = 0.into();
            }
            if with_morph {
                let deltas = vec![0u8; 27 * 12];
                let d_acc = push_acc(
                    js,
                    bin,
                    &deltas,
                    json!({"componentType": 5126, "count": 27, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}),
                );
                js["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION": d_acc}]);
            }
        });
        std::fs::write(ind.join("rig.bin"), &bin).unwrap();
        let mut js_ext = js;
        js_ext["buffers"][0]["uri"] = buf_uri.into();
        let gltf_path = ind.join("rig.gltf");
        std::fs::write(&gltf_path, serde_json::to_vec_pretty(&js_ext).unwrap()).unwrap();
        gltf_path
    };

    // 1. Positive control: skinned .gltf with inside-directory texture + external buffer carries skin and embeds image.
    {
        let d = test_dir("i10_ok");
        let ind = d.join("in");
        std::fs::create_dir_all(ind.join("tex")).unwrap();
        std::fs::write(ind.join("tex/skin.png"), PNG_1X1).unwrap();
        let inp = write_skinned_gltf(&ind, "tex/skin.png", "rig.bin", true, false);
        let steps = format!(
            r#"{WELD},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":16}}}},{{"do":"save","path":"out.glb"}}"#
        );
        let (r, out) = run_attrs(&d, &inp, &steps);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let (jo, _) = read_glb(&out.join("out.glb"));
        assert!(jo.get("skins").is_some() && jo.get("images").is_some(), "{jo}");
    }

    // 2. Hostile escaping image URIs (with material, without primitive material, and with morph targets) + escaping
    // external skin buffer URIs: every run exits 2, prints strictly 1 line on stderr, and creates 0 output files.
    let img_attacks: &[(&str, &str, bool, bool, &str)] = &[
        ("dotdot_mat", "../outside/secret.png", true, false, "'..' component"),
        ("dotdot_unmat_skin", "../outside/secret.png", false, false, "'..' component"),
        ("pct_dotdot_morph_skin", "%2E%2E%2Foutside/secret.png", true, true, "'..' component"),
        ("symlink_out_mat", "link_out.png", true, false, "through a symlink"),
        ("symlink_bounce_unmat", "tex_out/back/skin.png", false, false, "through a symlink"),
        ("enotdir_link_dot", "link_out.png/.", true, false, "through a symlink"),
        ("file_scheme_pct", "file%3A///etc/hostname", true, false, "scheme not supported"),
    ];
    for &(tag, bad_uri, bind_mat, with_morph, want) in img_attacks {
        let d = test_dir(&format!("i10_img_{tag}"));
        let ind = d.join("in");
        let outside = d.join("outside");
        std::fs::create_dir_all(ind.join("tex")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(ind.join("skin.png"), PNG_1X1).unwrap();
        std::fs::write(outside.join("secret.png"), PNG_1X1).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.join("secret.png"), ind.join("link_out.png")).unwrap();
            std::os::unix::fs::symlink(&outside, ind.join("tex_out")).unwrap();
            std::os::unix::fs::symlink(&ind, outside.join("back")).unwrap();
        }
        let inp = write_skinned_gltf(&ind, bad_uri, "rig.bin", bind_mat, with_morph);
        let rec_dec = recipe(
            &d,
            &format!(r#"{WELD},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":16}}}},{{"do":"save","path":"out.glb"}}"#),
        );
        for (mode, out_dir, extra) in [
            ("embed", d.join("out_emb"), &[][..]),
            ("link", ind.clone(), &["--link-images"][..]),
        ] {
            let mut args = vec!["run", rec_dec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_dir.to_str().unwrap(), "--attributes"];
            args.extend_from_slice(extra);
            let r = run_cli(&args);
            let err = String::from_utf8_lossy(&r.stderr);
            assert_eq!(r.status.code(), Some(2), "{tag}/{mode}: {err}");
            assert_eq!(err.trim_end().lines().count(), 1, "{tag}/{mode} must be 1 line: {err}");
            assert!(err.contains(want), "{tag}/{mode}: want {want:?} in {err}");
            assert!(!out_dir.join("out.glb").exists(), "{tag}/{mode}: output written on refusal");
            if out_dir != ind {
                assert!(!out_dir.exists(), "{tag}/{mode}: output directory created on refusal");
            }
        }
    }

    #[cfg(unix)]
    for (tag, bad_buf, want) in [
        ("buf_symlink_bounce", "tex_out/back/rig.bin", "through a symlink"),
        ("buf_enotdir_link_dot", "link_buf_out.bin/.", "through a symlink"),
    ] {
        let d = test_dir(&format!("i10_{tag}"));
        let ind = d.join("in");
        let outside = d.join("outside");
        std::fs::create_dir_all(ind.join("tex")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(ind.join("tex/skin.png"), PNG_1X1).unwrap();
        let inp = write_skinned_gltf(&ind, "tex/skin.png", bad_buf, true, false);
        std::fs::copy(ind.join("rig.bin"), outside.join("rig.bin")).unwrap();
        std::os::unix::fs::symlink(outside.join("rig.bin"), ind.join("link_buf_out.bin")).unwrap();
        std::os::unix::fs::symlink(&outside, ind.join("tex_out")).unwrap();
        std::os::unix::fs::symlink(&ind, outside.join("back")).unwrap();
        let (r, out) = run_attrs(&d, &inp, r#"{"do":"save","path":"out.glb"}"#);
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(2), "{tag}: {err}");
        assert_eq!(err.trim_end().lines().count(), 1, "{tag}: {err}");
        assert!(err.contains(want), "{tag}: want {want:?} in {err}");
        assert!(!out.exists(), "{tag}: output directory created on refusal");
    }
}

/// FYM-I11 overlap test (`FYM-SK1/SK1v` glTF skin passthrough x `FYM-WT1/WT1v` watertight post-condition + raw auto-weld):
/// (1) a closed seam-split skinned `.glb` decimated via raw `decimate.qem` under `run --attributes` (no `clean.t210`)
///     auto-exact-welds 3D positions without cracking, carries `"skin"` + animation, reports `watertight: true,
///     opened: false`, and exits 0;
/// (2) a closed skinned `.glb` (unit cube with a collinear zero-area stitch triangle bridging a T-split edge, as in
///     `unirig-tripo-carrot`) opened by `clean.t210` (`seal: false`) writes `out.glb` with `"skin"` carried, sets
///     `watertight_check.opened == true` (`boundary_edges == 3`), exits 3 with one stderr line, and exits 0 with
///     `--allow-open`.
#[test]
fn i11_skinned_closed_glb_watertight_weld_and_exit_3_when_opened() {
    use fymesher_core::primitives::icosphere;
    use fymesher_core::watertight::topo_summary;
    use fymesher_core::TriMesh;

    let write_skinned_closed_glb = |path: &Path, m: &TriMesh, split_uv_seams: bool| {
        let mut pos_f32 = Vec::new();
        let mut uv_f32 = Vec::new();
        let mut j0_u16 = Vec::new();
        let mut w0_f32 = Vec::new();
        let mut idx_u32 = Vec::new();
        if split_uv_seams {
            for (fi, t) in m.triangles.iter().enumerate() {
                let cz = (m.positions[t[0] as usize][2] + m.positions[t[1] as usize][2] + m.positions[t[2] as usize][2]) / 3.0;
                let u_off = if cz >= 0.0 { 0.25f32 } else { 0.75f32 };
                for (c, &vi) in t.iter().enumerate() {
                    let p = m.positions[vi as usize];
                    let k = (3 * fi + c) as u32;
                    pos_f32.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
                    uv_f32.extend_from_slice(&[u_off + 0.2 * p[0] as f32, 0.5 + 0.2 * p[1] as f32]);
                    let blend = ((p[1] as f32 + 1.0) * 0.5).clamp(0.0, 1.0);
                    j0_u16.extend_from_slice(&[0u16, 1, 0, 0]);
                    w0_f32.extend_from_slice(&[1.0 - blend, blend, 0.0, 0.0]);
                    idx_u32.push(k);
                }
            }
        } else {
            for p in &m.positions {
                pos_f32.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
                uv_f32.extend_from_slice(&[0.5 + 0.1 * p[0] as f32, 0.5 + 0.1 * p[1] as f32]);
                let blend = ((p[0] as f32 + 2.0) / 4.0).clamp(0.0, 1.0);
                j0_u16.extend_from_slice(&[0u16, 1, 0, 0]);
                w0_f32.extend_from_slice(&[1.0 - blend, blend, 0.0, 0.0]);
            }
            for t in &m.triangles {
                idx_u32.extend_from_slice(t);
            }
        }
        let nv = pos_f32.len() / 3;
        let (mut min_p, mut max_p) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for c in pos_f32.as_chunks::<3>().0 {
            for d in 0..3 {
                min_p[d] = min_p[d].min(c[d]);
                max_p[d] = max_p[d].max(c[d]);
            }
        }
        let mut js = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [
                {"name": "body", "mesh": 0, "skin": 0},
                {"name": "root", "children": [2]},
                {"name": "tip", "translation": [0.0, 1.0, 0.0]}
            ],
            "meshes": [{"primitives": [{"attributes": {}, "mode": 4}]}],
            "skins": [{"joints": [1, 2], "skeleton": 1, "name": "rig"}],
            "animations": [],
            "buffers": [{"byteLength": 0}],
            "bufferViews": [],
            "accessors": []
        });
        let mut bin = Vec::new();
        let f32b = |xs: &[f32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let p_acc = push_acc(&mut js, &mut bin, &f32b(&pos_f32), json!({"componentType": 5126, "count": nv, "type": "VEC3", "min": min_p, "max": max_p}));
        let uv_acc = push_acc(&mut js, &mut bin, &f32b(&uv_f32), json!({"componentType": 5126, "count": nv, "type": "VEC2"}));
        let j_acc = push_acc(&mut js, &mut bin, &j0_u16.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), json!({"componentType": 5123, "count": nv, "type": "VEC4"}));
        let w_acc = push_acc(&mut js, &mut bin, &f32b(&w0_f32), json!({"componentType": 5126, "count": nv, "type": "VEC4"}));
        let i_acc = push_acc(&mut js, &mut bin, &idx_u32.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), json!({"componentType": 5125, "count": idx_u32.len(), "type": "SCALAR"}));
        let ibm: Vec<f32> = [[1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.], [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., -1., 0., 1.]].concat();
        let ibm_acc = push_acc(&mut js, &mut bin, &f32b(&ibm), json!({"componentType": 5126, "count": 2, "type": "MAT4"}));
        let t_acc = push_acc(&mut js, &mut bin, &f32b(&[0.0, 1.0]), json!({"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]}));
        let r_acc = push_acc(&mut js, &mut bin, &f32b(&[0.0, 0.0, 0.0, 1.0, BEND[0] as f32, BEND[1] as f32, BEND[2] as f32, BEND[3] as f32]), json!({"componentType": 5126, "count": 2, "type": "VEC4"}));
        js["meshes"][0]["primitives"][0]["attributes"] = json!({"POSITION": p_acc, "TEXCOORD_0": uv_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc});
        js["meshes"][0]["primitives"][0]["indices"] = i_acc.into();
        js["skins"][0]["inverseBindMatrices"] = ibm_acc.into();
        js["animations"] = json!([{"name": "bend", "samplers": [{"input": t_acc, "output": r_acc, "interpolation": "LINEAR"}], "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]}]);
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        js["buffers"][0]["byteLength"] = bin.len().into();
        std::fs::write(path, glb_bytes(&js, &bin)).unwrap();
    };

    // 1. Seam-split closed skinned .glb through raw `decimate.qem` (no `clean.t210`): auto-welds 3D positions without
    //    cracking, keeps skin + animation, watertight == true, exit 0.
    let d1 = test_dir("i11_skin_wt_ok");
    let inp_ico = d1.join("skinned_ico.glb");
    write_skinned_closed_glb(&inp_ico, &icosphere(1.0, 2), true);
    let (raw_in, _) = fymesher_core::attrs::load_gltf_attrs(&inp_ico).unwrap();
    assert!(fymesher_core::topology_report(&raw_in).boundary_edges > 0, "fixture must have seam-split raw indices");
    assert!(topo_summary(&raw_in).watertight, "fixture must be position-welded watertight");
    for mode in ["locked", "slide", "free"] {
        let d_m = test_dir(&format!("i11_skin_wt_{mode}"));
        let steps = format!(
            r#"{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":80,"attributes":{{"seam_mode":"{mode}"}}}}}},{{"do":"save","path":"out.glb"}}"#
        );
        let (r, out) = run_attrs(&d_m, &inp_ico, &steps);
        assert_eq!(r.status.code(), Some(0), "mode={mode}: {}", String::from_utf8_lossy(&r.stderr));
        let rep: Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(rep["skin"], json!({"joints": 2, "influence_sets": 1, "animations": 1}), "mode={mode}: {rep}");
        let wt = &rep["watertight_check"];
        assert_eq!(
            (wt["input_watertight"].as_bool(), wt["watertight"].as_bool(), wt["opened"].as_bool(), wt["boundary_edges"].as_u64()),
            (Some(true), Some(true), Some(false), Some(0)),
            "mode={mode}: {wt}"
        );
        let (g_out, w_out) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
        assert!(topo_summary(&g_out).watertight, "mode={mode}");
        assert_eq!(w_out.skin.len(), 3 * g_out.n_faces(), "mode={mode}");
    }

    // 2. Closed skinned .glb (cube with a collinear zero-area stitch triangle bridging a T-split edge) opened by
    //    `clean.t210` (`seal: false`) -> exit 3, file written with skin intact; `--allow-open` -> exit 0.
    let d2 = test_dir("i11_skin_wt_open");
    let stitch_cube = TriMesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.5, 0.0, 1.0],
        ],
        vec![
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 8],
            [0, 8, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
            [5, 4, 8],
        ],
    );
    assert!(topo_summary(&stitch_cube).watertight);
    let inp_comp = d2.join("skinned_stitch_cube.glb");
    write_skinned_closed_glb(&inp_comp, &stitch_cube, false);

    let open_steps = r#"{"do":"run","id":"c","module":"clean.t210","params":{"strip":false,"strip_after_seal":false,"seal":false,"seal_big":false,"passes":1}},{"do":"save","path":"out.glb"}"#;
    let rec = recipe(&d2, open_steps);
    let out_e3 = d2.join("out_e3");
    let r_e3 = run_cli(&["run", rec.to_str().unwrap(), inp_comp.to_str().unwrap(), "-o", out_e3.to_str().unwrap(), "--attributes"]);
    let err_e3 = String::from_utf8_lossy(&r_e3.stderr);
    assert_eq!(r_e3.status.code(), Some(3), "closed skinned mesh opened by clean must exit 3: {err_e3}");
    assert_eq!(err_e3.trim_end().lines().count(), 1, "{err_e3}");
    assert!(err_e3.contains("watertight rule broken"), "{err_e3}");
    let rep_e3: Value = serde_json::from_slice(&r_e3.stdout).unwrap();
    assert_eq!(rep_e3["skin"], json!({"joints": 2, "influence_sets": 1, "animations": 1}), "{rep_e3}");
    assert_eq!(rep_e3["watertight_check"]["opened"], json!(true), "{rep_e3}");
    assert_eq!(rep_e3["watertight_check"]["boundary_edges"], json!(3), "{rep_e3}");
    let (jo_e3, _) = read_glb(&out_e3.join("out.glb"));
    assert!(jo_e3.get("skins").is_some() && jo_e3.get("animations").is_some(), "written exit-3 GLB must retain skin");

    let out_ok = d2.join("out_allow");
    let r_ok = run_cli(&["run", rec.to_str().unwrap(), inp_comp.to_str().unwrap(), "-o", out_ok.to_str().unwrap(), "--attributes", "--allow-open"]);
    assert_eq!(r_ok.status.code(), Some(0), "{}", String::from_utf8_lossy(&r_ok.stderr));
    let rep_ok: Value = serde_json::from_slice(&r_ok.stdout).unwrap();
    assert_eq!(rep_ok["watertight_check"]["opened"], json!(true));
    assert_eq!(rep_ok["watertight_check"]["allow_open"], json!(true));
    assert_eq!(rep_ok["skin"], json!({"joints": 2, "influence_sets": 1, "animations": 1}));
}

/// FYM-UV1m: `fymesher uv` keeps the glTF skin (joints, inverse bind matrices, animation) and the posed mesh.
#[test]
fn uv1m_uv_command_keeps_the_skin() {
    let d = test_dir("uv1m");
    let inp = write_fixture(&d, &|_, _| {});
    let out = d.join("uv.glb");
    let r = run_cli(&["uv", inp.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (ji, bi) = read_glb(&inp);
    let (jo, bo) = read_glb(&out);
    assert_eq!(jo["skins"].as_array().unwrap().len(), 1, "{jo}");
    assert_eq!(jo["skins"][0]["joints"], json!([1, 2]));
    assert_eq!(jo["animations"][0]["channels"][0]["target"], json!({"node": 2, "path": "rotation"}));
    let p = &jo["meshes"][0]["primitives"][0]["attributes"];
    assert!(p.get("JOINTS_0").is_some() && p.get("WEIGHTS_0").is_some() && p.get("TEXCOORD_0").is_some(), "{p}");
    for rot in [None, Some((2usize, BEND))] {
        let e = max_posed_err(&posed(&ji, &bi, rot), &posed(&jo, &bo, rot));
        assert!(e < 8e-5, "posed error {e} at {rot:?}");
    }
}
