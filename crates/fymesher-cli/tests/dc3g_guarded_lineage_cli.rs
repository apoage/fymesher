//! FYM-DC3g: `fymesher decimate --keep-components` checks the parts the decimator actually guarded (after its f32 seam
//! weld) at the written precision and by position, refuses with exit 2 and NOTHING written (a fresh path stays absent,
//! a pre-existing file keeps its bytes), and refuses a diagnostic trace path that aliases the output or the input.
//! Accepted outputs are re-read from disk by an independent reader here (own GLB / OBJ parser, own position weld).
//! Cases from review GPT-DC3fr.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_dc3g_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn decimate_env(inp: &Path, out: &Path, n: usize, extra: &[&str], trace: Option<&Path>) -> Output {
    let nn = n.to_string();
    let mut args = vec!["decimate", s(inp), "-o", s(out), "--target-faces", nn.as_str()];
    args.extend_from_slice(extra);
    let mut c = Command::new(bin());
    c.args(&args).env_remove("FYMESHER_DECIMATE_TRACE");
    if let Some(t) = trace {
        c.env("FYMESHER_DECIMATE_TRACE", t);
    }
    c.output().expect("spawn fymesher")
}

fn decimate(inp: &Path, out: &Path, n: usize, extra: &[&str]) -> Output {
    decimate_env(inp, out, n, extra, None)
}

fn json(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is JSON ({e}): {}", String::from_utf8_lossy(&o.stdout)))
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

const Z: f64 = 100_000_000.0;

/// write an OBJ (positions with `{:?}`: shortest round-trip, exact f64)
fn write_obj(p: &Path, pos: &[[f64; 3]], faces: &[[usize; 3]]) {
    let mut o = String::new();
    for q in pos {
        o += &format!("v {:?} {:?} {:?}\n", q[0], q[1], q[2]);
    }
    for f in faces {
        o += &format!("f {} {} {}\n", f[0] + 1, f[1] + 1, f[2] + 1);
    }
    std::fs::write(p, o).unwrap();
}

/// GPT-DC3fr case 1: A B C D at height z (D one higher when `lift`), faces BCD ADC ABD ACB, the first face on D' =
/// D one f64 ULP away on x (one f32 point): index-open, closed after the f32 seam weld. `seam = false`: D everywhere.
fn write_seam_tet(p: &Path, z: f64, lift: bool, seam: bool) {
    let dz = if lift { z + 1.0 } else { z };
    let d2 = [f64::from_bits(2.0f64.to_bits() + 1), 2.0, dz];
    let pos = [[1.0, 1.0, z], [2.0, 1.0, z], [1.0, 2.0, z], [2.0, 2.0, dz], d2];
    let first = if seam { [1, 2, 4] } else { [1, 2, 3] };
    write_obj(p, if seam { &pos[..] } else { &pos[..4] }, &[first, [0, 3, 2], [0, 1, 3], [0, 2, 1]]);
}

/// tetrahedron faces over corner ids b..b+3, outward when corner b+3 lies on the side of (b+1 - b) x (b+2 - b) and
/// `up` (the other side: `up = false`)
fn tet_faces(b: usize, up: bool) -> Vec<[usize; 3]> {
    let fs = vec![[b + 1, b + 2, b + 3], [b, b + 3, b + 2], [b, b + 1, b + 3], [b, b + 2, b + 1]];
    if up {
        fs
    } else {
        fs.into_iter().map(|f| [f[0], f[2], f[1]]).collect()
    }
}

/// GPT-DC3fr case 2: two disjoint tetrahedra, edges A B (at Z) and A' B' (at Z - 1) one f32 edge
fn write_edge_twins(p: &Path) {
    let pos = [
        [0.0, 0.0, Z],
        [1.0, 0.0, Z],
        [0.0, 1.0, Z],
        [0.0, 0.0, Z + 16.0],
        [0.0, 0.0, Z - 1.0],
        [1.0, 0.0, Z - 1.0],
        [0.0, -1.0, Z - 1.0],
        [0.0, 0.0, Z - 16.0],
    ];
    // first: (B-A) x (C-A) = +z and D above; second: (B'-A') x (C'-A') = -z and D' below: same handedness
    let mut f = tet_faces(0, true);
    f.extend(tet_faces(4, true));
    write_obj(p, &pos, &f);
}

/// Independent GLB reader (glTF 2.0 binary: header, JSON chunk, BIN chunk): every triangle primitive of every mesh,
/// positions as f32 -> f64, indices u8 / u16 / u32 (or none = non-indexed).
fn read_glb(p: &Path) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let b = std::fs::read(p).unwrap();
    let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    assert_eq!(&b[0..4], b"glTF");
    let jl = u32at(12);
    assert_eq!(&b[16..20], b"JSON");
    let j: Value = serde_json::from_slice(&b[20..20 + jl]).unwrap();
    let bo = 20 + jl;
    let bin = if b.len() > bo + 8 { &b[bo + 8..bo + 8 + u32at(bo)] } else { &b[0..0] };
    let acc = |i: usize| -> (usize, usize, u64) {
        let a = &j["accessors"][i];
        let bv = &j["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        assert!(bv.get("byteStride").is_none() || bv["byteStride"].as_u64() == Some(12), "packed views only: {bv}");
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
        (off, a["count"].as_u64().unwrap() as usize, a["componentType"].as_u64().unwrap())
    };
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    for mesh in j["meshes"].as_array().unwrap() {
        for prim in mesh["primitives"].as_array().unwrap() {
            assert!(prim.get("mode").is_none() || prim["mode"].as_u64() == Some(4), "triangles only");
            let (off, n, ct) = acc(prim["attributes"]["POSITION"].as_u64().unwrap() as usize);
            assert_eq!(ct, 5126, "float positions");
            let base = pos.len() as u32;
            for i in 0..n {
                let f = |k: usize| f32::from_le_bytes(bin[off + 12 * i + 4 * k..off + 12 * i + 4 * k + 4].try_into().unwrap()) as f64;
                pos.push([f(0), f(1), f(2)]);
            }
            let idx: Vec<u32> = match prim.get("indices").and_then(Value::as_u64) {
                None => (0..n as u32).collect(),
                Some(ia) => {
                    let (o, c, t) = acc(ia as usize);
                    (0..c)
                        .map(|i| match t {
                            5121 => bin[o + i] as u32,
                            5123 => u16::from_le_bytes(bin[o + 2 * i..o + 2 * i + 2].try_into().unwrap()) as u32,
                            5125 => u32::from_le_bytes(bin[o + 4 * i..o + 4 * i + 4].try_into().unwrap()),
                            other => panic!("index type {other}"),
                        })
                        .collect()
                }
            };
            for t in idx.chunks(3) {
                tris.push([base + t[0], base + t[1], base + t[2]]);
            }
        }
    }
    (pos, tris)
}

/// Independent OBJ reader (`v` and triangular `f`, 1-based, `a/b/c` corners read by their position index)
fn read_obj(p: &Path) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    for l in std::fs::read_to_string(p).unwrap().lines() {
        let mut w = l.split_whitespace();
        match w.next() {
            Some("v") => {
                let v: Vec<f64> = w.take(3).map(|x| x.parse().unwrap()).collect();
                pos.push([v[0], v[1], v[2]]);
            }
            Some("f") => {
                let v: Vec<u32> = w.map(|x| x.split('/').next().unwrap().parse::<u32>().unwrap() - 1).collect();
                assert_eq!(v.len(), 3, "{l}");
                tris.push([v[0], v[1], v[2]]);
            }
            _ => {}
        }
    }
    (pos, tris)
}

/// Weld equal positions (exact bits, +0 == -0) and return per vertex-connected part: (closed, signed volume).
fn parts_by_position(pos: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<(bool, f64)> {
    let mut ids = std::collections::BTreeMap::new();
    let mut wpos: Vec<[f64; 3]> = Vec::new();
    let remap: Vec<u32> = pos
        .iter()
        .map(|p| {
            let k = p.map(|x| if x == 0.0 { 0u64 } else { x.to_bits() });
            let n = ids.len() as u32;
            *ids.entry(k).or_insert_with(|| {
                wpos.push(*p);
                n
            })
        })
        .collect();
    let t: Vec<[u32; 3]> = tris.iter().map(|f| f.map(|v| remap[v as usize])).collect();
    let mut par: Vec<usize> = (0..wpos.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for f in &t {
        for k in 0..2 {
            let (a, b) = (find(&mut par, f[k] as usize), find(&mut par, f[k + 1] as usize));
            if a != b {
                par[a.max(b)] = a.min(b);
            }
        }
    }
    let mut lab = std::collections::BTreeMap::new();
    let fl: Vec<usize> = t
        .iter()
        .map(|f| {
            let r = find(&mut par, f[0] as usize);
            let n = lab.len();
            *lab.entry(r).or_insert(n)
        })
        .collect();
    let n = lab.len();
    let (mut ok, mut vol) = (vec![true; n], vec![0.0f64; n]);
    let o = wpos[0];
    let r = |v: u32| -> [f64; 3] { [0, 1, 2].map(|k| wpos[v as usize][k] - o[k]) };
    let mut e: std::collections::BTreeMap<(u32, u32), Vec<(usize, bool)>> = Default::default();
    for (fi, f) in t.iter().enumerate() {
        let c = fl[fi];
        if f[0] == f[1] || f[1] == f[2] || f[0] == f[2] {
            ok[c] = false;
            continue;
        }
        let (a, b, cc) = (r(f[0]), r(f[1]), r(f[2]));
        vol[c] += (a[0] * (b[1] * cc[2] - b[2] * cc[1]) - a[1] * (b[0] * cc[2] - b[2] * cc[0]) + a[2] * (b[0] * cc[1] - b[1] * cc[0])) / 6.0;
        for k in 0..3 {
            let (x, y) = (f[k], f[(k + 1) % 3]);
            e.entry((x.min(y), x.max(y))).or_default().push((c, x < y));
        }
    }
    for uses in e.values() {
        if !(uses.len() == 2 && uses[0].0 == uses[1].0 && uses[0].1 != uses[1].1) {
            for u in uses {
                ok[u.0] = false;
            }
        }
    }
    ok.into_iter().zip(vol).collect()
}

const SENTINEL: &[u8] = b"DC3g sentinel: must survive a refused run\n";

/// Refused run: exit 2, a fresh output path stays absent, a pre-existing output keeps its bytes.
fn assert_refused_nothing_written(inp: &Path, dir: &Path, name: &str, n: usize, needles: &[&str]) {
    let fresh = dir.join(name);
    let o = decimate(inp, &fresh, n, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(2), "{name}: {}\n{}", err(&o), String::from_utf8_lossy(&o.stdout));
    assert!(!fresh.exists(), "{name}: nothing written");
    for k in needles {
        assert!(err(&o).contains(k), "{name}: '{k}' in: {}", err(&o));
    }
    let pre = dir.join(format!("pre_{name}"));
    std::fs::write(&pre, SENTINEL).unwrap();
    let o = decimate(inp, &pre, n, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(2), "{name} (pre-existing): {}", err(&o));
    assert_eq!(std::fs::read(&pre).unwrap(), SENTINEL, "{name}: the pre-existing file is untouched");
}

/// Case 1: open before the weld -> guarded closed after it -> flat as f32: the GLB is refused; the OBJ keeps it and
/// the JSON distinguishes input parts (0 checked) from welded parts (1 checked), consistent with the report.
#[test]
fn dc3g_cli_preweld_open_guarded_closed_f32_flat_glb_is_refused() {
    let dir = test_dir("seamflat");
    let inp = dir.join("seam.obj");
    write_seam_tet(&inp, Z, true, true);
    assert_refused_nothing_written(&inp, &dir, "seam.glb", 4, &["--keep-components", "seam weld", "f32"]);
    let obj = dir.join("seam_out.obj");
    let o = decimate(&inp, &obj, 4, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let kc = &json(&o)["keep_components"];
    assert_eq!(kc["output_check"]["precision"], "f64", "{kc}");
    assert_eq!(kc["output_check"]["parts_checked"], 0, "{kc}");
    assert_eq!(kc["output_check"]["seam_weld"]["parts_checked"], 1, "{kc}");
    assert_eq!(kc["closed_parts_in"], kc["output_check"]["seam_weld"]["parts_checked"], "{kc}");
    let (p, t) = read_obj(&obj);
    let pp = parts_by_position(&p, &t);
    assert_eq!(pp.len(), 1, "{pp:?}");
    assert!(pp[0].0 && pp[0].1 > 0.0, "on disk: one closed outward part: {pp:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Case 1, flat after the weld (no pre-weld flat veto applied): refused before decimating, for OBJ and GLB.
#[test]
fn dc3g_cli_flat_after_the_seam_weld_is_refused() {
    let dir = test_dir("weldflat");
    let inp = dir.join("seam0.obj");
    write_seam_tet(&inp, Z, false, true);
    assert_refused_nothing_written(&inp, &dir, "w.obj", 4, &["flat", "after the f32 seam weld"]);
    assert_refused_nothing_written(&inp, &dir, "w.glb", 4, &["flat", "after the f32 seam weld"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Controls: no seam (input part refused at f32, written as OBJ); a safe seam near the origin is kept as GLB and the
/// GLB re-read from disk is one closed outward part.
#[test]
fn dc3g_cli_no_seam_and_safe_seam_controls() {
    let dir = test_dir("controls");
    let plain = dir.join("plain.obj");
    write_seam_tet(&plain, Z, true, false);
    assert_refused_nothing_written(&plain, &dir, "plain.glb", 4, &["closed part 0 of the input", "f32"]);
    let o = decimate(&plain, &dir.join("plain_out.obj"), 4, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let kc = &json(&o)["keep_components"];
    assert_eq!(kc["output_check"]["parts_checked"], 1, "{kc}");
    assert!(kc["output_check"].get("seam_weld").is_none(), "{kc}");

    let safe = dir.join("safe.obj");
    write_seam_tet(&safe, 0.0, true, true);
    let glb = dir.join("safe.glb");
    let o = decimate(&safe, &glb, 4, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let kc = &json(&o)["keep_components"];
    assert_eq!(kc["output_check"]["precision"], "f32", "{kc}");
    assert_eq!(kc["output_check"]["seam_weld"]["parts_checked"], 1, "{kc}");
    let (p, t) = read_glb(&glb);
    let pp = parts_by_position(&p, &t);
    assert_eq!(pp.len(), 1, "{pp:?}");
    assert!(pp[0].0 && pp[0].1 > 0.0, "GLB on disk: one closed outward part: {pp:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Case 2: two tetrahedra one f32 edge apart: GLB refused (position closure), OBJ kept and re-read as two closed
/// outward parts with distinct positions.
#[test]
fn dc3g_cli_f32_edge_collision_glb_is_refused_obj_is_kept() {
    let dir = test_dir("twins");
    let inp = dir.join("twins.obj");
    write_edge_twins(&inp);
    assert_refused_nothing_written(&inp, &dir, "twins.glb", 8, &["position", "f32"]);
    let obj = dir.join("twins_out.obj");
    let o = decimate(&inp, &obj, 8, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let kc = &json(&o)["keep_components"];
    assert_eq!(kc["output_check"]["parts_checked"], 2, "{kc}");
    assert_eq!(kc["output_check"]["parts_position_checked"], 2, "{kc}");
    let (p, t) = read_obj(&obj);
    let pp = parts_by_position(&p, &t);
    assert_eq!(pp.len(), 2, "{pp:?}");
    assert!(pp.iter().all(|&(ok, v)| ok && v > 0.0), "{pp:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// GPT-DC3fr finding 3: FYMESHER_DECIMATE_TRACE naming the output (fresh or pre-existing) or the input is refused
/// before any work with --keep-components; a separate trace path is accepted and the refused output stays absent.
#[test]
fn dc3g_cli_trace_aliasing_the_output_is_refused() {
    let dir = test_dir("trace");
    let inp = dir.join("far.obj");
    write_seam_tet(&inp, Z, true, false); // refused as GLB (f32 flat)
    let out = dir.join("far.glb");
    let o = decimate_env(&inp, &out, 4, &["--keep-components"], Some(out.as_path()));
    assert_eq!(o.status.code(), Some(2), "{}", err(&o));
    assert!(err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{}", err(&o));
    assert!(!out.exists(), "fresh alias: nothing at the output path");
    std::fs::write(&out, SENTINEL).unwrap();
    let o = decimate_env(&inp, &out, 4, &["--keep-components"], Some(dir.join(".").join("far.glb").as_path()));
    assert_eq!(o.status.code(), Some(2), "{}", err(&o));
    assert!(err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{}", err(&o));
    assert_eq!(std::fs::read(&out).unwrap(), SENTINEL, "pre-existing alias: untouched");
    std::fs::remove_file(&out).unwrap();
    let before = std::fs::read(&inp).unwrap();
    let o = decimate_env(&inp, &out, 4, &["--keep-components"], Some(inp.as_path()));
    assert_eq!(o.status.code(), Some(2), "{}", err(&o));
    assert!(err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{}", err(&o));
    assert_eq!(std::fs::read(&inp).unwrap(), before, "the input is untouched");
    assert!(!out.exists());
    // a separate trace path: the run proceeds (and is refused for f32 as usual); the output stays absent
    let tr = dir.join("trace.csv");
    let o = decimate_env(&inp, &out, 4, &["--keep-components"], Some(tr.as_path()));
    assert_eq!(o.status.code(), Some(2), "{}", err(&o));
    assert!(!err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{}", err(&o));
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `n` relative symlinks in `dir`: `{tag}{n-1}` -> `{tag}{n-2}` -> ... -> `{tag}0` -> `last` (`last` need not exist);
/// returns the head of the chain.
#[cfg(unix)]
fn link_chain(dir: &Path, tag: &str, n: usize, last: &str) -> PathBuf {
    for i in 0..n {
        let to = if i == 0 { last.to_string() } else { format!("{tag}{}", i - 1) };
        std::os::unix::fs::symlink(&to, dir.join(format!("{tag}{i}"))).unwrap();
    }
    dir.join(format!("{tag}{}", n - 1))
}

/// FYM-DC3i (GPT-DC3runv / GPT-DC3gr finding 2): a trace path reaching a FRESH output through 40 relative symlinks
/// (the most Linux follows: the trace append would create the output) is refused before any write; 41 links (the
/// destination cannot be established) fail closed the same way. A separate trace reached through 40 links still works
/// (the CSV is written, the run is otherwise unchanged).
#[cfg(unix)]
#[test]
fn dc3i_cli_trace_reaching_the_output_through_a_long_link_chain_is_refused() {
    let dir = test_dir("tracechain");
    let inp = dir.join("bad.obj");
    write_split_tet(&inp, [1.0, Z + 1.0, 0.0], Z + 16.0); // refused as GLB (f32 zero-area face)
    for (n, tag) in [(39usize, "a"), (40, "b"), (41, "c")] {
        let out = dir.join(format!("r{n}.glb"));
        let head = link_chain(&dir, tag, n, &format!("r{n}.glb"));
        let o = decimate_env(&inp, &out, 6, &["--keep-components"], Some(head.as_path()));
        assert_eq!(o.status.code(), Some(2), "{n} links: {}", err(&o));
        assert!(err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{n} links: {}", err(&o));
        assert!(std::fs::symlink_metadata(&out).is_err(), "{n} links: the fresh output path stays absent");
        // pre-existing output: untouched
        std::fs::write(&out, SENTINEL).unwrap();
        let o = decimate_env(&inp, &out, 6, &["--keep-components"], Some(head.as_path()));
        assert_eq!(o.status.code(), Some(2), "{n} links, sentinel: {}", err(&o));
        assert!(err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{n} links, sentinel: {}", err(&o));
        assert_eq!(std::fs::read(&out).unwrap(), SENTINEL, "{n} links: the pre-existing output is untouched");
    }
    // positive control: a separate trace through 40 links, OBJ output (accepted): rc 0, the mesh parses, the CSV exists
    let tr = dir.join("trace.csv");
    let head = link_chain(&dir, "t", 40, "trace.csv");
    let obj = dir.join("ok.obj");
    let o = decimate_env(&inp, &obj, 6, &["--keep-components"], Some(head.as_path()));
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(!err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{}", err(&o));
    assert_eq!(read_obj(&obj).1.len(), 6);
    assert!(std::fs::read_to_string(&tr).unwrap().starts_with("#call="), "the separate trace is written");
    // and a separate trace with a refused GLB: the geometry refusal (exit 2), no output, the trace still written
    std::fs::remove_file(&tr).unwrap();
    let glb = dir.join("bad.glb");
    let o = decimate_env(&inp, &glb, 6, &["--keep-components"], Some(head.as_path()));
    assert_eq!(o.status.code(), Some(2), "{}", err(&o));
    assert!(err(&o).contains("zero area") && !err(&o).contains("FYMESHER_DECIMATE_TRACE"), "{}", err(&o));
    assert!(!glb.exists());
    assert!(std::fs::read_to_string(&tr).unwrap().starts_with("#call="), "the separate trace is written");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- FYM-DC3h (review GPT-DC3gr finding 1): zero area by collinearity of three DISTINCT stored positions.

/// GPT-DC3gr repro: A=(0,Z,0) B=(2,Z,0) C=(0,cy,0) D=(0,Z,16) E=`e`; faces BCD ADC ABD ACE CBE BAE (ACB split at E)
fn write_split_tet(p: &Path, e: [f64; 3], cy: f64) {
    let pos = [[0.0, Z, 0.0], [2.0, Z, 0.0], [0.0, cy, 0.0], [0.0, Z, 16.0], e];
    write_obj(p, &pos, &[[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 4], [2, 1, 4], [1, 0, 4]]);
}

/// independent: faces of a mesh read from disk whose stored corners span zero area (exact here: small integer edge
/// vectors), and faces with a repeated stored corner
fn zero_area_and_repeated(p: &[[f64; 3]], t: &[[u32; 3]]) -> (usize, usize) {
    let (mut zero, mut rep) = (0, 0);
    for f in t {
        let (a, b, c) = (p[f[0] as usize], p[f[1] as usize], p[f[2] as usize]);
        if a == b || b == c || a == c {
            rep += 1;
        }
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        if [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]] == [0.0, 0.0, 0.0] {
            zero += 1;
        }
    }
    (zero, rep)
}

/// E = (1, Z + 1, 0) lands strictly between A and B as f32: the GLB is refused (exit 2, nothing written, fresh or
/// pre-existing); the OBJ keeps it and the disk copy has no zero-area face and is one closed outward part.
#[test]
fn dc3h_cli_f32_collinear_face_glb_is_refused_obj_is_kept() {
    let dir = test_dir("collinear");
    let inp = dir.join("split.obj");
    write_split_tet(&inp, [1.0, Z + 1.0, 0.0], Z + 16.0);
    assert_refused_nothing_written(&inp, &dir, "split.glb", 6, &["zero area", "f32", "closed part 0 of the input"]);
    let obj = dir.join("split_out.obj");
    let o = decimate(&inp, &obj, 6, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let kc = &json(&o)["keep_components"];
    assert_eq!(kc["output_check"]["precision"], "f64", "{kc}");
    assert_eq!(kc["output_check"]["parts_checked"], 1, "{kc}");
    assert_eq!(kc["output_check"]["parts_position_checked"], 1, "{kc}");
    let (p, t) = read_obj(&obj);
    assert_eq!(t.len(), 6);
    assert_eq!(zero_area_and_repeated(&p, &t), (0, 0), "OBJ on disk");
    let pp = parts_by_position(&p, &t);
    assert!(pp.len() == 1 && pp[0].0 && pp[0].1 > 0.0, "{pp:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Near-neighbour control: E = (1, Z + 8, 0) is an f32 point off A B (C at Z + 32): the GLB is written, re-read from
/// disk it has six faces, none of zero area, one closed outward part.
#[test]
fn dc3h_cli_f32_safe_split_glb_is_kept() {
    let dir = test_dir("safesplit");
    let inp = dir.join("safe.obj");
    write_split_tet(&inp, [1.0, Z + 8.0, 0.0], Z + 32.0);
    let glb = dir.join("safe.glb");
    let o = decimate(&inp, &glb, 6, &["--keep-components"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    let kc = &json(&o)["keep_components"];
    assert_eq!(kc["output_check"]["precision"], "f32", "{kc}");
    assert_eq!(kc["output_check"]["parts_checked"], 1, "{kc}");
    let (p, t) = read_glb(&glb);
    assert_eq!(t.len(), 6);
    assert_eq!(zero_area_and_repeated(&p, &t), (0, 0), "GLB on disk");
    let pp = parts_by_position(&p, &t);
    assert!(pp.len() == 1 && pp[0].0 && pp[0].1 > 0.0, "{pp:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
