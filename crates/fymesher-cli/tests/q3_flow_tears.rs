//! FYM-Q3 step 2: the flow solver (`integer_solver: "flow"`) must never tear a closed input. Before the fix, Stage D
//! left interior holes open that its DP fill could not close (longer than `max_hole_edges`, or odd and unfillable),
//! and the LOD steps could drop faces of a closed LOD: thin-walled plates (walls thinner than a quad) tore at 300-600
//! triangles (seeds 3, 5, 8, 9 below; the public gopro_clamp and gearbox meshes the same way).
//!
//! Invariant: 10 seeded closed manifold shapes (a thin box frame = genus 1, plus 1-3 boxes / prisms, made one closed
//! shell by `fymesher voxel --sharp`) -> the flow arm's LOD0 has 0 boundary edges and is edge-manifold.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("q3_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// splitmix64 (the same stream as the measurement script of FYM-Q3, so the seeds name the same shapes).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x123_4567))
    }
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * ((self.u64() >> 11) as f64 / 9007199254740992.0)
    }
    fn i(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.u64() % (hi - lo + 1)
    }
}

type Part = (Vec<[f64; 3]>, Vec<[usize; 3]>);

fn cuboid(c: [f64; 3], s: [f64; 3]) -> Part {
    let mut v = Vec::new();
    for x in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for z in [-1.0, 1.0] {
                v.push([c[0] + x * s[0], c[1] + y * s[1], c[2] + z * s[2]]);
            }
        }
    }
    let f = vec![[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]];
    (v, f)
}

fn prism(c: [f64; 3], r: f64, h: f64, n: usize) -> Part {
    use std::f64::consts::PI;
    let mut v = Vec::new();
    for z in [-h, h] {
        for i in 0..n {
            let a = 2.0 * PI * i as f64 / n as f64;
            v.push([c[0] + r * a.cos(), c[1] + r * a.sin(), c[2] + z]);
        }
    }
    v.push([c[0], c[1], c[2] - h]);
    v.push([c[0], c[1], c[2] + h]);
    let (b0, b1) = (2 * n, 2 * n + 1);
    let mut f = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        f.extend([[i, j, n + j], [i, n + j, n + i], [b0, j, i], [b1, n + i, n + j]]);
    }
    (v, f)
}

/// A triangle soup: a thin box frame (4 bars around a hole) + 1-3 boxes / prisms.
fn thin_plate_soup(seed: u64) -> String {
    let mut r = Rng::new(seed);
    let w = r.f(0.05, 0.15);
    let l = r.f(0.8, 1.2);
    let t = r.f(0.015, 0.05);
    let mut parts = vec![
        cuboid([0.0, l, 0.0], [l + w, w, t]),
        cuboid([0.0, -l, 0.0], [l + w, w, t]),
        cuboid([l, 0.0, 0.0], [w, l + w, t]),
        cuboid([-l, 0.0, 0.0], [w, l + w, t]),
    ];
    for _ in 0..r.i(1, 3) {
        let c = [r.f(-1.0, 1.0), r.f(-1.0, 1.0), r.f(-0.3, 0.3)];
        if r.i(0, 1) == 0 {
            let s = [r.f(0.1, 0.5), r.f(0.1, 0.5), r.f(0.2, 0.6)];
            parts.push(cuboid(c, s));
        } else {
            let rr = r.f(0.1, 0.4);
            let hh = r.f(0.2, 0.6);
            let n = [6, 8, 12, 24][r.i(0, 3) as usize];
            parts.push(prism(c, rr, hh, n));
        }
    }
    let mut s = String::new();
    let mut fs = String::new();
    let mut o = 0;
    for (v, f) in parts {
        for p in &v {
            s.push_str(&format!("v {:.9} {:.9} {:.9}\n", p[0], p[1], p[2]));
        }
        for t in f {
            fs.push_str(&format!("f {} {} {}\n", t[0] + o + 1, t[1] + o + 1, t[2] + o + 1));
        }
        o += v.len();
    }
    s + &fs
}

/// (boundary edges, non-manifold edges) of a polygon OBJ.
fn obj_open_edges(p: &Path) -> (usize, usize) {
    let mut cnt: HashMap<(u32, u32), u32> = HashMap::new();
    for line in std::fs::read_to_string(p).unwrap().lines() {
        if let Some(rest) = line.strip_prefix("f ") {
            let f: Vec<u32> = rest.split_whitespace().map(|x| x.split('/').next().unwrap().parse::<u32>().unwrap()).collect();
            for k in 0..f.len() {
                let (a, b) = (f[k], f[(k + 1) % f.len()]);
                *cnt.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
    }
    (cnt.values().filter(|&&n| n == 1).count(), cnt.values().filter(|&&n| n > 2).count())
}

fn cli(d: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).current_dir(d).args(args).output().unwrap()
}

#[test]
fn q3_flow_closed_input_gives_zero_boundary_edges_on_ten_seeded_thin_plates() {
    let d = test_dir("tears");
    // (seed, budget): the torn cells of the measurement at 300 / 600 triangles, the rest at 300
    let cases: Vec<(u64, usize)> = (0..10u64).map(|s| (s, if s == 5 || s == 9 { 600 } else { 300 })).collect();
    let results: Vec<String> = std::thread::scope(|sc| {
        let hs: Vec<_> = cases
            .chunks(3)
            .map(|chunk| {
                let d = d.clone();
                sc.spawn(move || {
                    let mut bad = Vec::new();
                    for &(seed, budget) in chunk {
                        std::fs::write(d.join(format!("soup{seed}.obj")), thin_plate_soup(seed)).unwrap();
                        let shape = format!("shape{seed}.obj");
                        let o = cli(&d, &["voxel", &format!("soup{seed}.obj"), "-o", &shape, "--faces", "6000", "--sharp"]);
                        assert!(o.status.success(), "voxel {seed}: {}", String::from_utf8_lossy(&o.stderr));
                        let info = cli(&d, &["info", &shape]);
                        let iv: Value = serde_json::from_slice(&info.stdout).unwrap();
                        assert_eq!(iv["topology"]["closed_manifold"], Value::Bool(true), "seed {seed}: input must be closed");
                        let out = format!("q{seed}");
                        let o = cli(&d, &["quad", &shape, "-o", &out, "--budgets", &budget.to_string(), "--params", r#"{"integer_solver":"flow"}"#]);
                        assert!(o.status.success(), "quad {seed}: {}", String::from_utf8_lossy(&o.stderr));
                        let rep: Value = serde_json::from_slice(&std::fs::read(d.join(&out).join("quad_report.json")).unwrap()).unwrap();
                        let xb = rep["report"]["extract_check"]["boundary_edges"].as_u64().unwrap();
                        let tear_fb = rep["report"]["extraction"]["flow"]["tear_fallback"].as_bool().unwrap_or(false);
                        let (ob, onm) = obj_open_edges(&d.join(&out).join("lod0_quads_v01.obj"));
                        if xb != 0 || ob != 0 || onm != 0 || tear_fb {
                            bad.push(format!(
                                "seed {seed} @ {budget}: extraction boundary {xb}, LOD0 boundary {ob}, non-manifold {onm}, tear_fallback {tear_fb}"
                            ));
                        }
                    }
                    bad
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    assert!(results.is_empty(), "torn flow outputs on closed inputs:\n{}", results.join("\n"));
}

#[test]
fn q3v_flow_fill_holes_off_on_closed_input_falls_back_to_greedy_with_warning() {
    let d = test_dir("tear_greedy_fb");
    std::fs::write(d.join("soup3.obj"), thin_plate_soup(3)).unwrap();
    let o = cli(&d, &["voxel", "soup3.obj", "-o", "shape3.obj", "--faces", "6000", "--sharp"]);
    assert!(o.status.success(), "voxel: {}", String::from_utf8_lossy(&o.stderr));
    let rec = serde_json::json!({
        "recipe": 1,
        "id": "q3v_fb",
        "steps": [
            {
                "do": "run",
                "id": "q",
                "module": "quad.route_a",
                "params": {
                    "budgets": [300],
                    "integer_solver": "flow",
                    "flow": {"fill_holes": false}
                }
            },
            {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
        ]
    })
    .to_string();
    std::fs::write(d.join("rec.json"), rec).unwrap();
    let o = cli(&d, &["run", "rec.json", "shape3.obj", "-o", "out"]);
    assert!(o.status.success(), "run: {}", String::from_utf8_lossy(&o.stderr));
    let (ob, onm) = obj_open_edges(&d.join("out/q/lod0_quads_v01.obj"));
    assert_eq!((ob, onm), (0, 0), "closed input must never emit torn output");
    let rj: Value = serde_json::from_slice(&std::fs::read(d.join("out/run.json")).unwrap()).unwrap();
    let qst = rj["steps"].as_array().unwrap().iter().find(|s| s["step"] == "q").unwrap();
    assert_eq!(qst["report"]["detail"]["report"]["extraction"]["flow"]["tear_fallback"], Value::Bool(true));
    let warns: Vec<&str> = qst["report"]["warnings"].as_array().unwrap().iter().filter_map(|w| w.as_str()).collect();
    assert!(
        warns.iter().any(|w| w.contains("fell back to the greedy solver")),
        "expected greedy tear-fallback warning, got {warns:?}"
    );
}
