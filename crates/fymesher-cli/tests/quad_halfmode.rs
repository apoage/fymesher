//! FYM-FIX261: half symmetry mode through the CLI (its parameter defaults differ from the core API's, which does not
//! reproduce this case).

use std::f64::consts::PI;
use std::fmt::Write;
use std::process::Command;

/// The capped cylinder r 0.3, z -0.5..0.5 with `n` segments, `m` rings and a fan on each cap, as OBJ.
fn cylinder_obj(n: u32, m: u32) -> String {
    let mut obj = String::new();
    for j in 0..=m {
        for i in 0..n {
            let a = 2.0 * PI * i as f64 / n as f64;
            writeln!(obj, "v {} {} {}", 0.3 * a.cos(), 0.3 * a.sin(), -0.5 + j as f64 / m as f64).unwrap();
        }
    }
    writeln!(obj, "v 0 0 -0.5\nv 0 0 0.5").unwrap();
    for j in 0..m {
        for i in 0..n {
            let (a, b) = (j * n + i + 1, j * n + (i + 1) % n + 1);
            writeln!(obj, "f {a} {b} {}\nf {a} {} {}", b + n, b + n, a + n).unwrap();
        }
    }
    let bottom = n * (m + 1) + 1;
    for i in 0..n {
        writeln!(obj, "f {bottom} {} {}\nf {} {} {}", (i + 1) % n + 1, i + 1, bottom + 1, m * n + i + 1, m * n + (i + 1) % n + 1).unwrap();
    }
    obj
}

/// A seam vertex slid off the plane along the surface must not be projected into the volume.
#[test]
fn fix261_half_mode_seam_vertices_stay_on_the_surface() {
    let dir = std::env::temp_dir().join(format!("fym_fix261b_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("cyl.obj"), cylinder_obj(128, 96)).unwrap();
    std::fs::write(dir.join("g.json"), r#"{"version":1,"symmetry":{"axis":"x","offset":0.0,"tolerance":0.002}}"#).unwrap();
    let mut worst = Vec::new();
    for budget in ["400", "550"] {
        let out = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .current_dir(&dir)
            .args(["quad", "cyl.obj", "-o", budget, "--budgets", budget, "--guides", "g.json", "--params", r#"{"guide":{"symmetry_mode":"half"}}"#])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let lod = std::fs::read_to_string(dir.join(budget).join("lod0_quads_v01.obj")).unwrap();
        let v: Vec<[f64; 3]> = lod.lines().filter_map(|l| l.strip_prefix("v ")).map(|l| { let c: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect(); [c[0], c[1], c[2]] }).collect();
        let off = |p: [f64; 3]| {
            let (r, z) = (p[0].hypot(p[1]), p[2].abs());
            if r <= 0.3 && z <= 0.5 { (0.3 - r).min(0.5 - z) } else { (r - 0.3).max(0.0).hypot((z - 0.5).max(0.0)) }
        };
        let max = lod.lines().filter_map(|l| l.strip_prefix("f ")).flat_map(|l| l.split_whitespace()).map(|i| off(v[i.split('/').next().unwrap().parse::<usize>().unwrap() - 1])).fold(0.0, f64::max);
        worst.push((budget, max));
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(worst.iter().all(|w| w.1 <= 0.03), "farthest vertex off the cylinder per budget: {worst:?}");
}

/// The seam vertices kept on the plane can form a micro pocket there; it must not weld to a pinch.
#[test]
fn fix261_half_mode_torus_two_hoops_leaves_no_pinch() {
    let dir = std::env::temp_dir().join(format!("fym_fix261_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (n, m) = (64u32, 32u32);
    let mut obj = String::new();
    for j in 0..m {
        for i in 0..n {
            let (a, b) = (2.0 * PI * i as f64 / n as f64, 2.0 * PI * j as f64 / m as f64);
            let r = 0.35 + 0.12 * b.cos();
            writeln!(obj, "v {} {} {}", r * a.cos(), r * a.sin(), 0.12 * b.sin()).unwrap();
        }
    }
    for j in 0..m {
        for i in 0..n {
            let (p, q) = (j * n + i + 1, j * n + (i + 1) % n + 1);
            let (s, t) = ((j + 1) % m * n + (i + 1) % n + 1, (j + 1) % m * n + i + 1);
            writeln!(obj, "f {p} {q} {s}\nf {p} {s} {t}").unwrap();
        }
    }
    let hoop = |id: &str, z: f64| {
        let pts: Vec<[f64; 3]> = (0..48).map(|k| { let a = 2.0 * PI * k as f64 / 48.0; [0.3 * a.cos(), 0.3 * a.sin(), z] }).collect();
        serde_json::json!({"id": id, "points": pts, "keep": "exact"})
    };
    let guides = serde_json::json!({"version": 1, "symmetry": {"axis": "x", "offset": 0.0, "tolerance": 0.002}, "loops": [hoop("o", -0.2), hoop("p", 0.2)]});
    std::fs::write(dir.join("torus.obj"), obj).unwrap();
    std::fs::write(dir.join("g.json"), guides.to_string()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .current_dir(&dir)
        .args(["quad", "torus.obj", "-o", "out", "--budgets", "800,300", "--guides", "g.json", "--params", r#"{"guide":{"symmetry_mode":"half"}}"#])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("out/quad_report.json")).unwrap()).unwrap();
    let pinches: Vec<u64> = report["report"]["lods"].as_array().unwrap().iter().map(|l| l["check"]["pinch_vertices"].as_u64().unwrap()).collect();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(pinches, [0, 0]);
}
