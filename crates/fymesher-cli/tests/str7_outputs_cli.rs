//! FYM-STR7: what every command that writes a mesh owes its caller, checked on the written file: vertices inside the
//! input's bounds, the same bytes at one thread and at four, no new parts and no silently dropped part, and an honest
//! budget for decimation.

mod str7_support;

use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use str7_support::*;

/// (name, arguments, mesh files the command writes, bounds tolerance as a share of the input's bbox diagonal)
const WRITERS: &[(&str, &[&str], &[&str], f64)] = &[
    ("clean", &["clean", "in.obj", "-o", "o.obj"], &["o.obj"], 1e-6),
    // QEM places a vertex off the input surface; 0.5 % of the diagonal is what a curved part needs
    // FYM-FIX333: the small parts of "three" reach their own volume bound above 400 faces; this test is about the writers
    ("decimate", &["decimate", "in.obj", "-o", "o.obj", "--target-faces", "400", "--allow-volume-loss"], &["o.obj"], 0.005),
    ("decimate_keep", &["decimate", "in.obj", "-o", "o.obj", "--target-faces", "400", "--keep-components", "--allow-volume-loss"], &["o.obj"], 0.005),
    ("remesh", &["remesh", "in.obj", "-o", "o.obj", "--target-faces", "800"], &["o.obj"], 1e-6),
    ("remesh_quad", &["remesh", "in.obj", "-o", "m", "--mode", "quad", "--target-faces", "800"], &["m/lod0_quads_v01.obj"], 0.01),
    ("quad", &["quad", "in.obj", "--out", "q", "--budgets", "600,300"], &["q/lod0_quads_v01.obj", "q/lod0_v01.glb", "q/lod1_quads_v01.obj"], 0.01),
    ("voxel", &["voxel", "in.obj", "-o", "o.obj", "--faces", "800"], &["o.obj"], 0.005),
    ("voxel_budgets", &["voxel", "in.obj", "-o", "v", "--budgets", "800,300"], &["v/lod0.glb", "v/lod1.glb"], 0.01),
    ("uv", &["uv", "in.obj", "-o", "o.obj"], &["o.obj"], 1e-6),
    ("visibility", &["visibility", "in.obj", "-o", "o.obj"], &["o.obj"], 1e-6),
    ("field", &["field", "in.obj", "-o", "f", "--predecimate", "800"], &["f/work.glb"], 0.005),
    ("run_work", &["run", "builtin:work", "in.obj", "-o", "r", "--save", "m.obj", "--set", "work.target_faces=800"], &["r/m.obj"], 0.005),
    ("run_decimate_attributes", &["run", "builtin:decimate", "in.obj", "-o", "r", "--attributes", "--set", "decimate.target_faces=400", "--save", "m.obj"], &["r/m.obj"], 0.005),
    ("run_decimate_vis", &["run", "builtin:decimate-vis", "in.obj", "-o", "r", "--set", "decimate.target_faces=400", "--save", "m.obj"], &["r/m.obj"], 0.005),
    ("run_game_multipart", &["run", "builtin:game-multipart", "in.obj", "-o", "r", "--set", "decimate.target_faces=400", "--save", "m.obj"], &["r/m.obj"], 0.005),
    ("run_remesh_budget", &["run", "builtin:remesh-budget", "in.obj", "-o", "r", "--set", "budget.tris=600", "--save", "m.obj"], &["r/m.obj"], 0.005),
    ("run_remesh_attributes", &["run", "builtin:remesh", "in.obj", "-o", "r", "--attributes", "--save", "m.obj"], &["r/m.obj"], 1e-6),
];

/// two small meshes: one sphere; a sphere, a smaller one and a crumb
fn fixtures() -> [(&'static str, fymesher_core::TriMesh); 2] {
    [("one", ball(1.0, 3, [0.0; 3])), ("three", join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0]), ball(0.02, 1, [-3.0, 0.0, 0.0])]))]
}

fn files(dir: &Path, base: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, base, out);
        } else if matches!(p.extension().and_then(|x| x.to_str()), Some("obj" | "glb" | "ply" | "png" | "f32")) {
            out.insert(p.strip_prefix(base).unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap());
        }
    }
}

/// Each writer on each fixture at 1 and at 4 threads: exit 0, identical mesh files, every vertex inside the input's
/// bounds, at most the input's parts, and fewer parts only with a note that says so.
#[test]
fn str7_every_writer_keeps_bounds_parts_and_bytes_at_one_and_four_threads() {
    let mut bad = Vec::new();
    for (fx, mesh) in fixtures() {
        for (name, args, meshes, tol) in WRITERS {
            let tag = format!("{name} on {fx}");
            let mut seen: Vec<BTreeMap<String, Vec<u8>>> = Vec::new();
            for threads in ["1", "4"] {
                let d = dir(&format!("w_{name}_{fx}_{threads}"));
                save(&d.join("in.obj"), &mesh);
                let r = fym_env(&d, &[("RAYON_NUM_THREADS", threads)], args);
                assert_eq!(r.code, 0, "{tag}: {}", r.stderr);
                let input = load(&d.join("in.obj"));
                let n_in = parts(&input).len();
                for f in meshes.iter() {
                    let out = load(&d.join(f));
                    assert_inside(&format!("{tag} {f}"), &input, &out, *tol);
                    let n_out = parts(&out).len();
                    // every dropped part is named: a note line that speaks of parts or components
                    let noted = r.stderr.lines().any(|l| l.contains("note:") && (l.contains("part") || l.contains("component")));
                    if n_out > n_in || (n_out < n_in && !noted) {
                        bad.push(format!("{tag} {f}: {n_in} parts in, {n_out} out, stderr: {}", r.stderr));
                    }
                }
                let mut m = BTreeMap::new();
                files(&d, &d, &mut m);
                m.remove("in.obj");
                seen.push(m);
            }
            assert!(!seen[0].is_empty(), "{tag}: nothing written");
            for k in seen[0].keys().chain(seen[1].keys()) {
                if seen[0].get(k) != seen[1].get(k) {
                    bad.push(format!("{tag}: {k} differs between 1 and 4 threads"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Decimation is honest about its budget on the written file, on every path: at most the budget's faces, or exit 4 and
/// a stated reason; and always fewer faces than an over-budget input.
#[test]
fn str7_decimate_meets_the_budget_on_the_file_or_exits_4_and_says_why() {
    let d = dir("budget");
    let mesh = join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0])]);
    save(&d.join("in.obj"), &mesh);
    let weights = serde_json::json!({ "face_weights": vec![1.0; mesh.n_faces()] }).to_string();
    std::fs::write(d.join("w.json"), weights).unwrap();
    let faces_in = load(&d.join("in.obj")).n_faces();
    let mut bad = Vec::new();
    let mut missed = 0;
    let paths: [(&str, &[&str]); 8] = [
        ("main", &["decimate", "in.obj", "-o", "o.obj", "--stall-recovery", "off", "--target-faces"]),
        ("recovery", &["decimate", "in.obj", "-o", "o.obj", "--stall-recovery", "on", "--target-faces"]),
        ("keep", &["decimate", "in.obj", "-o", "o.obj", "--keep-components", "--target-faces"]),
        ("weights", &["decimate", "in.obj", "-o", "o.obj", "--weights", "w.json", "--target-faces"]),
        ("recipe", &["run", "builtin:decimate", "in.obj", "-o", "r", "--save", "o.obj", "--set"]),
        ("guard", &["run", "builtin:decimate", "in.obj", "-o", "r", "--save", "o.obj", "--set", "decimate.stall_guard=true", "--set"]),
        ("vis", &["run", "builtin:decimate-vis", "in.obj", "-o", "r", "--save", "o.obj", "--set"]),
        ("multipart", &["run", "builtin:game-multipart", "in.obj", "-o", "r", "--save", "o.obj", "--set"]),
    ];
    for (name, args) in paths {
        for budget in [4usize, 40, 400] {
            let tag = format!("{name} budget {budget}");
            let value = if args.last() == Some(&"--set") { format!("decimate.target_faces={budget}") } else { budget.to_string() };
            let out = if args[0] == "run" { d.join("r/o.obj") } else { d.join("o.obj") };
            let _ = std::fs::remove_file(&out);
            let mut a = args.to_vec();
            a.push(&value);
            let r = fym(&d, &a);
            assert!(out.is_file(), "{tag}: no mesh written, exit {}: {}", r.code, r.stderr);
            let faces = load(&out).n_faces();
            let says_why = r.json["budget_missed"] == Value::Bool(true)
                && r.json["budget_check"]["missed"][0]["stop_reason"].as_str().is_some_and(|s| !s.is_empty())
                && r.stderr.contains("budget missed");
            let honest = if faces <= budget { r.code == 0 } else { r.code == 4 && says_why };
            missed += usize::from(faces > budget);
            if !honest || faces >= faces_in {
                bad.push(format!("{tag}: {faces} faces of {faces_in}, exit {}, {} {}", r.code, r.json["budget_check"], r.stderr));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
    assert!(missed > 0, "fixture: at least one budget must be out of reach");
}
