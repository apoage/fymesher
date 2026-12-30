//! FYM-STR7: remeshing keeps every part, and decimation / attribute transfer keep the UV layout: area within 5 %,
//! no flipped face, no new chart. Judged on the written file.

mod str7_support;

use fymesher_core::TriMesh;
use str7_support::*;

fn plate() -> TriMesh {
    TriMesh::new(vec![[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [6.0, 1.0, 0.0], [5.0, 1.0, 0.0]], vec![[0, 1, 2], [0, 2, 3]])
}

/// remesh (default, and the attribute-carrying recipe) of `mesh`: every input part has an output part with at least
/// 90 % of its area, and nothing lies outside the input's bounds
fn assert_parts_kept(tag: &str, mesh: &TriMesh) {
    let runs: [(&str, &[&str], &str); 2] = [("default", &["remesh", "in.obj", "-o", "o.obj"], "o.obj"), ("attributes", &["run", "builtin:remesh", "in.obj", "-o", "r", "--attributes", "--save", "m.obj"], "r/m.obj")];
    for (name, args, file) in runs {
        let d = dir(&format!("remesh_{tag}_{name}"));
        save(&d.join("in.obj"), mesh);
        let r = fym(&d, args);
        assert_eq!(r.code, 0, "{tag} {name}: {}", r.stderr);
        let (input, out) = (load(&d.join("in.obj")), load(&d.join(file)));
        assert_inside(&format!("{tag} {name}"), &input, &out, 1e-6);
        let got = parts(&out);
        for p in parts(&input) {
            let g = nearest(&p, &got);
            assert!(g.area >= 0.9 * p.area, "{tag} {name}: part at {:?} has {} of its area {}", p.center, g.area, p.area);
        }
        assert_eq!(got.len(), parts(&input).len(), "{tag} {name}: parts");
    }
}

#[test]
fn str7_remesh_keeps_every_part_and_stays_inside_the_input() {
    assert_parts_kept("parts", &join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0]), plate()]));
}

/// FYM-STR7 D5, fixed by FYM-FIX334 (per-part sizing). Spheres r 1.0, r 0.3 and r 0.02 (80 faces) and a unit plate,
/// default remesh: main 203f27e4 kept 46 % of the small one's area.
#[test]
fn str7_remesh_keeps_the_area_of_a_tiny_part() {
    assert_parts_kept("tiny", &join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0]), ball(0.02, 1, [-3.0, 0.0, 0.0]), plate()]));
}

/// a long thin closed part (80 faces): its diagonal is long, so per-part sizing leaves it at the model's edge
fn needle(centre: [f64; 3]) -> TriMesh {
    let mut m = ball(1.0, 1, [0.0; 3]);
    for p in &mut m.positions {
        *p = [centre[0] + 0.02 * p[0], centre[1] + 0.02 * p[1], centre[2] + 0.6 * p[2]];
    }
    m
}

/// FYM-FIX331: a part that keeps less than 90 % of its area is named with its ratio, on stderr and in `notes` (the
/// default remesh, the recipe and the attribute-carrying recipe); a run whose parts all keep their area says nothing.
#[test]
fn fix331_remesh_names_a_part_that_loses_area() {
    let tiny = join(&[ball(1.0, 3, [0.0; 3]), needle([-3.0, 0.0, 0.0]), ball(0.3, 2, [3.0, 0.0, 0.0])]);
    let whole = join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0])]);
    let runs: [(&str, &[&str]); 3] = [
        ("default", &["remesh", "in.obj", "-o", "o.obj"]),
        ("recipe", &["run", "builtin:remesh", "in.obj", "-o", "r"]),
        ("attributes", &["run", "builtin:remesh", "in.obj", "-o", "r", "--attributes"]),
    ];
    for (name, args) in runs {
        for (tag, mesh, want) in [("tiny", &tiny, 1), ("whole", &whole, 0)] {
            let d = dir(&format!("fix331_{tag}_{name}"));
            save(&d.join("in.obj"), mesh);
            let r = fym(&d, args);
            assert_eq!(r.code, 0, "{tag} {name}: {}", r.stderr);
            let said: Vec<&str> = r.stderr.lines().filter(|l| l.starts_with("note: ") && l.contains("of its input surface area")).collect();
            assert_eq!(said.len(), want, "{tag} {name}: {}", r.stderr);
            let notes: Vec<&str> = r.json["notes"].as_array().into_iter().flatten().filter_map(|n| n.as_str()).filter(|n| n.contains("of its input surface area")).collect();
            // a recipe run without `--attributes` has no `notes` list: its step report carries the parts
            if name == "recipe" {
                let listed = r.json.pointer("/steps/0/report/detail/shrunk_parts").and_then(|p| p.as_array()).map_or(0, Vec::len);
                assert_eq!(listed, want, "{tag} {name}: {}", r.json);
            } else {
                assert_eq!(notes.len(), want, "{tag} {name}: {}", r.json);
            }
            if want == 1 {
                // the ratio the file shows: the part nearest the needle's centre
                let file = if name == "default" { "o.obj" } else { "r" };
                let part = "part 3 of 3 (80 faces, centred at -3.0000 ";
                assert!(said[0].contains(part) && notes.iter().all(|n| said[0].contains(n)), "{tag} {name}: {}", said[0]);
                if file == "o.obj" {
                    let (input, out) = (parts(mesh), parts(&load(&d.join(file))));
                    let small = input.iter().find(|p| p.faces == 80).unwrap();
                    let ratio = nearest(small, &out).area / small.area;
                    assert!(said[0].contains(&format!("keeps {:.1} %", 100.0 * ratio)), "{ratio}: {}", said[0]);
                }
            }
        }
    }
}

/// a torus with one UV chart in the unit square (seams along both loops)
fn uv_torus(path: &std::path::Path) {
    let (nu, nv) = (48usize, 24usize);
    let mut s = String::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (std::f64::consts::TAU * i as f64 / nu as f64, std::f64::consts::TAU * j as f64 / nv as f64);
            let r = 1.0 + 0.4 * v.cos();
            s += &format!("v {} {} {}\n", r * u.cos(), r * u.sin(), 0.4 * v.sin());
        }
    }
    for i in 0..=nu {
        for j in 0..=nv {
            s += &format!("vt {} {}\n", i as f64 / nu as f64, j as f64 / nv as f64);
        }
    }
    for i in 0..nu {
        for j in 0..nv {
            let c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(a, b)| format!("{}/{}", (a % nu) * nv + b % nv + 1, a * (nv + 1) + b + 1));
            s += &format!("f {} {} {}\nf {} {} {}\n", c[0], c[1], c[2], c[0], c[2], c[3]);
        }
    }
    std::fs::write(path, s).unwrap();
}

struct Uv {
    faces: usize,
    area: f64,
    flipped: usize,
    charts: usize,
}

/// the UV layout of an OBJ file; a chart = faces joined by a shared (vertex, uv) corner
fn uv(path: &std::path::Path) -> Uv {
    let text = std::fs::read_to_string(path).unwrap();
    let mut vt: Vec<[f64; 2]> = Vec::new();
    let mut ids = std::collections::HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut faces = Vec::new();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let (mut area, mut flipped) = (0.0, 0);
    for l in text.lines() {
        let mut w = l.split_whitespace();
        match w.next() {
            Some("vt") => vt.push([0; 2].map(|_| w.next().unwrap().parse().unwrap())),
            Some("f") => {
                let corners: Vec<(u32, usize)> = w
                    .map(|c| {
                        let mut i = c.split('/');
                        (i.next().unwrap().parse().unwrap(), i.next().expect("a face without UV").parse::<usize>().unwrap() - 1)
                    })
                    .collect();
                assert_eq!(corners.len(), 3);
                let [a, b, c] = [0, 1, 2].map(|k| vt[corners[k].1]);
                let s = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2.0;
                area += s.abs();
                flipped += usize::from(s <= 0.0);
                let k: Vec<usize> = corners
                    .iter()
                    .map(|&(v, t)| {
                        let key = (v, vt[t].map(|x| (x * 1e6).round() as i64));
                        let n = parent.len();
                        *ids.entry(key).or_insert_with(|| {
                            parent.push(n);
                            n
                        })
                    })
                    .collect();
                for x in &k[1..] {
                    let (a, b) = (find(&mut parent, k[0]), find(&mut parent, *x));
                    parent[a] = b;
                }
                faces.push(k[0]);
            }
            _ => {}
        }
    }
    let charts: std::collections::HashSet<usize> = faces.iter().map(|&k| find(&mut parent, k)).collect();
    Uv { faces: faces.len(), area, flipped, charts: charts.len() }
}

#[test]
fn str7_uv_layout_survives_decimation_and_attribute_transfer() {
    let runs: [(&str, &str); 5] = [
        ("decimate", "decimate.target_faces=600"),
        ("decimate-vis", "decimate.target_faces=600"),
        ("game-multipart", "decimate.target_faces=600"),
        ("remesh", "budget.tris=1500"),
        ("remesh-budget", "budget.tris=1500"),
    ];
    for (recipe, set) in runs {
        let d = dir(&format!("uv_{recipe}"));
        uv_torus(&d.join("in.obj"));
        let r = fym(&d, &["run", &format!("builtin:{recipe}"), "in.obj", "-o", "r", "--attributes", "--set", set, "--save", "m.obj"]);
        assert_eq!(r.code, 0, "{recipe}: {}", r.stderr);
        let (a, b) = (uv(&d.join("in.obj")), uv(&d.join("r/m.obj")));
        assert_eq!((a.flipped, a.charts), (0, 1), "fixture");
        assert!(b.faces > 0 && b.faces != a.faces, "{recipe}: {} faces", b.faces);
        assert!((b.area - a.area).abs() <= 0.05 * a.area, "{recipe}: UV area {} of {}", b.area, a.area);
        assert_eq!(b.flipped, 0, "{recipe}: flipped UV faces");
        assert!(b.charts <= a.charts, "{recipe}: {} charts from {}", b.charts, a.charts);
    }
}

/// FYM-FIX334 (FIX331 review, finding 1): past 8 parts the note points at `shrunk_parts`, which every report that
/// carries the note has (`run --attributes` had none).
#[test]
fn fix334_more_than_eight_shrunk_parts_are_listed_in_every_report() {
    let mut meshes = vec![ball(1.0, 3, [0.0; 3])];
    meshes.extend((0..10).map(|k| needle([2.0 + 0.3 * k as f64, 0.0, 0.0])));
    let mesh = join(&meshes);
    let runs: [(&str, &[&str], &str); 2] = [("default", &["remesh", "in.obj", "-o", "o.obj"], "/shrunk_parts"), ("attributes", &["run", "builtin:remesh", "in.obj", "-o", "r", "--attributes"], "/remesh/0/shrunk_parts")];
    for (name, args, at) in runs {
        let d = dir(&format!("fix334_many_{name}"));
        save(&d.join("in.obj"), &mesh);
        let r = fym(&d, args);
        assert_eq!(r.code, 0, "{name}: {}", r.stderr);
        assert!(r.stderr.contains("2 more part(s) keep less than 90 % of their input surface area (see shrunk_parts)"), "{name}: {}", r.stderr);
        assert_eq!(r.json.pointer(at).and_then(|p| p.as_array()).map(Vec::len), Some(10), "{name}: {}", r.json);
    }
}

/// FYM-FIX334: `remesh --mode quad` has no per-part sizing, so it says which part a LOD shrank.
#[test]
fn fix334_quad_remesh_names_a_part_that_loses_area() {
    let d = dir("fix334_quad");
    save(&d.join("in.obj"), &join(&[ball(1.0, 3, [0.0; 3]), needle([-3.0, 0.0, 0.0])]));
    let r = fym(&d, &["remesh", "in.obj", "-o", "lods", "--mode", "quad", "--target-faces", "1000"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let lod = load(&d.join("lods/lod0_v01.glb"));
    let input = parts(&load(&d.join("in.obj")));
    let small = input.iter().find(|p| p.faces == 80).unwrap();
    let got = parts(&lod);
    let kept = if got.len() == 2 { nearest(small, &got).area / small.area } else { 0.0 };
    let said = r.stderr.lines().any(|l| l.starts_with("note: quad: LOD 0: part 2 of 2 (80 faces") && l.contains("of its input surface area"));
    assert_eq!(said, kept < 0.9, "kept {kept}: {}", r.stderr);
    assert!(said, "the fixture must shrink: kept {kept}");
}

/// FYM-FIX334: an explicit `--target-edge` is taken literally (no per-part sizing), so the small ball still shrinks.
#[test]
fn fix334_an_explicit_target_edge_is_not_shortened_for_a_small_part() {
    let d = dir("fix334_edge");
    save(&d.join("in.obj"), &join(&[ball(1.0, 3, [0.0; 3]), ball(0.02, 1, [-3.0, 0.0, 0.0]), plate()]));
    let r = fym(&d, &["remesh", "in.obj", "-o", "o.obj", "--target-edge", "0.0945"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stderr.contains("of its input surface area"), "{}", r.stderr);
}

/// FYM-FIX346: under a face budget that is enough for both, a small part beside a large one keeps its area and the
/// budget is met.
#[test]
fn fix346_a_face_budget_keeps_a_small_part() {
    for faces in [3200usize, 800] {
        let d = dir(&format!("fix346_budget_{faces}"));
        let mesh = join(&[ball(1.0, 4, [0.0; 3]), ball(0.06, 2, [1.6, 0.0, 0.0])]);
        save(&d.join("in.obj"), &mesh);
        let r = fym(&d, &["remesh", "in.obj", "-o", "o.obj", "--target-faces", &faces.to_string()]);
        assert_eq!(r.code, 0, "{faces}: {}", r.stderr);
        let out = load(&d.join("o.obj"));
        let got = parts(&out);
        for p in parts(&mesh) {
            let g = nearest(&p, &got);
            assert!(g.area >= 0.9 * p.area, "{faces}: part at {:?} has {} of its area {}: {}", p.center, g.area, p.area, r.stderr);
        }
        assert_eq!(got.len(), 2, "{faces}");
        let ratio = out.n_faces() as f64 / faces as f64;
        assert!((0.9..=1.1).contains(&ratio), "{faces}: {} faces", out.n_faces());
    }
}

/// FYM-FIX346: the same through the guarded path (and its retirement step), where the small part is below the
/// sub-resolution area of the budget.
#[test]
fn fix346_a_guarded_budget_does_not_retire_a_sized_part() {
    let d = dir("fix346_guarded");
    let mesh = join(&[ball(1.0, 4, [0.0; 3]), ball(0.03, 2, [1.6, 0.0, 0.0])]);
    save(&d.join("in.obj"), &mesh);
    let r = fym(&d, &["remesh", "in.obj", "-o", "o.obj", "--target-faces", "3200", "--guarded"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let out = load(&d.join("o.obj"));
    let got = parts(&out);
    assert_eq!(got.len(), 2, "{}", r.stderr);
    for p in parts(&mesh) {
        assert!(nearest(&p, &got).area >= 0.9 * p.area, "{}", r.stderr);
    }
    assert!((0.9..=1.1).contains(&(out.n_faces() as f64 / 3200.0)), "{} faces", out.n_faces());
}

/// FYM-FIX346 (FIX334 review, findings 1 and 4): `--mode quad` names a part that vanished, and past 8 parts the note's
/// `shrunk_parts` is in the summary.
#[test]
fn fix346_quad_names_vanished_parts_and_lists_them() {
    let d = dir("fix346_quad");
    let mut meshes = vec![ball(1.0, 3, [0.0; 3])];
    meshes.extend((0..10).map(|k| needle([2.0 + 0.3 * k as f64, 0.0, 0.0])));
    save(&d.join("in.obj"), &join(&meshes));
    let r = fym(&d, &["remesh", "in.obj", "-o", "lods", "--mode", "quad", "--target-faces", "1000"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let listed = r.json["shrunk_parts"].as_array().map_or(0, Vec::len);
    let lod = load(&d.join("lods/lod0_v01.glb"));
    let kept: Vec<_> = parts(&lod);
    let input = parts(&load(&d.join("in.obj")));
    let lost = input.iter().filter(|p| !kept.iter().any(|g| g.area >= 0.9 * p.area && (g.center[0] - p.center[0]).abs() < 0.1)).count();
    assert!(lost > 8, "the fixture must shrink more than 8 parts: {lost}");
    assert_eq!(listed, lost, "{}", r.json);
    assert!(r.stderr.contains("(see shrunk_parts)"), "{}", r.stderr);
}

/// The most faces a part may take when a budget sizes it on its own edge (its bounding-box diagonal / 8).
fn own_faces(p: &TriMesh) -> usize {
    let side = |k: usize| {
        let x = p.positions.iter().map(|q| q[k]);
        x.clone().fold(f64::NEG_INFINITY, f64::max) - x.fold(f64::INFINITY, f64::min)
    };
    let edge = (0..3).map(|k| side(k).powi(2)).sum::<f64>().sqrt() / 8.0;
    (4.0 * p.area() / (3f64.sqrt() * edge * edge)) as usize
}

/// FYM-FIX346b: the small parts that a budget sizes never hold more than their own faces, whatever stage ends the run,
/// and the main body gets the rest. The first run: main body 120 faces, small part 1280, before the fix.
#[test]
fn fix346b_a_dense_small_part_does_not_starve_the_main_body() {
    let one = vec![ball(1.0, 4, [0.0; 3]), ball(0.06, 3, [1.6, 0.0, 0.0])];
    let denser = vec![ball(1.0, 4, [0.0; 3]), ball(0.06, 4, [1.6, 0.0, 0.0])];
    let three = vec![ball(1.0, 4, [0.0; 3]), ball(0.06, 3, [1.6, 0.0, 0.0]), ball(0.1, 4, [-1.6, 0.0, 0.0]), ball(0.03, 3, [0.0, 1.6, 0.0])];
    let runs: [(&str, &[TriMesh], usize, &[&str]); 8] = [
        ("trim", &one, 1400, &["--guarded", "--iterations", "0"]),
        ("trim_raw", &one, 1400, &["--guarded", "--iterations", "0", "--predecimate", "0"]),
        ("denser", &denser, 800, &["--guarded", "--iterations", "0", "--predecimate", "0"]),
        ("three_trim", &three, 2000, &["--guarded", "--iterations", "0"]),
        ("three_guarded", &three, 2000, &["--guarded"]),
        ("three", &three, 2000, &[]),
        ("one_step", &denser, 800, &["--iterations", "1", "--budget-iterations", "0", "--guarded"]),
        ("coarse", &one, 700, &[]),
    ];
    for (tag, meshes, faces, extra) in runs {
        let d = dir(&format!("fix346b_{tag}"));
        save(&d.join("in.obj"), &join(meshes));
        let n = faces.to_string();
        let mut args = vec!["remesh", "in.obj", "-o", "o.obj", "--target-faces", &n];
        args.extend(extra);
        let r = fym(&d, &args);
        assert_eq!(r.code, 0, "{tag}: {}", r.stderr);
        let out = load(&d.join("o.obj"));
        let got = parts(&out);
        assert_eq!(got.len(), meshes.len(), "{tag}: {}", r.stderr);
        let reserve: usize = meshes[1..].iter().map(own_faces).sum();
        let mut small = 0;
        for m in &meshes[1..] {
            let p = parts(m).remove(0);
            let g = nearest(&p, &got);
            assert!(g.area >= 0.9 * p.area, "{tag}: part at {:?} has {} of its area {}", p.center, g.area, p.area);
            small += g.faces;
        }
        assert!(small <= reserve, "{tag}: the small parts hold {small} faces, their reserve is {reserve}");
        let main = out.n_faces() - small;
        assert!(main as f64 >= 0.9 * faces as f64 - reserve as f64 && out.n_faces() as f64 <= 1.1 * faces as f64, "{tag}: main body {main} of {faces}, small parts {small}");
    }
}

/// FYM-FIX346b: the 80-face ball of the `tiny` fixture is below the area of 2.5 faces and has fewer faces than its own
/// edge would give it, so a budget does not size it. What it keeps then depends on the vertex order of the input: the
/// same ball keeps 24 faces and 46 % of its area in the order of `primitives::icosphere`, and 52 faces and 94 % in that
/// of trimesh. Below 90 % it is named.
#[test]
fn fix346b_a_ball_too_coarse_to_size_is_left_to_the_models_edge() {
    let trimesh = load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fix346_ball80.obj"));
    for (tag, small, faces, share) in [("icosphere", ball(0.02, 1, [-3.0, 0.0, 0.0]), 24, 0.463), ("trimesh", trimesh, 52, 0.937)] {
        assert!((small.area() - ball(0.02, 1, [0.0; 3]).area()).abs() < 1e-9 && small.n_faces() == 80, "{tag}: the same ball");
        for budget in ["3200", "800"] {
            let d = dir(&format!("fix346b_tiny_{tag}_{budget}"));
            save(&d.join("in.obj"), &join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0]), small.clone(), plate()]));
            let r = fym(&d, &["remesh", "in.obj", "-o", "o.obj", "--target-faces", budget]);
            assert_eq!(r.code, 0, "{tag} {budget}: {}", r.stderr);
            let p = parts(&small).remove(0);
            let got = parts(&load(&d.join("o.obj")));
            let g = nearest(&p, &got);
            assert_eq!(g.faces, faces, "{tag} {budget}");
            assert!((g.area / p.area - share).abs() < 0.005, "{tag} {budget}: {}", g.area / p.area);
            assert_eq!(r.stderr.contains("part 3 of 4 (80 faces"), share < 0.9, "{tag} {budget}: {}", r.stderr);
        }
    }
}
