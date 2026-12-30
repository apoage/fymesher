//! FYM-FIX329: the drops and changes the FIX328 audit listed as silent are said, one line each.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_fix329_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Runs the CLI in `dir`: (stdout JSON or null, stderr). Exit 0, 3 and 4 are accepted (the output is written).
fn run(dir: &Path, args: &[&str]) -> (serde_json::Value, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).current_dir(dir).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(matches!(o.status.code(), Some(0 | 3 | 4)), "{args:?}: {:?}\n{err}", o.status.code());
    (serde_json::from_slice(&o.stdout).unwrap_or_default(), err)
}

/// `line` is on stderr exactly once.
#[track_caller]
fn once(err: &str, line: &str) {
    assert_eq!(err.lines().filter(|l| *l == line).count(), 1, "want once: {line}\n{err}");
}

#[track_caller]
fn has_note(j: &serde_json::Value, note: &str) {
    let notes = j["notes"].as_array().cloned().unwrap_or_default();
    assert_eq!(notes.iter().filter(|n| n.as_str() == Some(note)).count(), 1, "want {note:?} in {notes:?}");
}

const Q: [[usize; 4]; 6] = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];

/// Vertex lines of an axis-aligned cube.
fn cube_v(at: [f64; 3], side: f64) -> String {
    let mut s = String::new();
    for v in 0..8 {
        let p = |k: usize| at[k] + side * ((v >> k) & 1) as f64;
        writeln!(s, "v {} {} {}", p(0), p(1), p(2)).unwrap();
    }
    s
}

/// The 12 triangles of a cube whose first vertex is `base` + 1.
fn cube_f(base: usize) -> String {
    let mut s = String::new();
    for q in Q {
        let a = q.map(|k| base + k + 1);
        writeln!(s, "f {} {} {}\nf {} {} {}", a[0], a[1], a[2], a[0], a[2], a[3]).unwrap();
    }
    s
}

fn cube() -> String {
    cube_v([0.0; 3], 1.0) + &cube_f(0)
}

fn quad_cube() -> String {
    let mut s = cube_v([0.0; 3], 1.0);
    for q in Q {
        writeln!(s, "f {} {} {} {}", q[0] + 1, q[1] + 1, q[2] + 1, q[3] + 1).unwrap();
    }
    s
}

/// Two concentric icospheres (1280 faces each): the inner one is hidden. `wall`: it faces inward (a double wall).
fn nested_spheres(wall: bool) -> String {
    let mut s = String::new();
    let mut base = 0;
    for r in [1.0, 0.5] {
        let m = fymesher_core::primitives::icosphere(r, 3);
        for p in &m.positions {
            writeln!(s, "v {} {} {}", p[0], p[1], p[2]).unwrap();
        }
        for t in &m.triangles {
            let [a, b, c] = t.map(|v| base + v + 1);
            let (b, c) = if wall && r < 1.0 { (c, b) } else { (b, c) };
            writeln!(s, "f {a} {b} {c}").unwrap();
        }
        base += m.positions.len() as u32;
    }
    s
}

#[test]
fn fix329_clean_names_a_large_part_dropped_whole() {
    let d = tmp("clean_large");
    std::fs::write(d.join("in.obj"), nested_spheres(true)).unwrap();
    let (j, err) = run(&d, &["clean", "in.obj", "-o", "out.obj"]);
    let line = "clean: dropped 1 of 2 parts (1 component of more than 64 triangles); the output keeps 1 part";
    once(&err, &format!("note: {line}"));
    has_note(&j, line);
    assert_eq!(j["parts_dropped"]["dropped"], 1);
}

/// A one-triangle glTF with a POINTS primitive, a light, an extension and extras.
fn scene_gltf(dir: &Path) {
    let pos: Vec<u8> = [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]].iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join("t.bin"), pos).unwrap();
    let j = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "extras": {"id": 7}}],
        "extensionsUsed": ["KHR_lights_punctual", "KHR_xmp_json_ld", "KHR_materials_unlit"],
        "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point"}]}},
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}, {"attributes": {"POSITION": 0}, "mode": 0}]}],
        "buffers": [{"byteLength": 36, "uri": "t.bin"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}]
    });
    std::fs::write(dir.join("s.gltf"), j.to_string()).unwrap();
}

#[test]
fn fix329_skipped_primitives_lights_extensions_and_extras_are_named() {
    let d = tmp("gltf");
    scene_gltf(&d);
    let (_, err) = run(&d, &["decimate", "s.gltf", "-o", "o.obj", "--target-faces", "4"]);
    once(&err, "note: 's.gltf': skipped 1 POINTS / LINES primitive(s): they are not surfaces");
    once(&err, "warning: the output keeps positions and faces only; dropped from the input: lights, glTF extensions, extras");
}

#[test]
fn fix329_obj_groups_are_named() {
    let d = tmp("groups");
    std::fs::write(d.join("g.obj"), format!("o box\ng lid\ns 1\n{}", cube())).unwrap();
    std::fs::write(d.join("off.obj"), format!("s off\n{}", cube())).unwrap();
    let (_, err) = run(&d, &["decimate", "g.obj", "-o", "o.obj", "--target-faces", "12"]);
    once(&err, "warning: the output keeps positions and faces only; dropped from the input: groups");
    let (_, err) = run(&d, &["decimate", "off.obj", "-o", "o2.obj", "--target-faces", "12"]);
    assert!(!err.contains("dropped from the input"), "{err}");
}

#[test]
fn fix329_triangulated_polygons_are_counted() {
    let d = tmp("poly");
    std::fs::write(d.join("q.obj"), quad_cube()).unwrap();
    let ply = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n\
               element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n";
    std::fs::write(d.join("q.ply"), ply).unwrap();
    let line = "note: 'q.obj': triangulated 6 polygon face(s) of more than 3 corners";
    once(&run(&d, &["info", "q.obj"]).1, line);
    once(&run(&d, &["info", "q.ply"]).1, "note: 'q.ply': triangulated 1 polygon face(s) of more than 3 corners");
    // a command whose report has notes holds the line there too
    let (j, err) = run(&d, &["clean", "q.obj", "-o", "c.obj"]);
    once(&err, line);
    has_note(&j, line.trim_start_matches("note: "));
    let (j, err) = run(&d, &["uv", "q.obj", "-o", "u.glb"]);
    once(&err, line);
    has_note(&j, line.trim_start_matches("note: "));
}

#[test]
fn fix329_degenerate_faces_are_said_on_every_loader() {
    let d = tmp("degen");
    std::fs::write(d.join("d.obj"), cube() + "f 1 1 2\n").unwrap();
    std::fs::write(d.join("w.json"), "{}").unwrap();
    std::fs::write(d.join("c.json"), "{}").unwrap();
    let line = "note: 'd.obj': the weld dropped 1 degenerate face(s) of 13";
    once(&run(&d, &["decimate", "d.obj", "-o", "a.obj", "--target-faces", "12", "--weights", "w.json"]).1, line);
    once(&run(&d, &["run", "builtin:decimate", "d.obj", "--set", "decimate.target_faces=12", "-o", "r"]).1, line);
    let (j, err) = run(&d, &["run", "builtin:decimate", "d.obj", "--attributes", "--set", "decimate.target_faces=12", "-o", "ra", "--save", "o.glb"]);
    once(&err, line);
    has_note(&j, line.trim_start_matches("note: "));
}

#[test]
fn fix329_decimate_says_a_pinch_split() {
    let d = tmp("pinch");
    // two cubes that share one corner
    let second = cube_v([1.0; 3], 1.0);
    let second: String = second.lines().skip(1).map(|l| format!("{l}\n")).collect();
    let mut s = cube_v([0.0; 3], 1.0) + &second;
    s += &cube_f(0);
    for q in Q {
        // vertex 0 of the second cube is vertex 8 (1-based) of the first; its others are 9..=15
        let a = q.map(|k| if k == 0 { 8 } else { 8 + k });
        writeln!(s, "f {} {} {}\nf {} {} {}", a[0], a[1], a[2], a[0], a[2], a[3]).unwrap();
    }
    std::fs::write(d.join("b.obj"), s).unwrap();
    let (j, err) = run(&d, &["decimate", "b.obj", "-o", "o.obj", "--target-faces", "24"]);
    assert_eq!(j["pinch_vertices_split"], 1, "{j}");
    once(&err, "note: decimate: split 1 pinch vertex(es)");
    attr_recipe(&d, "decimate.qem", serde_json::json!({"target_faces": 24}));
    run_note(&d, "b.obj", "decimate: split 1 pinch vertex(es)");
}

/// A closed genus-16 perforated plate (as in fix295): strict QEM stalls at 182 faces, below that the recovery runs.
fn plate() -> String {
    let solid: std::collections::BTreeSet<[i32; 3]> =
        (0..13).flat_map(|x| (0..13).map(move |y| [x, y, 0])).filter(|c| c[0] % 3 == 0 || c[1] % 3 == 0).collect();
    let sides: [([i32; 3], [[i32; 3]; 4]); 6] = [
        ([1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]),
        ([-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]),
        ([0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]),
        ([0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]),
        ([0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
        ([0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
    ];
    let mut ids: std::collections::BTreeMap<[i32; 3], usize> = Default::default();
    let (mut verts, mut faces) = (String::new(), String::new());
    for c in &solid {
        for (dir, quad) in &sides {
            if solid.contains(&[c[0] + dir[0], c[1] + dir[1], c[2] + dir[2]]) {
                continue;
            }
            let q = quad.map(|o| {
                let v = [c[0] + o[0], c[1] + o[1], c[2] + o[2]];
                let next = ids.len() + 1;
                *ids.entry(v).or_insert_with(|| {
                    writeln!(verts, "v {} {} {}", v[0], v[1], v[2]).unwrap();
                    next
                })
            });
            writeln!(faces, "f {} {} {}\nf {} {} {}", q[0], q[1], q[2], q[0], q[2], q[3]).unwrap();
        }
    }
    verts + &faces
}

#[test]
fn fix329_decimate_says_that_the_stall_recovery_ran() {
    let d = tmp("recovery");
    std::fs::write(d.join("p.obj"), plate()).unwrap();
    let (j, err) = run(&d, &["decimate", "p.obj", "-o", "o.obj", "--target-faces", "150", "--allow-volume-loss"]);
    let n = j["stats"]["recovery"]["collapses"].as_u64().unwrap_or_else(|| panic!("{j}"));
    once(&err, &format!("note: decimate: stall recovery ran: {n} collapse(s) after the strict pass stalled"));
    // The recipe's plain QEM uses legacy settings (no recovery); multipart actually runs it.
    let recipe = serde_json::json!({"recipe": 1, "id": "mp", "load": {"weld": {"mode": "exact"}}, "steps": [
        {"do": "run", "id": "v", "module": "analysis.visibility", "params": {}},
        {"do": "run", "id": "d", "module": "decimate.qem_multipart", "params": {"target_faces": 150}, "inputs": {"vis": "v"}}
    ]});
    std::fs::write(d.join("t.json"), recipe.to_string()).unwrap();
    run_note(&d, "p.obj", "decimate: stall recovery ran: 10 collapse(s) after the strict pass stalled");
}

#[test]
fn fix329_quad_names_a_stage_that_loses_parts() {
    let d = tmp("quad");
    // a large sphere and a far-away speck no coarse LOD can hold
    let mut s = String::new();
    let big = fymesher_core::primitives::icosphere(1.0, 3);
    let speck = fymesher_core::primitives::icosphere(0.004, 1);
    for p in &big.positions {
        writeln!(s, "v {} {} {}", p[0], p[1], p[2]).unwrap();
    }
    for p in &speck.positions {
        writeln!(s, "v {} {} {}", p[0] + 3.0, p[1], p[2]).unwrap();
    }
    for t in &big.triangles {
        writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1).unwrap();
    }
    let base = big.positions.len() as u32;
    for t in &speck.triangles {
        writeln!(s, "f {} {} {}", base + t[0] + 1, base + t[1] + 1, base + t[2] + 1).unwrap();
    }
    std::fs::write(d.join("in.obj"), s).unwrap();
    for args in [
        &["quad", "in.obj", "-o", "q", "--budgets", "300"][..],
        &["remesh", "in.obj", "-o", "r", "--mode", "quad", "--target-faces", "300"][..],
    ] {
        let (j, err) = run(&d, args);
        let notes: Vec<&str> = j["notes"].as_array().unwrap_or_else(|| panic!("{j}\n{err}")).iter().filter_map(|n| n.as_str()).collect();
        assert!(!notes.is_empty(), "{j}");
        for n in notes {
            assert!(n.starts_with("quad: ") && n.ends_with("(parts were dropped or merged)"), "{n}");
            once(&err, &format!("note: {n}"));
        }
    }
}

#[test]
fn fix329_voxel_says_that_hidden_parts_are_not_kept() {
    let d = tmp("voxel");
    std::fs::write(d.join("in.obj"), nested_spheres(false)).unwrap();
    let line = "voxel: the output has 1 part(s), the input 2: by design, hidden interior parts are not kept";
    for args in [&["voxel", "in.obj", "-o", "o.obj", "--cell", "0.1"][..], &["voxel", "in.obj", "-o", "l.obj", "--faces", "400"][..]] {
        let (j, err) = run(&d, args);
        once(&err, &format!("note: {line}"));
        has_note(&j, line);
    }
    attr_recipe(&d, "voxel.remesh", serde_json::json!({"cell": 0.1}));
    run_note(&d, "in.obj", line);
    let (j, err) = run(&d, &["run", "t.json", "in.obj", "--attributes", "-o", "attrs", "--save", "o.glb"]);
    once(&err, &format!("note: {line}"));
    has_note(&j, line);
}

#[test]
fn fix329_uv_puts_its_report_notes_on_stderr() {
    let d = tmp("uv");
    std::fs::write(d.join("in.obj"), format!("mtllib gone.mtl\nusemtl a\n{}", cube())).unwrap();
    let (j, err) = run(&d, &["uv", "in.obj", "-o", "o.glb"]);
    let notes = j["notes"].as_array().unwrap();
    assert!(!notes.is_empty(), "{j}");
    for n in notes.iter().filter_map(|n| n.as_str()) {
        let prefix = if n.contains("of the atlas is used") { "warning" } else { "note" };
        once(&err, &format!("{prefix}: {n}"));
    }
}

fn attr_recipe(dir: &Path, module: &str, params: serde_json::Value) {
    let r = serde_json::json!({"recipe": 1, "id": "t", "load": {"weld": {"mode": "exact"}},
        "steps": [{"do": "run", "id": "s", "module": module, "params": params}]});
    std::fs::write(dir.join("t.json"), r.to_string()).unwrap();
}

/// FIX355: the same note once on stderr and in both copies of the recipe summary.
#[track_caller]
fn run_note(dir: &Path, input: &str, line: &str) {
    let (j, err) = run(dir, &["run", "t.json", input, "-o", "recipe"]);
    once(&err, &format!("note: {line}"));
    has_note(&j, line);
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("recipe/run.json")).unwrap()).unwrap();
    assert_eq!(saved["notes"], j["notes"]);
}

#[test]
fn fix329_attribute_transfer_says_replaced_normals_and_synthesized_faces() {
    let d = tmp("transfer");
    // every vertex normal points inward: the transfer replaces them
    let m = fymesher_core::primitives::icosphere(1.0, 3);
    let mut s = String::new();
    for p in &m.positions {
        writeln!(s, "v {} {} {}\nvn {} {} {}", p[0], p[1], p[2], -p[0], -p[1], -p[2]).unwrap();
    }
    for t in &m.triangles {
        let [a, b, c] = t.map(|v| v + 1);
        writeln!(s, "f {a}//{a} {b}//{b} {c}//{c}").unwrap();
    }
    std::fs::write(d.join("in.obj"), s).unwrap();
    attr_recipe(&d, "remesh.tri", serde_json::json!({"target_faces": 500}));
    let (j, err) = run(&d, &["run", "t.json", "in.obj", "--attributes", "-o", "r", "--save", "o.glb"]);
    let n = j["notes"].as_array().unwrap().iter().filter_map(|n| n.as_str()).find(|n| n.starts_with("attrs transfer:") && n.contains("normal")).unwrap_or_else(|| panic!("{j}"));
    once(&err, &format!("note: {n}"));
    // an open box: the voxel surface caps the hole with faces that have no source
    let open: String = (cube_v([0.0; 3], 1.0) + &cube_f(0)).lines().filter(|l| !["f 5 6 8", "f 5 8 7"].contains(l)).map(|l| format!("{l}\n")).collect();
    std::fs::write(d.join("open.obj"), open).unwrap();
    attr_recipe(&d, "voxel.remesh", serde_json::json!({"target_faces": 2000}));
    let (j, err) = run(&d, &["run", "t.json", "open.obj", "--attributes", "-o", "v", "--save", "o.glb"]);
    let n = j["notes"].as_array().unwrap().iter().filter_map(|n| n.as_str()).find(|n| n.starts_with("voxel.remesh:") && n.contains("synthesized")).unwrap_or_else(|| panic!("{j}"));
    once(&err, &format!("note: {n}"));
}

#[test]
fn fix329_bake_names_what_low_baked_glb_does_not_carry() {
    let d = tmp("bake");
    // a UV'd cube, one cell of the atlas per side, with vertex colours and a material
    let mut s = String::from("mtllib m.mtl\n");
    for l in cube_v([0.0; 3], 1.0).lines() {
        writeln!(s, "{l} 1 0 0").unwrap();
    }
    for f in 0..6 {
        let (u, v) = ((f % 3) as f64 / 3.0, (f / 3) as f64 / 2.0);
        for (du, dv) in [(0.02, 0.02), (0.3, 0.02), (0.3, 0.45), (0.02, 0.45)] {
            writeln!(s, "vt {} {}", u + du, v + dv).unwrap();
        }
    }
    s += "usemtl a\n";
    for (f, q) in Q.iter().enumerate() {
        let c: Vec<String> = (0..4).map(|k| format!("{}/{}", q[k] + 1, 4 * f + k + 1)).collect();
        writeln!(s, "f {} {} {}\nf {} {} {}", c[0], c[1], c[2], c[0], c[2], c[3]).unwrap();
    }
    std::fs::write(d.join("low.obj"), s).unwrap();
    std::fs::write(d.join("m.mtl"), "newmtl a\nKd 1 0 0\n").unwrap();
    std::fs::write(d.join("high.obj"), cube_v([0.0; 3], 1.0) + &cube_f(0)).unwrap();
    let (j, err) = run(&d, &["bake", "--high", "high.obj", "--low", "low.obj", "-o", "out", "--maps", "normal", "--size", "64", "--rays", "1", "--backend", "cpu"]);
    let line = "bake: low_baked.glb holds positions, normals, UV set 0 and the baked material only; not carried from the low mesh: vertex colours, materials";
    once(&err, &format!("note: {line}"));
    has_note(&j, line);
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join("out/bake_report.json")).unwrap()).unwrap();
    has_note(&r, line);
    attr_recipe(&d, "bake.maps", serde_json::json!({"high": "high.obj", "bake": {"size": 64, "maps": ["normal"], "backend": "cpu"}}));
    run_note(&d, "low.obj", line);
    attr_recipe(&d, "bake.maps", serde_json::json!({"high": "high.obj", "bake": {"size": 64, "maps": ["normal"], "backend": "cpu", "write_glb": false}}));
    let (j, err) = run(&d, &["run", "t.json", "low.obj", "-o", "maps"]);
    assert!(!err.contains("low_baked.glb") && !j["notes"].to_string().contains("low_baked.glb"));
}
