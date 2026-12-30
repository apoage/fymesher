//! FYM-FIX328: what a command drops or changes is said, one line each; a note changes no output byte.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_fix328_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(dir: &Path, args: &[&str], envs: &[(&str, &str)]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).current_dir(dir).args(args).envs(envs.iter().copied()).output().unwrap();
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into(), String::from_utf8_lossy(&o.stderr).into())
}

/// Closed unit cubes in a row, 3 apart (12 triangles each); `head` goes first, `corner` formats a face corner.
fn cubes(n: usize) -> String {
    const Q: [[usize; 4]; 6] = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let mut s = String::new();
    for c in 0..n {
        for v in 0..8 {
            writeln!(s, "v {} {} {}", 3 * c + (v & 1), (v >> 1) & 1, (v >> 2) & 1).unwrap();
        }
        for q in Q {
            let a = q.map(|k| 8 * c + k + 1);
            writeln!(s, "f {} {} {}\nf {} {} {}", a[0], a[1], a[2], a[0], a[2], a[3]).unwrap();
        }
    }
    s
}

const CLEAN_LINE: &str = "clean: dropped 19 of 20 parts (19 small components of at most 64 triangles); the output keeps 1 part";

#[test]
fn fix328_clean_names_the_parts_it_drops() {
    let d = tmp("clean");
    std::fs::write(d.join("twenty.obj"), cubes(20)).unwrap();
    std::fs::write(d.join("one.obj"), cubes(1)).unwrap();
    let (rc, out, err) = run(&d, &["clean", "twenty.obj", "-o", "out.obj", "--report", "r.json"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert_eq!(err.lines().filter(|l| *l == format!("note: {CLEAN_LINE}")).count(), 1, "{err}");
    let j: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(j["notes"], serde_json::json!([CLEAN_LINE]));
    assert_eq!(j["parts_dropped"], serde_json::json!({"parts_in": 20, "parts_kept": 1, "dropped": 19, "small": 19, "max_faces": 64}));
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join("r.json")).unwrap()).unwrap();
    assert_eq!(r["parts_dropped"]["dropped"], 19);
    assert_eq!(r["summary"]["notes"], serde_json::json!([CLEAN_LINE]));
    // nothing dropped: no line, no field
    let (rc, out, err) = run(&d, &["clean", "one.obj", "-o", "one_out.obj"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(!err.contains("dropped 0") && !err.contains("note:"), "{err}");
    assert!(!out.contains("parts_dropped") && !out.contains("\"notes\""), "{out}");
}

#[test]
fn fix328_run_names_the_parts_a_clean_step_drops_with_and_without_attributes() {
    let d = tmp("run_clean");
    std::fs::write(d.join("twenty.obj"), cubes(20)).unwrap();
    std::fs::write(
        d.join("r.json"),
        r#"{"recipe":1,"id":"c","steps":[{"do":"run","id":"cl","module":"clean.t210"}]}"#,
    )
    .unwrap();
    let (rc, _, err) = run(&d, &["run", "r.json", "twenty.obj", "-o", "plain", "--save", "m.obj"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains(&format!("note: {CLEAN_LINE} (step cl)\n")), "{err}");
    let (rc, out, err) = run(&d, &["run", "r.json", "twenty.obj", "-o", "attrs", "--attributes", "--save", "m.obj"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains(&format!("note: {CLEAN_LINE} (step cl)\n")), "{err}");
    let j: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(j["notes"].as_array().unwrap().iter().any(|n| *n == format!("{CLEAN_LINE} (step cl)")), "{out}");
    assert_eq!(j["clean"][0]["parts_dropped"]["dropped"], 19);
}

#[test]
fn fix328_a_snapshot_that_cannot_be_written_is_said() {
    let d = tmp("snap");
    std::fs::write(d.join("in.obj"), cubes(1)).unwrap();
    std::fs::write(d.join("not_a_dir"), b"x").unwrap();
    let bad = d.join("not_a_dir").join("sub");
    let (rc, _, err) = run(&d, &["clean", "in.obj", "-o", "out.obj"], &[("FYMESHER_SCRATCH_DIR", bad.to_str().unwrap())]);
    assert_eq!(rc, 0, "{err}");
    let line = err.lines().find(|l| l.contains("warning: the retry snapshot could not be written to")).unwrap_or_else(|| panic!("{err}"));
    assert!(line.contains(bad.to_str().unwrap()) && line.ends_with("it is held in memory"), "{line}");
}

#[test]
fn fix328_the_faces_the_weld_drops_are_said() {
    let d = tmp("weld");
    // the second face has two corners on one position
    std::fs::write(d.join("in.obj"), format!("{}v 0 0 0\nf 9 1 2\n", cubes(1))).unwrap();
    let (rc, _, err) = run(&d, &["decimate", "in.obj", "-o", "out.obj", "--target-faces", "12"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("note: 'in.obj': the weld dropped 1 degenerate face(s) of 13"), "{err}");
}

#[test]
fn fix328_ply_colours_and_normals_are_named_as_dropped() {
    let d = tmp("ply");
    let head = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
    std::fs::write(d.join("in.ply"), format!("{head}0 0 0 0 0 1 255 0 0\n1 0 0 0 0 1 255 0 0\n0 1 0 0 0 1 255 0 0\n3 0 1 2\n")).unwrap();
    let (rc, _, err) = run(&d, &["decimate", "in.ply", "-o", "out.obj", "--target-faces", "1"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("dropped from the input: normals, vertex colours"), "{err}");
}

/// Twenty separate unit squares (2 triangles each): a decimation to 20 faces deletes whole parts.
fn squares() -> String {
    let mut s = String::new();
    for c in 0..20 {
        let x = 3 * c;
        writeln!(s, "v {x} 0 0\nv {} 0 0\nv {} 1 0\nv {x} 1 0", x + 1, x + 1).unwrap();
        let a = 4 * c + 1;
        writeln!(s, "f {a} {} {}\nf {a} {} {}", a + 1, a + 2, a + 2, a + 3).unwrap();
    }
    s
}

#[test]
fn fix328_run_names_the_parts_a_decimate_step_deletes() {
    let d = tmp("run_dec");
    std::fs::write(d.join("in.obj"), squares()).unwrap();
    std::fs::write(
        d.join("r.json"),
        r#"{"recipe":1,"id":"d","steps":[{"do":"run","id":"q","module":"decimate.qem","params":{"target_faces":20}}]}"#,
    )
    .unwrap();
    let (_, _, err) = run(&d, &["run", "r.json", "in.obj", "-o", "plain", "--save", "m.obj", "--allow-over-budget"], &[]);
    assert!(err.contains("note: decimate.qem (step q): ") && err.contains(" of 20 input part(s) disappeared"), "{err}");
    let (_, out, err) = run(&d, &["run", "r.json", "in.obj", "-o", "attrs", "--attributes", "--save", "m.obj", "--allow-over-budget"], &[]);
    assert!(err.contains("note: decimate.qem (step q): ") && err.contains(" of 20 input part(s) disappeared"), "{err}");
    assert!(out.contains("input part(s) disappeared"), "{out}");
}

#[test]
fn fix328_decimate_work_names_the_confetti_it_drops() {
    let d = tmp("work");
    // a cube and a lone triangle (at most 4 faces: confetti)
    std::fs::write(d.join("in.obj"), format!("{}v 9 0 0\nv 10 0 0\nv 9 1 0\nf 9 10 11\n", cubes(1))).unwrap();
    let (_, _, err) = run(&d, &["decimate", "in.obj", "-o", "out.obj", "--target-faces", "12", "--work", "{}", "--allow-over-budget"], &[]);
    assert!(err.contains("note: decimate: --work dropped 1 face(s) of small components"), "{err}");
}

/// A textured cube: `map` is the one texture statement of its material.
fn textured(d: &Path, map: &str) {
    let mut s = String::from("mtllib m.mtl\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl a\n");
    for l in cubes(1).lines() {
        if let Some(f) = l.strip_prefix("f ") {
            let c: Vec<&str> = f.split(' ').collect();
            writeln!(s, "f {}/1 {}/2 {}/3", c[0], c[1], c[2]).unwrap();
        } else {
            writeln!(s, "{l}").unwrap();
        }
    }
    std::fs::write(d.join("in.obj"), s).unwrap();
    std::fs::write(d.join("m.mtl"), format!("newmtl a\nKd 1 1 1\n{map} t.png\n")).unwrap();
    std::fs::write(d.join("t.png"), b"\x89PNG\r\n\x1a\n").unwrap();
}

#[test]
fn fix328_a_uv_step_that_replaces_a_sampled_set_0_says_so() {
    let d = tmp("uvstep");
    textured(&d, "map_Kd");
    std::fs::write(d.join("r.json"), r#"{"recipe":1,"id":"u","steps":[{"do":"run","id":"u","module":"uv.unwrap"}]}"#).unwrap();
    let (rc, _, err) = run(&d, &["run", "r.json", "in.obj", "-o", "o", "--attributes", "--save", "m.obj"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("note: uv.unwrap (step u): UV set 0 replaced"), "{err}");
}

/// The two counts of "a material samples set 0" agree with what the .glb writer emits: a bump map is not emitted.
#[test]
fn fix328_a_bump_only_obj_does_not_hold_set_0() {
    let d = tmp("bump");
    textured(&d, "map_Bump");
    let (rc, out, err) = run(&d, &["uv", "in.obj", "-o", "o.glb"], &[]);
    assert_eq!(rc, 0, "{err}");
    let j: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(j["set"], 0, "{out}");
    assert!(!err.contains("because materials use it") && !err.contains("still sample"), "{err}");
}

#[test]
fn fix328_set_0_on_a_two_set_file_is_not_told_to_overwrite_set_1() {
    let d = tmp("two");
    textured(&d, "map_Kd");
    let (rc, _, err) = run(&d, &["uv", "in.obj", "-o", "two.glb"], &[]);
    assert_eq!(rc, 0, "{err}");
    let (rc, _, err) = run(&d, &["uv", "two.glb", "-o", "o.glb", "--set", "0"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("omit --set to keep set 0 (the new UVs then go to a free set), or re-bake"), "{err}");
    assert!(!err.contains("--set 1"), "{err}");
}

#[test]
fn fix328_the_rebake_command_repeats_the_unwrap_flags() {
    let d = tmp("flags");
    textured(&d, "map_Kd");
    let (rc, _, err) = run(&d, &["uv", "in.obj", "-o", "o.glb", "--margin-px", "8", "--max-charts", "3", "--developable"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("-o relaid.glb --set 0 --margin-px 8 --max-charts 3 --developable && fymesher bake"), "{err}");
    assert!(err.contains("--cage 1.7e-4"), "{err}");
}


/// A GLB with two UV sets, one camera and a second node.
fn scene_glb(d: &Path) {
    textured(d, "map_Kd");
    let (rc, _, err) = run(d, &["uv", "in.obj", "-o", "two.glb"], &[]);
    assert_eq!(rc, 0, "{err}");
    let b = std::fs::read(d.join("two.glb")).unwrap();
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let mut j: serde_json::Value = serde_json::from_slice(&b[20..20 + n]).unwrap();
    j["cameras"] = serde_json::json!([{"type": "perspective", "perspective": {"yfov": 1.0, "znear": 0.1}}]);
    j["nodes"].as_array_mut().unwrap().push(serde_json::json!({"camera": 0}));
    let mut json = serde_json::to_vec(&j).unwrap();
    json.resize(json.len().div_ceil(4) * 4, b' ');
    let rest = &b[20 + n..];
    let mut out = b"glTF".to_vec();
    for x in [2u32, (20 + json.len() + rest.len()) as u32, json.len() as u32] {
        out.extend(x.to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(json);
    out.extend(rest);
    std::fs::write(d.join("scene.glb"), out).unwrap();
}

#[test]
fn fix328_cameras_nodes_and_extra_uv_sets_are_named_as_dropped() {
    let d = tmp("scene");
    scene_glb(&d);
    let (_, _, err) = run(&d, &["decimate", "scene.glb", "-o", "x.obj", "--target-faces", "12"], &[]);
    let line = err.lines().find(|l| l.contains("dropped from the input:")).unwrap_or_else(|| panic!("{err}"));
    assert!(line.ends_with("cameras, scene nodes"), "{line}");
    std::fs::write(
        d.join("r.json"),
        r#"{"recipe":1,"id":"d","steps":[{"do":"run","id":"q","module":"decimate.qem","params":{"target_faces":12}}]}"#,
    )
    .unwrap();
    let (rc, out, err) = run(&d, &["run", "r.json", "scene.glb", "-o", "o", "--attributes", "--save", "m.obj"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("note: run: dropped from the input (the output holds one flattened mesh): 1 camera, 1 other node"), "{err}");
    assert!(err.contains("note: obj: UV sets above 0 dropped on OBJ write"), "{err}");
    let j: serde_json::Value = serde_json::from_str(&out).unwrap();
    let notes = j["notes"].to_string();
    assert!(notes.contains("1 camera, 1 other node") && notes.contains("obj: UV sets above 0 dropped"), "{notes}");
}

/// Both run paths say that the retry snapshot could not be written (and keep it in the report).
#[test]
fn fix328b_both_run_paths_say_that_the_snapshot_cannot_be_written() {
    let d = tmp("run_snap");
    std::fs::write(d.join("in.obj"), cubes(1)).unwrap();
    std::fs::write(d.join("r.json"), r#"{"recipe":1,"id":"c","steps":[{"do":"run","id":"cl","module":"clean.t210"}]}"#).unwrap();
    std::fs::write(d.join("not_a_dir"), b"x").unwrap();
    let bad = d.join("not_a_dir").join("sub");
    let env = [("FYMESHER_SCRATCH_DIR", bad.to_str().unwrap())];
    let said = |text: &str| text.contains("warning: the retry snapshot could not be written to") && text.contains("it is held in memory");
    let (rc, _, err) = run(&d, &["run", "r.json", "in.obj", "-o", "plain", "--save", "m.obj"], &env);
    assert_eq!(rc, 0, "{err}");
    assert!(said(&err), "plain: {err}");
    let j = std::fs::read_to_string(d.join("plain/run.json")).unwrap();
    assert!(said(&j), "plain run.json: {j}");
    let (rc, out, err) = run(&d, &["run", "r.json", "in.obj", "-o", "attrs", "--attributes", "--save", "m.obj"], &env);
    assert_eq!(rc, 0, "{err}");
    assert!(said(&err), "attributes: {err}");
    let j: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(said(&j["notes"].to_string()), "{out}");
    // the standalone command keeps it in its summary too
    let (rc, out, err) = run(&d, &["clean", "in.obj", "-o", "out.obj"], &env);
    assert_eq!(rc, 0, "{err}");
    let j: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(said(&err) && said(&j["notes"].to_string()), "{err}\n{out}");
}

/// Every colour / UV name the PLY loader reads is named; a property of another element is not.
#[test]
fn fix328b_ply_detection_follows_the_loader() {
    let d = tmp("ply_names");
    let ply = |vertex: &str, extra: &str, row: &str, tail: &str| {
        let head = format!("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n{vertex}element face 1\nproperty list uchar int vertex_indices\n{extra}end_header\n");
        format!("{head}0 0 0{row}\n1 0 0{row}\n0 1 0{row}\n3 0 1 2\n{tail}")
    };
    let line = |name: &str, text: String| {
        std::fs::write(d.join(name), text).unwrap();
        let (rc, _, err) = run(&d, &["decimate", name, "-o", "out.obj", "--target-faces", "1"], &[]);
        assert_eq!(rc, 0, "{err}");
        err.lines().find(|l| l.contains("dropped from the input:")).map(str::to_string)
    };
    let l = line("r.ply", ply("property uchar r\nproperty uchar g\nproperty uchar b\n", "", " 255 0 0", "")).expect("r g b");
    assert!(l.ends_with("vertex colours"), "{l}");
    let l = line("st.ply", ply("property float texture_s\nproperty float texture_t\n", "", " 0 0", "")).expect("texture_s / texture_t");
    assert!(l.ends_with("UVs"), "{l}");
    let other = "element material 1\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float nx\nproperty float s\n";
    assert_eq!(line("m.ply", ply("", other, "", "255 0 0 0 0\n")), None);
}

/// The `--attributes` uv step asks about the format the recipe writes: a bump map is emitted into .obj.
#[test]
fn fix328b_a_uv_step_writing_obj_counts_a_bump_map() {
    let d = tmp("uvbump");
    textured(&d, "map_Bump");
    std::fs::write(d.join("r.json"), r#"{"recipe":1,"id":"u","steps":[{"do":"run","id":"u","module":"uv.unwrap"}]}"#).unwrap();
    let (rc, _, err) = run(&d, &["run", "r.json", "in.obj", "-o", "o", "--attributes", "--save", "m.obj"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("UV set 0 replaced"), "{err}");
    let (rc, _, err) = run(&d, &["run", "r.json", "in.obj", "-o", "g", "--attributes", "--save", "m.glb"], &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(!err.contains("UV set 0 replaced"), "{err}");
}
