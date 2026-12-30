//! FYM-T37 (review R5 a-1): one vertex-numbering rule for OBJ and GLB: an unreferenced file vertex is refused by
//! `decimate --controls` in both formats, also when it duplicates a referenced vertex's position. Under `timeout`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn sub(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t37c_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_in(cwd: &Path, args: &[&str]) -> Output {
    Command::new("timeout").args(["60", env!("CARGO_BIN_EXE_fymesher")]).args(args).current_dir(cwd).output().expect("timeout must be installed")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// A GLB of a tetrahedron plus one extra POSITION entry (index 4) that no triangle uses; `dup` = it repeats vertex 0.
fn tetra_glb(path: &Path, dup: bool) {
    let mut pos: Vec<f32> = vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.];
    pos.extend(if dup { [0., 0., 0.] } else { [5., 5., 5.] });
    let idx: [u16; 12] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let mut bin: Vec<u8> = pos.iter().flat_map(|f| f.to_le_bytes()).collect();
    let n_pos = bin.len();
    bin.extend(idx.iter().flat_map(|i| i.to_le_bytes()));
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":24}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":5,"type":"VEC3","min":[0,0,0],"max":[5,5,5]}},{{"bufferView":1,"componentType":5123,"count":12,"type":"SCALAR"}}]}}"#,
        bin.len(),
        n_pos,
        n_pos
    );
    let mut j = json.into_bytes();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + bin.len();
    let mut out = Vec::new();
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((j.len() as u32).to_le_bytes());
    out.extend(0x4E4F534Au32.to_le_bytes());
    out.extend(&j);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(0x004E4942u32.to_le_bytes());
    out.extend(&bin);
    std::fs::write(path, out).unwrap();
}

/// a-1: an unreferenced file vertex is refused when locked, in OBJ and in GLB, whether it sits on its own position or
/// duplicates a referenced vertex's position.
#[test]
fn t37_a1_unreferenced_duplicate_is_refused_in_obj_and_glb() {
    let d = sub("a1");
    std::fs::write(d.join("c4.json"), r#"{"version":1,"locked_vertices":[4]}"#).unwrap();
    std::fs::write(d.join("c0.json"), r#"{"version":1,"locked_vertices":[0]}"#).unwrap();
    for dup in [false, true] {
        tetra_glb(&d.join("t.glb"), dup);
        let obj = format!(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nv {}\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n",
            if dup { "0 0 0" } else { "5 5 5" }
        );
        std::fs::write(d.join("t.obj"), obj).unwrap();
        for f in ["t.obj", "t.glb"] {
            let o = run_in(&d, &["decimate", f, "-o", "out.obj", "--target-faces", "1", "--controls", "c4.json"]);
            let err = stderr(&o);
            assert_eq!(o.status.code(), Some(2), "{f} dup={dup}: {err}");
            assert!(err.contains("not referenced by any face"), "{f} dup={dup}: {err}");
            // the referenced vertex itself is still lockable
            let o = run_in(&d, &["decimate", f, "-o", "out0.obj", "--target-faces", "1", "--controls", "c0.json"]);
            // accepted (not refused): written; 2 faces for a budget of 1 is a FYM-BH1 miss (exit 4)
            assert_eq!(o.status.code(), Some(4), "{f} dup={dup}: {}", stderr(&o));
        }
    }
}

