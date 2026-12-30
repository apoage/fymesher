//! FYM-T5: IO round-trips (obj / glb / gltf) and malformed inputs (must return Err, never panic).
use fymesher_core::io::{load, load_gltf, load_obj, save, save_glb, save_obj};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::TriMesh;
use std::path::PathBuf;

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_io_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

/// Cube with each face given its own 4 corners: 24 vertices, 12 triangles, positions duplicated along creases.
fn cube_dup() -> TriMesh {
    let c = cube();
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for t in &c.triangles {
        let b = pos.len() as u32;
        for &v in t {
            pos.push(c.positions[v as usize]);
        }
        tri.push([b, b + 1, b + 2]);
    }
    TriMesh::new(pos, tri)
}

fn assert_same(a: &TriMesh, b: &TriMesh, tol: f64, what: &str) {
    assert_eq!(a.n_verts(), b.n_verts(), "{what}: vertex count");
    assert_eq!(a.n_faces(), b.n_faces(), "{what}: face count");
    assert_eq!(a.triangles, b.triangles, "{what}: connectivity");
    for (i, (p, q)) in a.positions.iter().zip(&b.positions).enumerate() {
        for k in 0..3 {
            assert!((p[k] - q[k]).abs() <= tol, "{what}: vertex {i} axis {k}: {} vs {}", p[k], q[k]);
        }
    }
}

fn inputs() -> Vec<(&'static str, TriMesh)> {
    vec![
        ("cube", cube()),
        ("icosphere", icosphere(1.7, 2)),
        ("cube_dup", cube_dup()),
        // non-trivial coordinates (negative, fractional, large offset)
        ("offset", TriMesh::new(vec![[-12.345678901, 0.1, 1e3], [3.25, -7.5, 0.0], [0.0, 2.0, -0.125]], vec![[0, 1, 2]])),
    ]
}

#[test]
fn obj_roundtrip_is_exact() {
    let d = tmpdir("obj");
    for (n, m) in inputs() {
        let p = d.join(format!("{n}.obj"));
        save_obj(&p, &m).unwrap();
        let r = load_obj(&p).unwrap();
        // tobj renumbers vertices by first use, so compare per-face corner positions (f64 Display is exact)
        assert_eq!((m.n_verts(), m.n_faces()), (r.n_verts(), r.n_faces()), "obj {n}: counts");
        for f in 0..m.n_faces() {
            assert_eq!(m.tri(f), r.tri(f), "obj {n}: face {f}");
        }
        let r2 = load(&p).unwrap();
        assert_eq!(r, r2);
    }
}

#[test]
fn glb_roundtrip_within_f32() {
    let d = tmpdir("glb");
    for (n, m) in inputs() {
        let p = d.join(format!("{n}.glb"));
        save(&p, &m).unwrap();
        let r = load(&p).unwrap();
        // positions are stored as f32: the round trip is exactly `(x as f32) as f64`
        let expect = TriMesh::new(m.positions.iter().map(|p| p.map(|x| (x as f32) as f64)).collect(), m.triangles.clone());
        assert_same(&expect, &r, 0.0, &format!("glb {n}"));
    }
}

#[test]
fn gltf_json_with_embedded_buffer_roundtrip() {
    // Re-wrap our GLB as a .gltf with a data: URI buffer and read it via the .gltf path.
    let d = tmpdir("gltf");
    let m = icosphere(1.0, 1);
    let glb = d.join("s.glb");
    save_glb(&glb, &m).unwrap();
    let bytes = std::fs::read(&glb).unwrap();
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    let boff = 20 + jlen + 8;
    let bin = &bytes[boff..];
    // minimal base64 encoder (no extra dev-dependency)
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for ch in bin.chunks(3) {
        let n = (ch[0] as u32) << 16 | (*ch.get(1).unwrap_or(&0) as u32) << 8 | *ch.get(2).unwrap_or(&0) as u32;
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if ch.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if ch.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    json["buffers"][0]["uri"] = serde_json::Value::String(format!("data:application/octet-stream;base64,{s}"));
    let gp = d.join("s.gltf");
    std::fs::write(&gp, serde_json::to_vec(&json).unwrap()).unwrap();
    let r = load_gltf(&gp).unwrap();
    assert_same(&m, &r, 1e-6, "gltf");
    assert_eq!(load(&gp).unwrap(), r);
}

#[test]
fn gltf_node_transform_is_applied() {
    let d = tmpdir("xform");
    let m = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let glb = d.join("t.glb");
    save_glb(&glb, &m).unwrap();
    let bytes = std::fs::read(&glb).unwrap();
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let mut json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
    json["nodes"][0]["translation"] = serde_json::json!([10.0, 20.0, 30.0]);
    json["nodes"][0]["scale"] = serde_json::json!([2.0, 2.0, 2.0]);
    let mut js = serde_json::to_vec(&json).unwrap();
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let bin = &bytes[20 + jlen + 8..];
    let mut out = Vec::new();
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + 8 + js.len() + 8 + bin.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    let p = d.join("t2.glb");
    std::fs::write(&p, out).unwrap();
    let r = load(&p).unwrap();
    assert_eq!(r.positions, vec![[10.0, 20.0, 30.0], [12.0, 20.0, 30.0], [10.0, 22.0, 30.0]]);
}

#[test]
fn empty_mesh_glb_roundtrip_does_not_panic() {
    let d = tmpdir("emptyglb");
    let p = d.join("e.glb");
    save_glb(&p, &TriMesh::default()).unwrap();
    let r = load(&p).expect("empty glb must load as an empty mesh");
    assert_eq!((r.n_verts(), r.n_faces()), (0, 0));
}

// ---------------------------------------------------------------------------------------- malformed inputs
#[test]
fn missing_file_is_err() {
    let d = tmpdir("missing");
    for ext in ["obj", "glb", "gltf"] {
        assert!(load(&d.join(format!("nope.{ext}"))).is_err(), "{ext}");
    }
}

#[test]
fn unknown_extension_is_format_err() {
    let d = tmpdir("ext");
    let p = d.join("a.stl");
    std::fs::write(&p, b"solid x\nendsolid x\n").unwrap();
    assert!(matches!(load(&p), Err(fymesher_core::Error::Format(_))));
    assert!(matches!(save(&d.join("o.ply"), &cube()), Err(fymesher_core::Error::Format(_))));
    assert!(matches!(load(&d.join("noext")), Err(fymesher_core::Error::Format(_))));
}

#[test]
fn empty_files_are_err_or_empty_never_panic() {
    let d = tmpdir("empty");
    let g = d.join("e.glb");
    std::fs::write(&g, b"").unwrap();
    assert!(load(&g).is_err(), "zero-byte glb must be an error");
    let gl = d.join("e.gltf");
    std::fs::write(&gl, b"").unwrap();
    assert!(load(&gl).is_err(), "zero-byte gltf must be an error");
    let o = d.join("e.obj");
    std::fs::write(&o, b"").unwrap();
    // an empty OBJ is a valid OBJ with no geometry
    let m = load(&o).expect("zero-byte obj is a valid empty mesh");
    assert_eq!((m.n_verts(), m.n_faces()), (0, 0));
}

#[test]
fn truncated_glb_is_err() {
    let d = tmpdir("trunc");
    let p = d.join("m.glb");
    save_glb(&p, &icosphere(1.0, 2)).unwrap();
    let full = std::fs::read(&p).unwrap();
    for cut in [4, 11, 12, 19, 30, full.len() / 2, full.len() - 1] {
        let q = d.join(format!("cut{cut}.glb"));
        std::fs::write(&q, &full[..cut]).unwrap();
        assert!(load(&q).is_err(), "glb truncated to {cut} of {} bytes must be Err", full.len());
    }
}

#[test]
fn garbage_glb_is_err() {
    let d = tmpdir("garbage");
    let p = d.join("g.glb");
    std::fs::write(&p, b"this is not a glb file at all, just text").unwrap();
    assert!(load(&p).is_err());
    let mut bad = b"glTF".to_vec();
    bad.extend_from_slice(&2u32.to_le_bytes());
    bad.extend_from_slice(&u32::MAX.to_le_bytes()); // absurd length
    bad.extend_from_slice(&[0xff; 32]);
    std::fs::write(&p, bad).unwrap();
    assert!(load(&p).is_err());
}

#[test]
fn glb_with_out_of_range_index_is_err() {
    // FYM-T18: load() rejects an index >= vertex count (was a KNOWN GAP: Ok with [0,1,99] on 3 vertices).
    let d = tmpdir("oor");
    // The writer refuses bad indices, so build a VALID glb and patch its index payload on disk.
    let m = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let p = d.join("oor.glb");
    save_glb(&p, &m).unwrap();
    let mut bytes = std::fs::read(&p).unwrap();
    let js_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let bin_start = 12 + 8 + js_len + 8;
    let third_idx = bin_start + 3 * 12 + 8; // 3 vertices * 12 bytes, then indices 0,1,2 (u32 each)
    assert_eq!(u32::from_le_bytes(bytes[third_idx..third_idx + 4].try_into().unwrap()), 2);
    bytes[third_idx..third_idx + 4].copy_from_slice(&99u32.to_le_bytes());
    std::fs::write(&p, &bytes).unwrap();
    let r = std::panic::catch_unwind(|| load(&p));
    assert!(r.expect("loader panicked on out-of-range index").is_err());
}

#[test]
fn bad_obj_index_is_err() {
    let d = tmpdir("badobj");
    let p = d.join("bad.obj");
    std::fs::write(&p, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n").unwrap();
    assert!(load(&p).is_err(), "face index 9 with 3 vertices");
    std::fs::write(&p, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n").unwrap();
    assert!(load(&p).is_err(), "face index 0 (OBJ is 1-based)");
}

#[test]
fn malformed_obj_tokens_are_err() {
    let d = tmpdir("badobj2");
    let p = d.join("bad.obj");
    std::fs::write(&p, "v 0 zero 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    assert!(load(&p).is_err(), "non-numeric coordinate");
    std::fs::write(&p, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n").unwrap();
    assert!(load(&p).is_err(), "non-numeric face index");
}

#[test]
fn obj_negative_indices_and_quads_triangulate() {
    let d = tmpdir("quad");
    let p = d.join("q.obj");
    std::fs::write(&p, "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n").unwrap();
    let m = load(&p).unwrap();
    assert_eq!((m.n_verts(), m.n_faces()), (4, 2));
    assert!((m.area() - 1.0).abs() < 1e-12);
}

#[cfg(unix)]
#[test]
fn t32_r4_core_loaders_reject_fifo_without_blocking() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    // Child-process mode: executes a single loader call on a FIFO path so the parent can SIGKILL if unfixed code blocks.
    if let Ok(kind) = std::env::var("FYM_T32_FIFO_CHILD") {
        let p = std::path::PathBuf::from(std::env::var("FYM_T32_FIFO_PATH").unwrap());
        let reg = fymesher_core::Registry::builtin();
        let msg = match kind.as_str() {
            "load_checked" => fymesher_core::io::load_checked(&p, &reg).err().map(|e| e.to_string()).unwrap_or_default(),
            "load_poly" => fymesher_core::drivers::load::load_poly(&p, &reg).err().map(|e| e.to_string()).unwrap_or_default(),
            "guides_load" => fymesher_core::Guides::load(&p).err().map(|e| e.to_string()).unwrap_or_default(),
            other => panic!("unknown FYM_T32_FIFO_CHILD={other}"),
        };
        assert!(msg.contains("is not a regular file"), "{kind}: expected 'is not a regular file', got: {msg}");
        return;
    }

    let d = tmpdir("t32_r4_fifo");
    let reg = fymesher_core::Registry::builtin();
    let exe = std::env::current_exe().unwrap();

    for (kind, fifo_name) in [
        ("load_checked", "mesh_in.obj"),
        ("load_poly", "poly_in.obj"),
        ("guides_load", "guides_in.json"),
    ] {
        let fifo = d.join(fifo_name);
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let mut child = Command::new(&exe)
            .args(["--exact", "t32_r4_core_loaders_reject_fifo_without_blocking", "--nocapture"])
            .env("FYM_T32_FIFO_CHILD", kind)
            .env("FYM_T32_FIFO_PATH", &fifo)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60); // hang guard only: a loader blocked on the FIFO never exits; the child normally ends in milliseconds
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break Some(st);
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(25));
        };
        let _ = std::fs::remove_file(&fifo);
        let Some(st) = status else {
            let _ = std::fs::remove_dir_all(&d);
            panic!("{kind} ({fifo_name}): loader blocked on FIFO for >60s instead of checking regular-file metadata first");
        };
        if !st.success() {
            let out = child.wait_with_output().unwrap();
            let _ = std::fs::remove_dir_all(&d);
            panic!(
                "{kind} ({fifo_name}): child failed ({st:?}): {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    // Directory and missing-file messages must remain byte-identical to existing wording.
    let sub = d.join("sub.obj");
    std::fs::create_dir_all(&sub).unwrap();
    let missing = d.join("nope.obj");
    assert_eq!(
        fymesher_core::io::load_checked(&sub, &reg).err().unwrap().to_string(),
        format!("invalid input: input file '{}' is a directory, expected a file", sub.display())
    );
    assert_eq!(
        fymesher_core::io::load_checked(&missing, &reg).err().unwrap().to_string(),
        format!("invalid input: input file '{}' not found", missing.display())
    );
    assert_eq!(
        fymesher_core::drivers::load::load_poly(&sub, &reg).err().unwrap().to_string(),
        format!("invalid input: mesh '{}' is a directory, expected a file", sub.display())
    );
    assert_eq!(
        fymesher_core::drivers::load::load_poly(&missing, &reg).err().unwrap().to_string(),
        format!("invalid input: mesh '{}' not found", missing.display())
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn t34v_check_output_file_allows_dev_null_regular_and_symlinks_refuses_fifo() {
    use std::path::Path;
    use std::process::Command;

    let d = tmpdir("t34v_out_file");
    let m = fymesher_core::primitives::icosphere(1.0, 1);

    // Existing regular file overwrite
    let reg_obj = d.join("reg.obj");
    std::fs::write(&reg_obj, b"old").unwrap();
    fymesher_core::io::save_obj(&reg_obj, &m).unwrap();
    assert!(std::fs::read(&reg_obj).unwrap().len() > 10);

    // Symlink to existing regular file
    let sym_target = d.join("sym_target.glb");
    std::fs::write(&sym_target, b"old").unwrap();
    let sym_glb = d.join("sym_reg.glb");
    std::os::unix::fs::symlink(&sym_target, &sym_glb).unwrap();
    fymesher_core::io::save_glb(&sym_glb, &m).unwrap();
    assert!(std::fs::read(&sym_target).unwrap().starts_with(b"glTF"));

    // Dangling symlink to a non-existent regular path
    let dang_target = d.join("dang_target.obj");
    let dang_obj = d.join("dang.obj");
    std::os::unix::fs::symlink(&dang_target, &dang_obj).unwrap();
    fymesher_core::io::save_obj(&dang_obj, &m).unwrap();
    assert!(dang_target.exists());

    // /dev/null discard sink (worked on main, never blocks)
    let dev_null = Path::new("/dev/null");
    fymesher_core::io::check_output_file("output file", dev_null).unwrap();
    fymesher_core::io::save_obj(dev_null, &m).unwrap();
    fymesher_core::io::save_glb(dev_null, &m).unwrap();

    // Directory and FIFO must still be refused
    let err_dir = fymesher_core::io::check_output_file("output file", &d).unwrap_err().to_string();
    assert!(err_dir.contains("is a directory"), "{err_dir}");
    let fifo = d.join("out.obj");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let err_fifo = fymesher_core::io::save_obj(&fifo, &m).unwrap_err().to_string();
    assert!(err_fifo.contains("is not a regular file"), "{err_fifo}");

    let _ = std::fs::remove_dir_all(&d);
}
