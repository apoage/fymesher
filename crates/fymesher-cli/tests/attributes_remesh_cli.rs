//! AGY-FIX289: `fymesher run --attributes` with `remesh.tri` transfers `TEXCOORD_0..1`, normals, and per-face materials
//! via closest-point single-source-face transfer; non-`--attributes` `remesh.tri` stays byte-identical to base `d296bd91`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("attributes_remesh_cli_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["300", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Closed icosphere (320 faces) saved as GLB with 2 UV sets (`TEXCOORD_0`, `TEXCOORD_1`), unit normals, and 2 materials
/// (`north` for z >= 0, `south` for z < 0), creating a seam / material boundary near the equator.
fn write_sphere_2uv_mat_glb(path: &Path) -> usize {
    let m = fymesher_core::primitives::icosphere(1.0, 2);
    let nf = m.n_faces();
    let mut uv0 = Vec::with_capacity(3 * nf);
    let mut uv1 = Vec::with_capacity(3 * nf);
    let mut normal = Vec::with_capacity(3 * nf);
    let mut material = Vec::with_capacity(nf);
    for f in 0..nf {
        let t = m.triangles[f];
        let zc: f64 = t.iter().map(|&v| m.positions[v as usize][2]).sum();
        let south = zc < 0.0;
        material.push(u32::from(south));
        for &v in &t {
            let p = m.positions[v as usize];
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
            normal.push([(p[0] / l) as f32, (p[1] / l) as f32, (p[2] / l) as f32]);
            // Set 0: hemisphere-offset planar projection (seam along equator).
            uv0.push([
                ((p[0] + 1.0) * 0.25 + if south { 0.5 } else { 0.0 }) as f32,
                ((p[1] + 1.0) * 0.5) as f32,
            ]);
            // Set 1: distinct layout (y/z projection).
            uv1.push([((p[1] + 1.0) * 0.5) as f32, ((p[2] + 1.0) * 0.5) as f32]);
        }
    }
    let w = fymesher_core::attrs::WedgeAttrs {
        uv0,
        uv_extra: vec![uv1],
        normal,
        material,
        materials: vec![
            fymesher_core::attrs::MatRef { name: Some("north".into()), base_color: Some([0.2, 0.4, 0.9, 1.0]) },
            fymesher_core::attrs::MatRef { name: Some("south".into()), base_color: Some([0.9, 0.3, 0.2, 1.0]) },
        ],
        ..Default::default()
    };
    fymesher_core::attrs::save_glb_attrs(path, &m, Some(&w)).unwrap();
    nf
}

fn remesh_recipe(target_faces: usize, iterations: usize) -> String {
    format!(
        r#"{{"recipe":1,"id":"remesh_test","load":{{"weld":{{"mode":"raw"}}}},"steps":[{{"do":"run","id":"r","module":"remesh.tri","params":{{"target_faces":{target_faces},"iterations":{iterations}}}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#
    )
}

#[test]
fn remesh_with_attributes_carries_two_uv_sets_normals_and_materials() {
    let d = test_dir("attrs");
    let input = d.join("in.glb");
    let n_in = write_sphere_2uv_mat_glb(&input);
    let rec = d.join("r.json");
    std::fs::write(&rec, remesh_recipe(160, 3)).unwrap();
    let out = d.join("o");
    let r = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        input.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--attributes",
    ]);
    assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["faces_in"], n_in);
    assert_eq!(j["uv0"], true, "{j}");
    assert_eq!(j["normal"], true, "{j}");
    assert_eq!(j["materials"], 2, "{j}");
    assert!(!j["remesh"].as_array().unwrap().is_empty(), "{j}");

    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_ne!(m.n_faces(), n_in, "fixture must actually rebuild geometry");
    assert_eq!(w.uv0.len(), 3 * m.n_faces(), "TEXCOORD_0 count");
    assert_eq!(w.uv_extra.len(), 1, "expected TEXCOORD_1 in uv_extra");
    assert_eq!(w.uv_extra[0].len(), 3 * m.n_faces(), "TEXCOORD_1 count");
    assert_eq!(w.normal.len(), 3 * m.n_faces(), "NORMAL count");
    assert_eq!(w.material.len(), m.n_faces(), "per-face material count");
    assert_eq!(w.materials.len(), 2, "both materials must survive");
    let names: Vec<_> = w.materials.iter().map(|mat| mat.name.as_deref().unwrap_or("")).collect();
    assert!(names.contains(&"north") && names.contains(&"south"), "{names:?}");
    // Verify normals are unit length and materials follow hemispheres away from the equator seam.
    for n in &w.normal {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "non-unit normal {n:?} (len={len})");
    }
    let mut checked = [0usize; 2];
    for f in 0..m.n_faces() {
        let zc: f64 = m.triangles[f].iter().map(|&v| m.positions[v as usize][2]).sum::<f64>() / 3.0;
        let mat_name = w.materials[w.material[f] as usize].name.as_deref().unwrap_or("");
        if zc > 0.3 {
            assert_eq!(mat_name, "north", "face {f} at z={zc}");
            checked[0] += 1;
        } else if zc < -0.3 {
            assert_eq!(mat_name, "south", "face {f} at z={zc}");
            checked[1] += 1;
        }
    }
    assert!(checked[0] > 0 && checked[1] > 0, "expected faces checked in both hemispheres: {checked:?}");
}

#[test]
fn remesh_with_attributes_rejects_features_slot() {
    let d = test_dir("slot");
    let input = d.join("in.glb");
    write_sphere_2uv_mat_glb(&input);
    let rec = d.join("slot.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"slot","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"r","module":"remesh.tri","inputs":{"features":"f"},"params":{}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let r = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        input.to_str().unwrap(),
        "-o",
        d.join("o").to_str().unwrap(),
        "--attributes",
    ]);
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("not yet supported: step 3"));
}

#[test]
fn remesh_with_attributes_accepts_load_weld_exact() {
    let d = test_dir("exact");
    let input = d.join("in.glb");
    write_sphere_2uv_mat_glb(&input);
    let rec = d.join("exact.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"exact","load":{"weld":{"mode":"exact"}},"steps":[{"do":"run","id":"r","module":"remesh.tri","params":{"target_faces":160,"iterations":3}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out = d.join("o");
    let r = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        input.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--attributes",
    ]);
    assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(w.uv0.len(), 3 * m.n_faces());
    assert_eq!(w.uv_extra.len(), 1);
    assert_eq!(w.normal.len(), 3 * m.n_faces());
    assert_eq!(w.materials.len(), 2);
}

#[test]
fn remesh_without_attributes_stays_byte_identical_to_base() {
    let d = test_dir("noattrs");
    let input = d.join("in.glb");
    write_sphere_2uv_mat_glb(&input);
    let rec = d.join("r.json");
    // Exact weld in non-attributes mode matches the closed manifold sphere input.
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"remesh_base","load":{"weld":{"mode":"exact"}},"steps":[{"do":"run","id":"r","module":"remesh.tri","params":{"target_faces":160,"iterations":3}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out = d.join("o");
    let r = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        input.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    let got = format!("{:016x}", fnv1a_64(&std::fs::read(out.join("out.glb")).unwrap()));
    const BASE_FNV1A64: &str = "8954a55763c47bc5";
    assert_eq!(got, BASE_FNV1A64, "non-attributes remesh.tri out.glb changed");
}

/// Run `remesh.tri` under `--attributes` on a GLB of (`m`, `uv0` = `uv(p)` per corner) and load the result.
fn remesh_uv(
    tag: &str,
    m: &fymesher_core::TriMesh,
    uv0: Vec<[f32; 2]>,
    target: usize,
) -> (fymesher_core::TriMesh, fymesher_core::attrs::WedgeAttrs) {
    let d = test_dir(tag);
    let input = d.join("in.glb");
    let w = fymesher_core::attrs::WedgeAttrs { uv0, ..Default::default() };
    fymesher_core::attrs::save_glb_attrs(&input, m, Some(&w)).unwrap();
    let rec = d.join("r.json");
    std::fs::write(&rec, remesh_recipe(target, 5)).unwrap();
    let out = d.join("o");
    let r = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        input.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--attributes",
        "--allow-over-budget",
    ]);
    assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap()
}

fn uv_area(uv: &[[f32; 2]]) -> f64 {
    uv.as_chunks::<3>().0.iter()
        .map(|c| {
            let (a, b) = ([c[1][0] - c[0][0], c[1][1] - c[0][1]], [c[2][0] - c[0][0], c[2][1] - c[0][1]]);
            0.5 * f64::from(a[0] * b[1] - a[1] * b[0]).abs()
        })
        .sum()
}

/// FIX291: one seamless chart, output 8x coarser than the input: every corner keeps the UV of its own position.
#[test]
fn remesh_with_attributes_coarser_output_keeps_uv_per_corner() {
    let s = fymesher_core::primitives::icosphere(1.0, 5);
    let tris: Vec<[u32; 3]> = s
        .triangles
        .iter()
        .copied()
        .filter(|t| t.iter().map(|&v| s.positions[v as usize][2]).sum::<f64>() / 3.0 > 0.3)
        .collect();
    let mut m = fymesher_core::TriMesh::new(s.positions.clone(), tris);
    m.remove_unreferenced();
    let planar = |p: [f64; 3]| [((p[0] + 1.0) / 2.0) as f32, ((p[1] + 1.0) / 2.0) as f32];
    let uv0: Vec<[f32; 2]> = m.triangles.iter().flatten().map(|&v| planar(m.positions[v as usize])).collect();
    let area_in = uv_area(&uv0);
    let (o, w) = remesh_uv("cap", &m, uv0, m.n_faces() / 8);
    let mut max_err = 0.0f32;
    for (c, &v) in o.triangles.iter().flatten().enumerate() {
        let e = planar(o.positions[v as usize]);
        max_err = max_err.max((w.uv0[c][0] - e[0]).hypot(w.uv0[c][1] - e[1]));
    }
    let ratio = uv_area(&w.uv0) / area_in;
    assert!(max_err < 0.02, "max corner uv error {max_err}, area ratio {ratio}");
    assert!(ratio > 0.9, "uv area out/in {ratio}");
}

/// FIX291: a chart that wraps around onto its own seam (longitude cut on a cylinder) is one connected chart; a corner
/// of an output face that straddles the cut must not take the far side's UV (that would stretch across the texture).
#[test]
fn remesh_with_attributes_self_seam_chart_does_not_smear() {
    let (nu, nv) = (96usize, 48usize);
    let mut pos = Vec::new();
    for j in 0..=nv {
        for i in 0..nu {
            let a = std::f64::consts::TAU * i as f64 / nu as f64;
            pos.push([a.cos(), a.sin(), 3.0 * j as f64 / nv as f64]);
        }
    }
    let (mut tris, mut uv0) = (Vec::new(), Vec::new());
    for j in 0..nv {
        for i in 0..nu {
            let v = |i: usize, j: usize| (j * nu + i % nu) as u32;
            let t = |i: usize, j: usize| [i as f32 / nu as f32, j as f32 / nv as f32];
            tris.push([v(i, j), v(i + 1, j), v(i + 1, j + 1)]);
            uv0.extend([t(i, j), t(i + 1, j), t(i + 1, j + 1)]);
            tris.push([v(i, j), v(i + 1, j + 1), v(i, j + 1)]);
            uv0.extend([t(i, j), t(i + 1, j + 1), t(i, j + 1)]);
        }
    }
    let m = fymesher_core::TriMesh::new(pos, tris);
    let (_, w) = remesh_uv("cyl", &m, uv0, m.n_faces() / 16);
    let widest = w
        .uv0
        .as_chunks::<3>().0.iter()
        .map(|c| c.iter().map(|u| u[0]).fold(0.0f32, f32::max) - c.iter().map(|u| u[0]).fold(1.0f32, f32::min))
        .fold(0.0f32, f32::max);
    assert!(widest < 0.5, "an output face spans {widest} of the texture in u");
    let ratio = uv_area(&w.uv0);
    assert!(ratio > 0.9, "uv area out/in {ratio}");
}

/// FIX291 F4: a `run` recipe's `remesh.tri` budget miss names the param that gets it into budget, and that param works.
#[test]
fn remesh_with_attributes_budget_miss_names_guarded() {
    let d = test_dir("miss");
    let input = d.join("in.glb");
    let m = fymesher_core::primitives::cube();
    let w = fymesher_core::attrs::WedgeAttrs { uv0: vec![[0.5, 0.5]; 3 * m.n_faces()], ..Default::default() };
    fymesher_core::attrs::save_glb_attrs(&input, &m, Some(&w)).unwrap();
    let go = |name: &str, extra: &str| {
        let rec = d.join(format!("{name}.json"));
        std::fs::write(
            &rec,
            format!(
                r#"{{"recipe":1,"id":"miss","load":{{"weld":{{"mode":"exact"}}}},"steps":[{{"do":"run","id":"r","module":"remesh.tri","params":{{"target_faces":4{extra}}}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#
            ),
        )
        .unwrap();
        let out = d.join(name);
        run_cli(&["run", rec.to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"])
    };
    let r = go("plain", "");
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(4), "{err}");
    assert!(err.contains(r#""guarded": true"#), "miss names no fix: {err}");
    let r = go("guarded", r#","guarded":true"#);
    assert!(r.status.success(), "following the advice failed: {}", String::from_utf8_lossy(&r.stderr));
}

/// FYM-FIX312: a one-chart-per-face atlas collapses through remesh.tri (by design); the run says so.
#[test]
fn remesh_with_attributes_notes_a_collapsed_atlas() {
    let m = fymesher_core::primitives::icosphere(1.0, 4);
    let n = (m.n_faces() as f64).sqrt().ceil() as usize;
    let uv0: Vec<[f32; 2]> = (0..m.n_faces())
        .flat_map(|f| {
            let (x, y) = ((f % n) as f32 / n as f32, (f / n) as f32 / n as f32);
            let d = 0.9 / n as f32;
            [[x, y], [x + d, y], [x, y + d]]
        })
        .collect();
    let d = test_dir("atlas");
    let input = d.join("in.glb");
    let w = fymesher_core::attrs::WedgeAttrs { uv0, ..Default::default() };
    fymesher_core::attrs::save_glb_attrs(&input, &m, Some(&w)).unwrap();
    let rec = d.join("r.json");
    std::fs::write(&rec, remesh_recipe(m.n_faces() / 6, 5)).unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes", "--allow-over-budget"]);
    assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    let notes: Vec<&str> = j["notes"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).filter(|x| x.contains("UV area")).collect();
    assert_eq!(notes.len(), 1, "{j}");
}
