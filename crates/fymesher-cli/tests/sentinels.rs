//! FYM-STR2: one cheap sentinel per command that READS THE WRITTEN FILE (FYM-AOA2 DEDUP-LIST section E). Every test runs
//! the CLI on a generated fixture, re-loads what it wrote and checks the file against an absolute expectation (face
//! counts, watertightness, orientation, a distance to the analytic shape, pixel values), and that the JSON report
//! describes that file. E9 (report == file for every writer) lives in f1_findings.rs
//! (`f1_every_mesh_writer_reports_the_watertight_check`), next to the writer table it extends; E10 (missed face budget
//! exits 4) lives in bh1_budget_cli.rs (`str2_e10_a_missed_keep_uv_budget_never_exits_0`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use fymesher_core::attrs::{load_attrs, save_attrs, MatRef, WedgeAttrs};
use fymesher_core::bvh::Bvh;
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::watertight::{position_welded, topo_summary};
use fymesher_core::{io, TriMesh};
use serde_json::Value;

type V3 = [f64; 3];

/// The CLI under test; `FYMESHER_BIN` pins a copied binary (the shared cargo target dir can be rewritten mid-test).
fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_str2_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

fn cli(args: &[String]) -> Output {
    Command::new(bin()).args(args).stdin(Stdio::null()).output().expect("spawn fymesher")
}

/// Run, require exit 0, return the stdout JSON.
fn ok_json(args: &[String]) -> Value {
    let o = cli(args);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(0), "{args:?}: {err}");
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{args:?}: stdout is not JSON ({e}): {err}"))
}

fn args(a: &[&str]) -> Vec<String> {
    a.iter().map(|x| x.to_string()).collect()
}

fn n(j: &Value, ptr: &str) -> u64 {
    j.pointer(ptr).and_then(Value::as_u64).unwrap_or_else(|| panic!("no {ptr} in the report: {j}"))
}

fn norm(p: V3) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

fn dist(a: V3, b: V3) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn centroid(m: &TriMesh, f: usize) -> V3 {
    let (a, b, c) = m.tri(f);
    [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
}

/// The n x n split unit cube, outward, exact shared vertices (vertex ids in row order per side).
fn split_cube(n: usize) -> TriMesh {
    let sides: [(V3, V3, V3); 6] = [
        ([0., 0., 0.], [0., 1., 0.], [1., 0., 0.]),
        ([0., 0., 1.], [1., 0., 0.], [0., 1., 0.]),
        ([0., 0., 0.], [1., 0., 0.], [0., 0., 1.]),
        ([0., 1., 0.], [0., 0., 1.], [1., 0., 0.]),
        ([0., 0., 0.], [0., 0., 1.], [0., 1., 0.]),
        ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.]),
    ];
    let mut pos: Vec<V3> = Vec::new();
    let mut ids: std::collections::HashMap<[i64; 3], u32> = Default::default();
    let mut vid = |p: V3, pos: &mut Vec<V3>| -> u32 {
        let k = p.map(|c| (c * 1e9).round() as i64);
        *ids.entry(k).or_insert_with(|| {
            pos.push(p);
            (pos.len() - 1) as u32
        })
    };
    let mut tris = Vec::new();
    for (o, u, v) in sides {
        let at = |i: usize, j: usize| -> V3 {
            let (a, b) = (i as f64 / n as f64, j as f64 / n as f64);
            [o[0] + u[0] * a + v[0] * b, o[1] + u[1] * a + v[1] * b, o[2] + u[2] * a + v[2] * b]
        };
        for j in 0..n {
            for i in 0..n {
                let a = vid(at(i, j), &mut pos);
                let b = vid(at(i + 1, j), &mut pos);
                let c = vid(at(i + 1, j + 1), &mut pos);
                let d = vid(at(i, j + 1), &mut pos);
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
    }
    TriMesh::new(pos, tris)
}

/// Closed cylinder (radius 0.5, height 2) with `nu` around, `nv` rings, fan caps; outward.
fn cylinder(nu: usize, nv: usize) -> TriMesh {
    let mut pos = Vec::new();
    for j in 0..=nv {
        for i in 0..nu {
            let t = std::f64::consts::TAU * i as f64 / nu as f64;
            pos.push([0.5 * t.cos(), 0.5 * t.sin(), 2.0 * j as f64 / nv as f64]);
        }
    }
    let id = |i: usize, j: usize| (j * nu + i % nu) as u32;
    let mut tris = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let (b, t) = (pos.len() as u32, pos.len() as u32 + 1);
    pos.push([0.0, 0.0, 0.0]);
    pos.push([0.0, 0.0, 2.0]);
    for i in 0..nu {
        tris.push([b, id(i + 1, 0), id(i, 0)]);
        tris.push([t, id(i, nv), id(i + 1, nv)]);
    }
    TriMesh::new(pos, tris)
}

/// Faces as cyclic position triples (rotated so the smallest position comes first): orientation is part of the key.
fn face_keys(m: &TriMesh) -> std::collections::HashSet<[[u64; 3]; 3]> {
    (0..m.n_faces())
        .map(|f| {
            let t = m.triangles[f].map(|v| m.positions[v as usize].map(f64::to_bits));
            let r = (0..3).min_by_key(|&k| t[k]).unwrap();
            [t[r], t[(r + 1) % 3], t[(r + 2) % 3]]
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ E1 clean

/// E1: clean seals a hole and drops a zero-volume double-sided card; the WRITTEN mesh is closed, outward (volume of
/// the unit cube), and keeps every face of the cube it was given (same positions, same winding).
#[test]
fn str2_e1_clean_written_mesh_is_closed_outward_and_loses_no_face() {
    let root = test_dir("e1");
    let full = split_cube(4);
    // (a) one quad (2 triangles) cut out: a 4-edge hole only the seal can close
    let mut holed = full.clone();
    holed.triangles.drain(0..2);
    // (b) the closed cube plus a closed, consistently oriented, zero-volume card (a triangle and its reverse)
    let mut carded = full.clone();
    let k = carded.positions.len() as u32;
    carded.positions.extend([[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 1.0, 0.0]]);
    carded.triangles.extend([[k, k + 1, k + 2], [k, k + 2, k + 1]]);
    for (tag, inp) in [("holed", &holed), ("carded", &carded)] {
        let i = root.join(format!("{tag}.obj"));
        let o = root.join(format!("{tag}_out.obj"));
        io::save(&i, inp).unwrap();
        let j = ok_json(&args(&["clean", &s(&i), "-o", &s(&o)]));
        let m = io::load(&o).unwrap();
        let t = topo_summary(&m);
        assert!(t.watertight && t.components == 1, "{tag}: {t:?}");
        assert!((t.volume - 1.0).abs() < 1e-9, "{tag}: outward unit cube volume, got {}", t.volume);
        assert_eq!(n(&j, "/tris_out"), m.n_faces() as u64, "{tag}: report vs file");
        let out = face_keys(&m);
        let kept = face_keys(inp).iter().filter(|k| out.contains(*k)).count();
        let want = if tag == "holed" { holed.n_faces() } else { full.n_faces() };
        assert_eq!(kept, want, "{tag}: every cube face kept with its winding");
        assert_eq!(m.n_faces(), full.n_faces(), "{tag}: the cube's 192 faces, nothing else");
    }
}

// --------------------------------------------------------------------------------------------- E2 decimate

/// E2: icosphere 1280 -> 500: the WRITTEN file has 450..=500 faces, is one closed manifold component, and lies within
/// 1 % of the bbox diagonal of the input both ways (input vertices to the output surface; output vertices and face
/// centroids to the analytic unit sphere).
#[test]
fn str2_e2_decimate_written_mesh_meets_the_budget_closed_and_close() {
    let root = test_dir("e2");
    let (i, o) = (root.join("ico.obj"), root.join("out.obj"));
    let inp = icosphere(1.0, 3);
    io::save(&i, &inp).unwrap();
    let j = ok_json(&args(&["decimate", &s(&i), "-o", &s(&o), "--target-faces", "500"]));
    let m = io::load(&o).unwrap();
    assert!((450..=500).contains(&m.n_faces()), "faces {}", m.n_faces());
    assert_eq!(n(&j, "/topology/faces"), m.n_faces() as u64, "report vs file");
    let t = topo_summary(&m);
    assert!(t.watertight && t.components == 1 && t.nonmanifold_edges == 0, "{t:?}");
    let diag = 2.0 * 3f64.sqrt(); // bbox diagonal of the unit sphere's cube
    let out_to_sphere = m
        .positions
        .iter()
        .map(|&p| (norm(p) - 1.0).abs())
        .chain((0..m.n_faces()).map(|f| (norm(centroid(&m, f)) - 1.0).abs()))
        .fold(0.0, f64::max);
    let bvh = Bvh::from_mesh(&m);
    let in_to_out = inp.positions.iter().map(|&p| dist(p, bvh.closest(p).unwrap().point)).fold(0.0, f64::max);
    assert!(out_to_sphere / diag <= 0.01, "output -> sphere {out_to_sphere}");
    assert!(in_to_out / diag <= 0.01, "input -> output {in_to_out}");
}

// ----------------------------------------------------------------------------- E3 decimate, attribute path

/// A torus (R 1, r 0.4) with isometric UVs and two closing seams (the shape of attributes_step3.rs's staged-relaxation
/// test), as a mesh + per-corner UVs.
fn torus_with_seams(nu: usize, nv: usize) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::new();
    for j in 0..nv {
        let v = std::f64::consts::TAU * j as f64 / nv as f64;
        for i in 0..nu {
            let u = std::f64::consts::TAU * i as f64 / nu as f64;
            let ring = 1.0 + 0.4 * v.cos();
            pos.push([ring * u.cos(), ring * u.sin(), 0.4 * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((j % nv) * nu + (i % nu)) as u32;
    let (mut tris, mut uv) = (Vec::new(), Vec::new());
    for j in 0..nv {
        for i in 0..nu {
            let (u0, u1) = (i as f32 / nu as f32, (i + 1) as f32 / nu as f32);
            let (v0, v1) = (0.4 * j as f32 / nv as f32, 0.4 * (j + 1) as f32 / nv as f32);
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            uv.extend([[u0, v0], [u1, v0], [u1, v1]]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            uv.extend([[u0, v0], [u1, v1], [u0, v1]]);
        }
    }
    let nf = tris.len();
    let mats = vec![MatRef { name: Some("m0".into()), base_color: None }];
    (TriMesh::new(pos, tris), WedgeAttrs { uv0: uv, material: vec![0; nf], materials: mats, ..Default::default() })
}

/// Signed UV area of corner triple `f` (doubled).
fn uv_area2(uv: &[[f32; 2]], f: usize) -> f64 {
    let [a, b, c] = [uv[3 * f], uv[3 * f + 1], uv[3 * f + 2]].map(|p| [p[0] as f64, p[1] as f64]);
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// E3: the keep-UV decimate (`run --attributes`, the recipe make_lods.py writes) on a seamed torus: the passes reach
/// the budget and account for every removed face, and the WRITTEN file carries one UV per corner, no flipped UV
/// triangle, stays closed after a position weld (no seam opened in 3D), with the face count the report gives.
#[test]
fn str2_e3_keep_uv_decimate_written_mesh_keeps_uvs_unflipped_and_closed() {
    let root = test_dir("e3");
    let (m, w) = torus_with_seams(32, 16);
    let i = root.join("torus.obj");
    save_attrs(&i, &m, Some(&w)).unwrap();
    let rec = root.join("recipe.json");
    let target = m.n_faces() / 10;
    std::fs::write(
        &rec,
        serde_json::json!({"recipe": 1, "id": "str2_keep_uv", "load": {"weld": {"mode": "raw"}}, "steps": [
            {"do": "run", "id": "decimate", "module": "decimate.qem",
             "params": {"target_faces": target, "attributes": {"seam_mode": "slide"}}},
            {"do": "save", "id": "save", "path": "out.obj"}]})
        .to_string(),
    )
    .unwrap();
    let out = root.join("r");
    let j = ok_json(&args(&["run", &s(&rec), &s(&i), "-o", &s(&out), "--attributes"]));
    let d = &j["decimate"][0];
    assert_eq!(d["budget_reached"], true, "{d}");
    let passes = d["attributes"]["passes"].as_array().filter(|p| !p.is_empty()).unwrap_or_else(|| panic!("no passes: {d}"));
    let removed: u64 = passes.iter().map(|p| n(p, "/faces_removed")).sum();
    assert_eq!(removed, n(d, "/faces_in") - n(d, "/faces_out"), "the passes account for every removed face: {d}");
    let (o, ow) = load_attrs(&out.join("out.obj")).unwrap();
    assert_eq!(n(d, "/faces_out"), o.n_faces() as u64, "report vs file");
    assert!(o.n_faces() <= target, "{} > {target}", o.n_faces());
    assert_eq!(ow.uv0.len(), 3 * o.n_faces(), "one UV per corner");
    let flipped = (0..o.n_faces()).filter(|&f| uv_area2(&ow.uv0, f) <= 0.0).count();
    assert_eq!(flipped, 0, "UV triangles flipped or degenerate in the written file");
    let t = topo_summary(&position_welded(&o));
    assert!(t.watertight, "a seam opened in 3D: {t:?}");
}

// ----------------------------------------------------------------------------------------------- E4 remesh

/// E4: remesh of the unit icosphere at `--target-edge 0.1`: the WRITTEN file is closed, has the face count of that
/// edge length on the sphere's area within 15 % (4 pi / (sqrt(3) / 4 * 0.01) = 2902), and every vertex lies within
/// 0.02 of the unit sphere.
#[test]
fn str2_e4_remesh_written_mesh_has_the_edge_length_count_and_stays_on_the_sphere() {
    let root = test_dir("e4");
    let (i, o) = (root.join("ico.obj"), root.join("out.obj"));
    io::save(&i, &icosphere(1.0, 3)).unwrap();
    let j = ok_json(&args(&["remesh", &s(&i), "-o", &s(&o), "--target-edge", "0.1"]));
    let m = io::load(&o).unwrap();
    assert_eq!(n(&j, "/topology/faces"), m.n_faces() as u64, "report vs file");
    let t = topo_summary(&m);
    assert!(t.watertight && t.components == 1, "{t:?}");
    let est = 4.0 * std::f64::consts::PI / (3f64.sqrt() / 4.0 * 0.01);
    let r = m.n_faces() as f64 / est;
    assert!((0.85..=1.15).contains(&r), "faces {} vs estimate {est:.0}", m.n_faces());
    let dev = m.positions.iter().map(|&p| (norm(p) - 1.0).abs()).fold(0.0, f64::max);
    assert!(dev <= 0.02, "max |r - 1| = {dev}");
}

// ------------------------------------------------------------------------------------------------- E5 quad

/// Polygon arities of an OBJ file's `f` lines.
fn obj_arities(p: &Path) -> Vec<usize> {
    std::fs::read_to_string(p).unwrap().lines().filter(|l| l.starts_with("f ")).map(|l| l.split_whitespace().count() - 1).collect()
}

/// E5: quad on a closed cylinder at budget 400: the WRITTEN quad OBJ is (nearly) all quads with the counts the report
/// gives; the written triangulated LOD has the report's triangle count, is one closed component (no nested shell).
#[test]
fn str2_e5_quad_written_lod_is_one_closed_component_of_quads() {
    let root = test_dir("e5");
    let i = root.join("cyl.obj");
    io::save(&i, &cylinder(24, 12)).unwrap();
    let out = root.join("q");
    let j = ok_json(&args(&["quad", &s(&i), "--out", &s(&out), "--budgets", "400"]));
    let l = &j["lods"][0];
    let ar = obj_arities(&out.join("lod0_quads_v01.obj"));
    let quads = ar.iter().filter(|&&a| a == 4).count();
    let tris = ar.iter().filter(|&&a| a == 3).count();
    assert_eq!(quads + tris, ar.len(), "only triangles and quads: {ar:?}");
    assert_eq!((quads as u64, tris as u64), (n(l, "/quads"), n(l, "/tri_faces")), "report vs quad OBJ: {l}");
    assert!(quads as f64 / ar.len() as f64 >= 0.9, "quad share {quads} / {}", ar.len());
    let m = io::load(&out.join("lod0_v01.glb")).unwrap();
    assert_eq!(m.n_faces() as u64, n(l, "/tris"), "report vs triangulated LOD");
    assert_eq!(m.n_faces(), 2 * quads + tris, "the GLB is the OBJ triangulated");
    assert!(m.n_faces() <= 400, "{} over the budget", m.n_faces());
    let t = topo_summary(&m);
    assert!(t.watertight && t.components == 1 && t.nonpositive_volume_components == 0, "{t:?}");
}

// --------------------------------------------------------------------------------------------------- E6 uv

/// Do two UV triangles overlap with positive area (touching along an edge or at a vertex does not count)?
/// Separating-axis test on the six edge normals with a small tolerance.
fn uv_overlap(a: [[f64; 2]; 3], b: [[f64; 2]; 3]) -> bool {
    let eps = 1e-7;
    for (p, _) in [(a, b), (b, a)] {
        for k in 0..3 {
            let (e0, e1) = (p[k], p[(k + 1) % 3]);
            let ax = [e0[1] - e1[1], e1[0] - e0[0]];
            let l = (ax[0] * ax[0] + ax[1] * ax[1]).sqrt();
            if l == 0.0 {
                return false;
            }
            let pr = |t: [[f64; 2]; 3]| {
                let v = t.map(|q| (q[0] * ax[0] + q[1] * ax[1]) / l);
                (v[0].min(v[1]).min(v[2]), v[0].max(v[1]).max(v[2]))
            };
            let ((a0, a1), (b0, b1)) = (pr(a), pr(b));
            if a1 <= b0 + eps || b1 <= a0 + eps {
                return false;
            }
        }
    }
    true
}

/// E6: uv on a cube and a cylinder: the WRITTEN OBJ has one UV per corner, all in [0, 1], no flipped or degenerate UV
/// triangle, no two overlapping UV triangles, and the mesh is still closed after a position weld (no 3D seam opened).
#[test]
fn str2_e6_uv_written_layout_is_unflipped_non_overlapping_in_unit_square() {
    let root = test_dir("e6");
    for (tag, inp) in [("cube", cube()), ("cyl", cylinder(24, 6))] {
        let (i, o) = (root.join(format!("{tag}.obj")), root.join(format!("{tag}_uv.obj")));
        io::save(&i, &inp).unwrap();
        let j = ok_json(&args(&["uv", &s(&i), "-o", &s(&o)]));
        let (m, w) = load_attrs(&o).unwrap();
        assert_eq!(n(&j, "/faces"), m.n_faces() as u64, "{tag}: report vs file");
        assert_eq!(m.n_faces(), inp.n_faces(), "{tag}: uv keeps every face");
        assert_eq!(w.uv0.len(), 3 * m.n_faces(), "{tag}: one UV per corner");
        assert!(w.uv0.iter().all(|u| u.iter().all(|&c| (0.0..=1.0).contains(&c))), "{tag}: a UV outside [0, 1]");
        let flipped = (0..m.n_faces()).filter(|&f| uv_area2(&w.uv0, f) <= 0.0).count();
        assert_eq!(flipped, 0, "{tag}: flipped or degenerate UV triangles");
        let tri = |f: usize| [w.uv0[3 * f], w.uv0[3 * f + 1], w.uv0[3 * f + 2]].map(|p| [p[0] as f64, p[1] as f64]);
        let mut overlaps = 0;
        for a in 0..m.n_faces() {
            for b in a + 1..m.n_faces() {
                overlaps += usize::from(uv_overlap(tri(a), tri(b)));
            }
        }
        assert_eq!(overlaps, 0, "{tag}: overlapping UV triangle pairs");
        let t = topo_summary(&position_welded(&m));
        assert!(t.watertight, "{tag}: a 3D seam opened: {t:?}");
    }
}

// ------------------------------------------------------------------------------------------------- E7 bake

/// A flat `n x n` grid on the unit square at height `z`, facing +z.
fn plane(n: u32, z: f64) -> TriMesh {
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64 / n as f64, j as f64 / n as f64, z]);
        }
    }
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(pos, tris)
}

/// Decode an 8-bit RGB PNG: (width, height, pixels row-major top-down).
fn read_rgb8(p: &Path) -> (u32, u32, Vec<u8>) {
    let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(p).unwrap()));
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    assert_eq!((info.color_type, info.bit_depth), (png::ColorType::Rgb, png::BitDepth::Eight), "{}", p.display());
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

/// E7: bake a flat high plane 0.01 above a flat low plane: the WRITTEN normal map is the flat tangent normal
/// (128, 128, 255) +- 2 at the centre texel, the AO of an unoccluded plane is >= 250, and low_baked.glb is the low mesh.
#[test]
fn str2_e7_bake_written_maps_are_flat_normal_and_unoccluded_ao() {
    let root = test_dir("e7");
    let (h, l) = (root.join("high.obj"), root.join("low.obj"));
    io::save(&h, &plane(8, 0.01)).unwrap();
    io::save(&l, &plane(2, 0.0)).unwrap();
    let out = root.join("b");
    let j = ok_json(&args(&[
        "bake", "--high", &s(&h), "--low", &s(&l), "-o", &s(&out), "--size", "64", "--maps", "normal,ao", "--auto-unwrap",
    ]));
    let (w, hh, px) = read_rgb8(&out.join("normal.png"));
    let c = 3 * ((hh / 2 * w + w / 2) as usize);
    let centre = [px[c], px[c + 1], px[c + 2]];
    for (got, want) in centre.iter().zip([128u8, 128, 255]) {
        assert!(got.abs_diff(want) <= 2, "normal map centre {centre:?}, want (128, 128, 255) +- 2");
    }
    let (w, hh, px) = read_rgb8(&out.join("ao.png"));
    let c = 3 * ((hh / 2 * w + w / 2) as usize);
    assert!(px[c] >= 250, "AO of an unoccluded plane: {}", px[c]);
    let m = io::load(&out.join("low_baked.glb")).unwrap();
    assert_eq!(m.n_faces() as u64, n(&j, "/low_faces"), "report vs low_baked.glb");
    assert_eq!(m.n_faces(), 8, "the low plane's 8 faces");
}

// ---------------------------------------------------------------------------------------------- E8 run (router)

/// E8: `run builtin:decimate` on two classes of input, a closed CAD box and an open scan sheet: each WRITTEN mesh has
/// the report's face count and obeys the watertight rule for its class (closed in -> closed out; open in -> exit 0,
/// still open, `opened` false). Class routing itself (recipe ids per class) is scripts/router/route.py (Python), not
/// the Rust CLI: FYM-STR2 hand-back.
#[test]
fn str2_e8_run_written_mesh_obeys_the_watertight_rule_per_class() {
    let root = test_dir("e8");
    // open scan sheet: a 16 x 16 grid with a deterministic height ripple
    let mut sheet = plane(16, 0.0);
    for p in &mut sheet.positions {
        p[2] = 0.02 * (7.0 * p[0]).sin() * (5.0 * p[1]).cos();
    }
    for (tag, inp, closed) in [("box", split_cube(4), true), ("sheet", sheet, false)] {
        let i = root.join(format!("{tag}.obj"));
        io::save(&i, &inp).unwrap();
        let out = root.join(format!("{tag}_r"));
        let j = ok_json(&args(&["run", "builtin:decimate", &s(&i), "-o", &s(&out), "--set", "decimate.target_faces=100"]));
        let m = io::load(&out.join("out.glb")).unwrap();
        assert_eq!(n(&j, "/faces_out"), m.n_faces() as u64, "{tag}: report vs file");
        assert!(m.n_faces() <= 102, "{tag}: {} faces for a budget of 100", m.n_faces());
        let t = topo_summary(&m);
        let w = &j["watertight_check"];
        assert_eq!(w["input_watertight"], closed, "{tag}: {w}");
        assert_eq!(w["opened"], false, "{tag}: {w}");
        assert_eq!(t.watertight, closed, "{tag}: {t:?}");
        if !closed {
            assert!(t.boundary_edges > 0 && t.components == 1, "{tag}: still one open sheet: {t:?}");
        }
    }
}
