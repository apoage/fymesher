//! FYM-INT297: `fymesher run --attributes` carries UVs, colours, normals and materials through `voxel.remesh`
//! (closest-point post-pass, `docs/ATTRS_REBUILD.md`), counts the faces it had to synthesize, and names a cell clamp.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::TriMesh;

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("attributes_voxel_cli_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["600", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

fn recipe(params: &str) -> String {
    format!(
        r#"{{"recipe":1,"id":"vx","load":{{"weld":{{"mode":"exact"}}}},"steps":[{{"do":"run","id":"v","module":"voxel.remesh","params":{params}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#
    )
}

/// Run `voxel.remesh` under `--attributes` on (`m`, `w`); return the report and the loaded output.
fn voxel(tag: &str, m: &TriMesh, w: &WedgeAttrs) -> (serde_json::Value, TriMesh, WedgeAttrs) {
    voxel_with(tag, "{}", m, w)
}

fn voxel_with(tag: &str, params: &str, m: &TriMesh, w: &WedgeAttrs) -> (serde_json::Value, TriMesh, WedgeAttrs) {
    let d = test_dir(tag);
    let input = d.join("in.glb");
    fymesher_core::attrs::save_glb_attrs(&input, m, Some(w)).unwrap();
    let rec = d.join("r.json");
    std::fs::write(&rec, recipe(params)).unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "stderr: {}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    let (mo, wo) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    let mut welded = mo.clone();
    welded.weld(0.0);
    assert!(fymesher_core::halfedge::topology_report(&welded).closed_manifold, "output is not closed");
    (j, mo, wo)
}

fn uv_area(uv: &[[f32; 2]]) -> f64 {
    uv.as_chunks::<3>().0.iter()
        .map(|c| {
            let (a, b) = ([c[1][0] - c[0][0], c[1][1] - c[0][1]], [c[2][0] - c[0][0], c[2][1] - c[0][1]]);
            0.5 * f64::from(a[0] * b[1] - a[1] * b[0]).abs()
        })
        .sum()
}

fn planar(p: [f64; 3]) -> [f32; 2] {
    [((p[0] + 1.0) / 2.0) as f32, ((p[1] + 1.0) / 2.0) as f32]
}

fn uv_by(m: &TriMesh, f: impl Fn(usize, [f64; 3]) -> [f32; 2]) -> Vec<[f32; 2]> {
    m.triangles.iter().enumerate().flat_map(|(i, t)| t.map(|v| f(i, m.positions[v as usize]))).collect()
}

/// (b) + (c, closed): a closed icosphere, uv linear in xy, keeps every corner and its UV area; nothing is synthesized.
#[test]
fn voxel_keeps_uv_on_a_closed_sphere_and_synthesizes_nothing() {
    let m = fymesher_core::primitives::icosphere(1.0, 4);
    let w = WedgeAttrs { uv0: uv_by(&m, |_, p| planar(p)), ..Default::default() };
    let area_in = uv_area(&w.uv0);
    let (j, o, wo) = voxel("sphere", &m, &w);
    assert_eq!(j["voxel"][0]["faces_synthesized"], 0, "{j}");
    assert_eq!(wo.uv0.len(), 3 * o.n_faces());
    let mut max_err = 0.0f32;
    for (c, &v) in o.triangles.iter().flatten().enumerate() {
        let e = planar(o.positions[v as usize]);
        max_err = max_err.max((wo.uv0[c][0] - e[0]).hypot(wo.uv0[c][1] - e[1]));
    }
    let ratio = uv_area(&wo.uv0) / area_in;
    assert!(max_err < 0.02, "max corner uv error {max_err}, area ratio {ratio}");
    assert!(ratio > 0.9, "uv area out/in {ratio}");
}

/// (c, open): the open neck of the head is capped; those faces have no source and are counted, with a note.
#[test]
fn voxel_counts_synthesized_faces_on_the_open_head() {
    let head = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../templates/human_head/lod0.obj");
    let mut m = fymesher_core::io::load(&head).unwrap();
    m.weld(0.0);
    let w = WedgeAttrs { uv0: uv_by(&m, |_, p| [p[0] as f32, p[1] as f32]), ..Default::default() };
    let (j, o, _) = voxel("head", &m, &w);
    let n = j["voxel"][0]["faces_synthesized"].as_u64().unwrap_or_else(|| panic!("{j}"));
    let share = j["voxel"][0]["synthesized_share"].as_f64().unwrap();
    assert!(n > 0 && (n as usize) < o.n_faces() / 2, "{n} of {}", o.n_faces());
    assert!((share - n as f64 / o.n_faces() as f64).abs() < 1e-12, "{share}");
    assert!(j["notes"].as_array().unwrap().iter().any(|s| s.as_str().unwrap().contains("synthesized")), "{j}");
}

/// (d): two UV islands (hemispheres, far apart in u): no output triangle mixes them.
#[test]
fn voxel_output_faces_never_mix_uv_islands() {
    let m = fymesher_core::primitives::icosphere(1.0, 3);
    let south = |f: usize| m.triangles[f].iter().map(|&v| m.positions[v as usize][2]).sum::<f64>() < 0.0;
    let w = WedgeAttrs {
        uv0: uv_by(&m, |f, p| {
            let u = ((p[0] + 1.0) * 0.2) as f32;
            [u + if south(f) { 0.6 } else { 0.0 }, ((p[1] + 1.0) * 0.5) as f32]
        }),
        ..Default::default()
    };
    let (_, _, wo) = voxel("islands", &m, &w);
    let mixed = wo.uv0.as_chunks::<3>().0.iter().filter(|c| c.iter().any(|u| u[0] < 0.5) && c.iter().any(|u| u[0] >= 0.5)).count();
    assert_eq!(mixed, 0);
}

/// (e): a cube with a material and a UV chart per x half keeps the material border and each half's chart.
#[test]
fn voxel_keeps_the_material_border_of_a_two_chart_cube() {
    let m = fymesher_core::primitives::cube();
    // split the cube into x halves by subdividing it until every face lies on one side of the middle
    let mid = m.positions.iter().map(|p| p[0]).sum::<f64>() / m.positions.len() as f64;
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    for t in &m.triangles {
        let [a, b, c] = t.map(|v| m.positions[v as usize]);
        let n = 4;
        let at = |i: usize, j: usize| -> [f64; 3] {
            std::array::from_fn(|k| a[k] + (b[k] - a[k]) * i as f64 / n as f64 + (c[k] - a[k]) * j as f64 / n as f64)
        };
        for i in 0..n {
            for j in 0..n - i {
                let base = pos.len() as u32;
                pos.extend([at(i, j), at(i + 1, j), at(i, j + 1)]);
                tris.push([base, base + 1, base + 2]);
                if i + j + 1 < n {
                    let base = pos.len() as u32;
                    pos.extend([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
                    tris.push([base, base + 1, base + 2]);
                }
            }
        }
    }
    let mut m = TriMesh::new(pos, tris);
    m.weld(1e-9);
    let right = |f: usize| m.triangles[f].iter().map(|&v| m.positions[v as usize][0]).sum::<f64>() / 3.0 > mid;
    let w = WedgeAttrs {
        uv0: uv_by(&m, |f, p| [(p[1] * 0.1 + p[2] * 0.1) as f32 + if right(f) { 0.7 } else { 0.2 }, p[0] as f32]),
        material: (0..m.n_faces()).map(|f| u32::from(right(f))).collect(),
        materials: vec![
            MatRef { name: Some("left".into()), base_color: Some([0.2, 0.4, 0.9, 1.0]) },
            MatRef { name: Some("right".into()), base_color: Some([0.9, 0.3, 0.2, 1.0]) },
        ],
        ..Default::default()
    };
    let (j, o, wo) = voxel("cube", &m, &w);
    assert_eq!(j["materials"], 2, "{j}");
    let mut checked = [0usize; 2];
    for f in 0..o.n_faces() {
        let x = o.triangles[f].iter().map(|&v| o.positions[v as usize][0]).sum::<f64>() / 3.0;
        let name = wo.materials[wo.material[f] as usize].name.as_deref().unwrap();
        let us = [wo.uv0[3 * f][0], wo.uv0[3 * f + 1][0], wo.uv0[3 * f + 2][0]];
        assert!(us.iter().all(|&u| (u < 0.5) == (name == "left")), "face {f}: {name} with u {us:?}");
        if (x - mid).abs() > 0.1 {
            let want = if x > mid { "right" } else { "left" };
            assert_eq!(name, want, "face {f} at x={x}");
            checked[usize::from(x > mid)] += 1;
        }
    }
    assert!(checked[0] > 0 && checked[1] > 0, "{checked:?}");
}

/// The source set: a hidden inner skin just under the visible one must not win the closest query.
#[test]
fn voxel_does_not_smear_hidden_skin_attributes() {
    let outer = fymesher_core::primitives::icosphere(1.0, 4);
    let inner = fymesher_core::primitives::icosphere(0.999, 4);
    let (mut m, n) = (outer.clone(), outer.n_faces());
    let off = m.positions.len() as u32;
    m.positions.extend(&inner.positions);
    m.triangles.extend(inner.triangles.iter().map(|t| t.map(|v| v + off)));
    let w = WedgeAttrs {
        uv0: uv_by(&m, |f, p| {
            let [u, v] = planar(p);
            [u, v + if f >= n { 2.0 } else { 0.0 }]
        }),
        ..Default::default()
    };
    let (_, _, wo) = voxel("skin", &m, &w);
    let hidden = wo.uv0.iter().filter(|u| u[1] > 1.5).count();
    assert_eq!(hidden, 0, "{hidden} of {} corners took the hidden skin's UV", wo.uv0.len());
}

/// (f): a budget missed because the cell was clamped says so, on the plain and the `--attributes` path.
#[test]
fn voxel_budget_miss_names_the_cell_clamp() {
    let d = test_dir("clamp");
    let input = d.join("in.glb");
    let m = fymesher_core::primitives::icosphere(1.0, 4);
    let w = WedgeAttrs { uv0: uv_by(&m, |_, p| planar(p)), ..Default::default() };
    fymesher_core::attrs::save_glb_attrs(&input, &m, Some(&w)).unwrap();
    let rec = d.join("r.json");
    std::fs::write(&rec, recipe(r#"{"target_faces":2000}"#)).unwrap();
    for (name, extra) in [("plain", None), ("attrs", Some("--attributes"))] {
        let out = d.join(name);
        let mut args = vec!["run", rec.to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap()];
        args.extend(extra);
        let r = run_cli(&args);
        assert_eq!(r.status.code(), Some(4), "{name}: {}", String::from_utf8_lossy(&r.stderr));
        let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        let why = j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap_or_else(|| panic!("{name}: {j}"));
        assert!(why.contains("clamp") && why.contains("max_cell_rel"), "{name}: {why}");
    }
}

/// A closed unit cube with a square blind hole (width .15, depth .9) from the top, tessellated on one rectilinear
/// grid; the flag per face says whether it lines the hole.
fn hole_cube() -> (TriMesh, Vec<bool>) {
    let xs = [0.0, 0.142, 0.283, 0.425, 0.475, 0.525, 0.575, 0.717, 0.858, 1.0];
    let zs = [0.0, 0.1, 0.19, 0.28, 0.37, 0.46, 0.55, 0.64, 0.73, 0.82, 0.91, 1.0];
    let ax: [&[f64]; 3] = [&xs, &xs, &zs];
    let n = ax.map(|a| a.len() as isize - 1);
    let hole = |c: [isize; 3]| (3..6).contains(&c[0]) && (3..6).contains(&c[1]) && c[2] >= 1;
    let inside = |c: [isize; 3]| (0..3).all(|k| c[k] >= 0 && c[k] < n[k]);
    let solid = |c: [isize; 3]| inside(c) && !hole(c);
    let (mut pos, mut tris, mut lining) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let c = [i, j, k];
                if !solid(c) {
                    continue;
                }
                for axis in 0..3 {
                    for side in [0isize, 1] {
                        let mut o = c;
                        o[axis] += 2 * side - 1;
                        if solid(o) {
                            continue;
                        }
                        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                        let base = pos.len() as u32;
                        for (du, dv) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                            let mut q = c;
                            q[axis] += side;
                            q[u] += du;
                            q[v] += dv;
                            pos.push(std::array::from_fn(|a| ax[a][q[a] as usize]));
                        }
                        let t = if side == 1 { [[0, 1, 2], [0, 2, 3]] } else { [[0, 2, 1], [0, 3, 2]] };
                        for f in t {
                            tris.push(f.map(|x| base + x));
                            lining.push(inside(o));
                        }
                    }
                }
            }
        }
    }
    let mut m = TriMesh::new(pos, tris);
    m.weld(1e-9);
    (m, lining)
}

/// FYM-FIX312: walls deep in a recess (missed by the visibility pass) take their own attributes and are not counted as
/// synthesized.
#[test]
fn voxel_keeps_the_attributes_of_deep_recess_walls() {
    let (m, lining) = hole_cube();
    assert!(fymesher_core::halfedge::topology_report(&m).closed_manifold, "fixture is not closed");
    let (red, green) = ([1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    let color0 = lining.iter().flat_map(|&l| [if l { red } else { green }; 3]).collect();
    let w = WedgeAttrs { color0, ..Default::default() };
    let (j, o, wo) = voxel_with("hole", r#"{"target_faces":33000}"#, &m, &w);
    let (mut walls, mut wrong) = (0, 0);
    for (f, t) in o.triangles.iter().enumerate() {
        let c: [f64; 3] = std::array::from_fn(|k| t.iter().map(|&v| o.positions[v as usize][k]).sum::<f64>() / 3.0);
        if (c[0] - 0.5).abs() < 0.09 && (c[1] - 0.5).abs() < 0.09 && c[2] > 0.16 && c[2] < 0.94 {
            walls += 1;
            wrong += usize::from((0..3).any(|k| wo.color0[3 * f + k][0] < 0.9 || wo.color0[3 * f + k][1] > 0.1));
        }
    }
    assert!(walls > 500, "the hole is not in the output: {walls} wall faces");
    assert_eq!(wrong, 0, "{wrong} of {walls} hole faces are not red; {j}");
    assert_eq!(j["voxel"][0]["faces_synthesized"], 0, "{j}");
}
