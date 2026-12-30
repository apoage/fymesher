//! FYM-A12: keep-UV decimation of a bake mesh made of many small closed pieces. Each closed piece floors at a few faces,
//! so the single-mesh attribute path cannot reach a budget below the sum of the floors; the opt-in recipe
//! `recipes/attrs/game_multipart_attrs.json` runs the multi-part chain under `--attributes` (hidden pieces dropped,
//! crumbs dropped, small visible pieces replaced by hull / box stand-ins with approximate UVs, the rest decimated
//! per piece with the keep-UV engine) and reaches it, closed pieces staying closed.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_a12_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn json_of(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("stdout is not JSON ({e}): {}\nstderr: {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    })
}

fn recipe_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/attrs/game_multipart_attrs.json")
}

/// One big sphere, `inside` small spheres hidden inside it, `outside` small spheres around it (none touching). Every
/// sphere has two UV charts (its +z and -z halves, planar projections into its own atlas cell): an atlas of many
/// small closed textured pieces, as a game bake reference after the non-manifold cut.
pub fn pieces(inside: usize, outside: usize) -> (TriMesh, WedgeAttrs) {
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let n = 1 + inside + outside;
    let g = (n as f64).sqrt().ceil() as usize;
    let cell = 1.0 / g as f64;
    let mut uv0: Vec<[f32; 2]> = Vec::new();
    for k in 0..n {
        let (c, r, sub) = if k == 0 {
            ([0.0, 0.0, 0.0], 1.0, 3)
        } else if k <= inside {
            let a = k as f64 * 2.399;
            ([0.4 * a.cos(), 0.4 * a.sin(), 0.1 * (k % 3) as f64 - 0.1], 0.08, 2)
        } else {
            let i = (k - inside) as f64;
            let a = i * 2.399;
            let z = -1.2 + 2.4 * (i / outside as f64);
            let rad = 1.6 + 0.3 * ((i * 0.7).sin());
            ([rad * a.cos(), rad * a.sin(), z], 0.05 + 0.1 * ((i * 1.3).sin().abs()), 2)
        };
        let sp = icosphere(1.0, sub);
        let off = pos.len() as u32;
        pos.extend(sp.positions.iter().map(|p| [c[0] + r * p[0], c[1] + r * p[1], c[2] + r * p[2]]));
        let (cx, cy) = ((k % g) as f64 * cell, (k / g) as f64 * cell);
        for t in &sp.triangles {
            tris.push([t[0] + off, t[1] + off, t[2] + off]);
            let zc: f64 = t.iter().map(|&v| sp.positions[v as usize][2]).sum::<f64>();
            for &v in t {
                let p = sp.positions[v as usize];
                // front chart: left half of the cell; back chart: right half, mirrored in u (keeps the winding)
                let (u, w) = if zc >= 0.0 { (0.25 + 0.2 * p[0], 0.5 + 0.4 * p[1]) } else { (0.75 - 0.2 * p[0], 0.5 + 0.4 * p[1]) };
                uv0.push([(cx + cell * u) as f32, (cy + cell * w) as f32]);
            }
        }
    }
    (TriMesh::new(pos, tris), WedgeAttrs { uv0, ..Default::default() })
}

fn run(d: &Path, inp: &Path, rec: &Path, budget: usize, tag: &str) -> (Output, PathBuf) {
    let out = d.join(tag);
    let o = Command::new(bin())
        .args(["run", s(rec), s(inp), "-o", s(&out), "--attributes", "--set", &format!("budget.tris={budget}")])
        .output()
        .unwrap();
    (o, out)
}

#[test]
fn a12_multipart_attrs_reaches_the_budget_on_many_closed_pieces() {
    let d = test_dir("pieces");
    let (m, w) = pieces(5, 120);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let budget = 200;
    let (o, out) = run(&d, &inp, &recipe_path(), budget, "a12");
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    let faces = j["faces"].as_u64().unwrap() as usize;
    assert!(faces <= budget, "budget {budget} not reached: {faces} faces\n{j}");
    assert!(faces >= budget / 2, "budget {budget}: only {faces} faces kept\n{j}");

    // stages: clean, hidden cull (the 5 inner pieces), crumbs, multipart
    let st = j["stages"].as_array().expect("stages[]");
    let mods: Vec<&str> = st.iter().map(|x| x["module"].as_str().unwrap()).collect();
    assert_eq!(mods, ["clean.t210", "cull.hidden_components", "cull.crumbs", "decimate.qem_multipart"], "{j}");
    let mp = j["multipart"].as_array().unwrap();
    assert_eq!(mp[0]["dropped"]["components_dropped"], 5, "{j}");
    assert!(mp[0]["dropped"]["uv_area_freed"].as_f64().unwrap() > 0.0, "{j}");
    assert_eq!(st.last().unwrap()["faces_after"].as_u64(), Some(faces as u64));
    let a = &mp[2]["attributes"];
    assert_eq!(a["budget_reached"], true, "{j}");
    assert_eq!(a["uv_flips_out"], 0, "{j}");

    // the written mesh: UVs on every corner, every kept piece closed (position-welded: 0 open edges)
    let (om, ow) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(ow.uv0.len(), 3 * om.n_faces());
    // the corners stayed on their faces: no output UV lies in the atlas cell of a hidden (dropped) piece 1..=5
    let g = (126f64).sqrt().ceil() as usize;
    for u in &ow.uv0 {
        let (cx, cy) = ((u[0] as f64 * g as f64).floor() as usize, (u[1] as f64 * g as f64).floor() as usize);
        let k = cy * g + cx;
        assert!(!(1..=5).contains(&k), "uv {u:?} is in the cell of hidden piece {k}");
    }
    let mut wm = om.clone();
    wm.weld(0.0);
    let t = topo_summary(&wm);
    assert_eq!(t.boundary_edges, 0, "{t:?}");
    assert!(t.components >= 1, "{t:?}");
    // the crumbs stage took the sub-scale outer pieces (and their texels) with it
    assert!(mp[1]["dropped"]["components_dropped"].as_u64().unwrap() >= 1, "{j}");
    assert!(mp[1]["dropped"]["uv_area_freed"].as_f64().unwrap() > 0.0, "{j}");
    if let Some(px) = a["proxies"].as_u64().filter(|&n| n > 0) {
        assert_eq!(a["proxy_uv"], "approximate", "{px} proxies: {j}");
    }
}

#[test]
fn a12_single_mesh_attribute_path_floors_above_the_same_budget() {
    // the reason for the lane: the single-mesh keep-UV recipe stops above the budget on the same input
    let d = test_dir("single");
    let (m, w) = pieces(5, 120);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let rec = d.join("single.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"single","budget":{"tris":200},"load":{"weld":{"mode":"raw"}},"steps":[
 {"do":"run","id":"clean","module":"clean.t210","params":{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"repair_k3":false,"repair_partner":false,"repair_patches":false,"fix_nonmanifold":false,"fix_orientation":false,"seal":false,"passes":1}},
 {"do":"run","id":"dec","module":"decimate.qem","params":{"target_faces":200,"attributes":{"seam_mode":"free"}}},
 {"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let (o, _) = run(&d, &inp, &rec, 200, "single");
    // FYM-BH1: above the budget x 1.02 (the recipe's tolerance) -> exit 4, output written
    assert_eq!(o.status.code(), Some(4), "{}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    assert!(j["faces"].as_u64().unwrap() > 200, "{j}");
    assert_eq!(j["budget_missed"], true, "{j}");
}

#[test]
fn a12_multipart_attrs_refuses_what_it_cannot_carry() {
    let d = test_dir("refuse");
    let (m, w) = pieces(0, 3);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    for (tag, extra, want) in [
        ("merge", r#","merge_tol_rel":0.001"#, "merge_tol_rel is not supported with attributes"),
        ("nokey", r#","attributes":{"nope":1}"#, "decimate.qem_multipart: params: unknown attributes key 'nope'"),
    ] {
        let rec = d.join(format!("{tag}.json"));
        std::fs::write(
            &rec,
            format!(
                r#"{{"recipe":1,"id":"r","load":{{"weld":{{"mode":"raw"}}}},"steps":[
 {{"do":"run","id":"vis","module":"analysis.visibility"}},
 {{"do":"run","id":"dec","module":"decimate.qem_multipart","params":{{"target_faces":100{extra}}},"inputs":{{"vis":"vis"}}}},
 {{"do":"save","id":"o","path":"out.glb"}}]}}"#
            ),
        )
        .unwrap();
        let (o, _) = run(&d, &inp, &rec, 100, tag);
        assert_eq!(o.status.code(), Some(2), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains(want), "{tag}: {e}");
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Two disjoint visible closed icospheres (`sub = 3`, 2,560 faces total) with outward normals, 2 materials (split by
/// local x >= 0 on each sphere), and 2 UV sets (`TEXCOORD_0` cube-map projection per dominant axis with per-face tile
/// and per-sphere offset; `TEXCOORD_1 = 0.5 * uv0 + (0.25, 0.1)`).
fn two_spheres_attrs(sub: u32) -> (TriMesh, WedgeAttrs) {
    let sp = icosphere(1.0, sub);
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut uv0: Vec<[f32; 2]> = Vec::new();
    let mut uv1: Vec<[f32; 2]> = Vec::new();
    let mut normal: Vec<[f32; 3]> = Vec::new();
    let mut material: Vec<u32> = Vec::new();
    for (ci, cx_off) in [-1.5f64, 1.5f64].into_iter().enumerate() {
        let v_off = pos.len() as u32;
        pos.extend(sp.positions.iter().map(|p| [p[0] + cx_off, p[1], p[2]]));
        for t in &sp.triangles {
            tris.push([t[0] + v_off, t[1] + v_off, t[2] + v_off]);
            let p0 = sp.positions[t[0] as usize];
            let p1 = sp.positions[t[1] as usize];
            let p2 = sp.positions[t[2] as usize];
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
            let (ax, ay, az) = (cx.abs(), cy.abs(), cz.abs());
            let (axis, sign) = if ax >= ay && ax >= az {
                (0usize, if cx >= 0.0 { 1.0 } else { -1.0 })
            } else if ay >= az {
                (1usize, if cy >= 0.0 { 1.0 } else { -1.0 })
            } else {
                (2usize, if cz >= 0.0 { 1.0 } else { -1.0 })
            };
            let tile = (ci * 6 + axis * 2 + usize::from(sign < 0.0)) as f64;
            material.push(u32::from(cx >= 0.0));
            for &vi in t {
                let p = sp.positions[vi as usize];
                let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
                normal.push([(p[0] / len) as f32, (p[1] / len) as f32, (p[2] / len) as f32]);
                let (u, v) = match axis {
                    0 => (p[1] * sign, p[2]),
                    1 => (p[0] * sign, p[2]),
                    _ => (p[0] * sign, p[1]),
                };
                let uv = [(u * 0.4 + 0.5 + tile * 1.5) as f32, (v * 0.4 + 0.5) as f32];
                uv0.push(uv);
                uv1.push([0.5 * uv[0] + 0.25, 0.5 * uv[1] + 0.1]);
            }
        }
    }
    let w = WedgeAttrs {
        uv0,
        uv_extra: vec![uv1],
        normal,
        material,
        materials: vec![
            fymesher_core::attrs::MatRef { name: Some("left".into()), base_color: Some([0.8, 0.2, 0.2, 1.0]) },
            fymesher_core::attrs::MatRef { name: Some("right".into()), base_color: Some([0.2, 0.4, 0.9, 1.0]) },
        ],
        ..Default::default()
    };
    (TriMesh::new(pos, tris), w)
}

#[test]
fn a12_decimate_qem_multipart_carries_two_uvs_normals_materials_locked_default() {
    let d = test_dir("mp_two_uvs");
    let (m_in, w_in) = two_spheres_attrs(3);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_glb_attrs(&inp, &m_in, Some(&w_in)).unwrap();

    // Direct recipe with default attributes (seam_mode: locked, normals: carry, stall_guard: true).
    let rec = d.join("r_mp.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"r-mp","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"v","module":"analysis.visibility","params":{}},{"do":"run","id":"d","module":"decimate.qem_multipart","params":{"target_faces":1200},"inputs":{"vis":"v"}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out = d.join("o_mp");
    let o = Command::new(bin())
        .args(["run", s(&rec), s(&inp), "-o", s(&out), "--attributes"])
        .output()
        .unwrap();
    assert!(o.status.success(), "exit {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    assert_eq!(
        (j["uv0"].clone(), j["normal"].clone(), j["materials"].clone(), j["materials_loaded"].clone()),
        (true.into(), true.into(), 2.into(), 2.into()),
        "{j}"
    );
    let mp = &j["multipart"][0];
    assert_eq!(mp["module"], "decimate.qem_multipart", "{j}");
    assert!(mp["report"]["budget_reached"].is_boolean(), "stall_guard must default ON: {j}");
    let arep = &mp["attributes"];
    assert_eq!(arep["uv_flips_out"], 0, "{j}");
    assert_eq!(arep["opened_seams"], 0, "{j}");
    assert!(arep["seam_edges_in"].as_u64().unwrap() > 0, "{j}");
    assert!(arep["seam_edges_out"].as_u64().unwrap() > 0, "{j}");
    assert_eq!(arep["components_decimated"], 2, "{j}");
    assert!(arep["faces_out"].as_u64().unwrap() < arep["faces_in"].as_u64().unwrap(), "{j}");

    let (m_out, w_out) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(w_out.uv0.len(), 3 * m_out.n_faces());
    assert_eq!(w_out.uv_extra.len(), 1);
    assert_eq!(w_out.uv_extra[0].len(), 3 * m_out.n_faces());
    assert_eq!(w_out.normal.len(), 3 * m_out.n_faces());
    assert_eq!(w_out.material.len(), m_out.n_faces());
    assert_eq!(w_out.materials.len(), 2);
    assert!(w_out.material.contains(&0) && w_out.material.contains(&1), "both materials must survive");
    for (a, b) in w_out.uv0.iter().zip(&w_out.uv_extra[0]) {
        assert!((0.5 * a[0] + 0.25 - b[0]).abs() < 1e-4 && (0.5 * a[1] + 0.1 - b[1]).abs() < 1e-4, "uv1 drift: {a:?} vs {b:?}");
    }
    let mut wm = m_out.clone();
    wm.weld(0.0);
    let topo = topo_summary(&wm);
    assert_eq!(topo.boundary_edges, 0, "{topo:?}");
    assert_eq!(topo.components, 2, "{topo:?}");

    // `stall_guard: null` must default ON, matching `decimate.qem` and `decimate.qem_vis`.
    let rec_null = d.join("r_mp_null.json");
    std::fs::write(
        &rec_null,
        r#"{"recipe":1,"id":"r-mp-null","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"v","module":"analysis.visibility","params":{}},{"do":"run","id":"d","module":"decimate.qem_multipart","params":{"target_faces":1200,"stall_guard":null},"inputs":{"vis":"v"}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out_null = d.join("o_mp_null");
    let o_null = Command::new(bin())
        .args(["run", s(&rec_null), s(&inp), "-o", s(&out_null), "--attributes"])
        .output()
        .unwrap();
    assert!(o_null.status.success(), "exit {:?}: {}", o_null.status.code(), String::from_utf8_lossy(&o_null.stderr));
    let j_null = json_of(&o_null);
    assert!(
        j_null["multipart"][0]["report"]["budget_reached"].is_boolean(),
        "stall_guard: null must default ON like decimate.qem/decimate.qem_vis: {j_null}"
    );
    assert_eq!(std::fs::read(out.join("out.glb")).unwrap(), std::fs::read(out_null.join("out.glb")).unwrap());

    // `builtin:game-multipart` (load.weld exact + $budget.tris) also carries all tables with opened_seams == 0.
    let out_b = d.join("o_builtin");
    let o_b = Command::new(bin())
        .args(["run", "builtin:game-multipart", s(&inp), "-o", s(&out_b), "--attributes", "--set", "budget.tris=1200"])
        .output()
        .unwrap();
    assert!(o_b.status.success(), "exit {:?}: {}", o_b.status.code(), String::from_utf8_lossy(&o_b.stderr));
    let jb = json_of(&o_b);
    let mp_b = jb["multipart"].as_array().unwrap().iter().find(|x| x["module"] == "decimate.qem_multipart").unwrap();
    assert_eq!(mp_b["attributes"]["opened_seams"], 0, "{jb}");
    assert_eq!(mp_b["attributes"]["uv_flips_out"], 0, "{jb}");
    let (mb, wb) = fymesher_core::attrs::load_gltf_attrs(&out_b.join("out.glb")).unwrap();
    assert_eq!(wb.uv_extra.len(), 1);
    assert_eq!(wb.uv_extra[0].len(), 3 * mb.n_faces());
    assert_eq!(wb.normal.len(), 3 * mb.n_faces());
    assert_eq!(wb.materials.len(), 2);
}

#[test]
fn decimate_qem_multipart_non_attributes_path_matches_base_hash() {
    let d = test_dir("mp_base_hash");
    let (m_in, _) = two_spheres_attrs(2);
    let inp = d.join("two.glb");
    fymesher_core::io::save_glb(&inp, &m_in).unwrap();
    let out = d.join("o");
    let o = Command::new(bin())
        .args(["run", "builtin:game-multipart", s(&inp), "-o", s(&out), "--set", "budget.tris=300"])
        .output()
        .unwrap();
    assert!(o.status.success(), "exit {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
    let got = format!("{:016x}", fnv1a_64(&std::fs::read(out.join("out.glb")).unwrap()));
    const BASE_FNV1A64: &str = "27d46728ec47b54c";
    assert_eq!(got, BASE_FNV1A64, "non-attributes builtin:game-multipart out.glb changed");
}
