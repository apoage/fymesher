//! FYM-WT1: the WATERTIGHT RULE post-condition on every mesh-writing command: `watertight_check` in the JSON report,
//! exit 3 when a closed input gives an open output that is not `open_by_design` (the file IS written), `--allow-open`
//! turns that into exit 0, an open input is never an error.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::watertight::topo_summary;
use fymesher_core::{io, TriMesh};
use serde_json::Value;

/// The CLI under test; `FYMESHER_BIN` pins a copied binary (the shared cargo target dir can be rewritten mid-test by
/// another job's build).
fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_wt1_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cli(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().expect("spawn fymesher")
}

fn json_of(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("stdout is not JSON ({e}): {}\nstderr: {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    })
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn concat(parts: &[TriMesh]) -> TriMesh {
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for m in parts {
        let off = pos.len() as u32;
        pos.extend_from_slice(&m.positions);
        tri.extend(m.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    TriMesh::new(pos, tri)
}

fn moved(m: &TriMesh, d: [f64; 3], scale: f64) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] * scale + d[0], p[1] * scale + d[1], p[2] * scale + d[2]]).collect(), m.triangles.clone())
}

/// A big closed box with a closed sphere half sunk into its +x face: both shells are closed, so the input is
/// watertight; the sphere's faces inside the box are never seen (visibility 0), so `topo.drop_hidden` leaves an open cap.
fn box_with_sunk_sphere() -> TriMesh {
    concat(&[moved(&cube(), [0.0, 0.0, 0.0], 4.0), moved(&icosphere(0.6, 3), [2.0, 0.0, 0.0], 1.0)])
}

const DROP_HIDDEN: &str = r#"{"recipe":1,"id":"wt1-drop-hidden","load":{"weld":{"mode":"exact"}},"steps":[
 {"do":"run","id":"vis","module":"analysis.visibility"},
 {"do":"run","id":"drop","module":"topo.drop_hidden","inputs":{"vis":"vis"}},
 {"do":"save","id":"out","path":"out.obj"}]}"#;

#[test]
fn wt1_decimate_of_a_closed_sphere_is_watertight_exit_0() {
    let d = test_dir("dec");
    let inp = d.join("in.obj");
    io::save(&inp, &icosphere(1.0, 3)).unwrap();
    let out = d.join("out.obj");
    let o = cli(&["decimate", s(&inp), "-o", s(&out), "--target-faces", "200"]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let w = &json_of(&o)["watertight_check"];
    assert_eq!(w["watertight"], true, "{w}");
    assert_eq!(w["input_watertight"], true);
    assert_eq!(w["opened"], false);
    assert_eq!(w["open_by_design"], false);
    assert_eq!(w["boundary_edges"], 0);
    assert_eq!(w["allow_open"], false);
}

#[test]
fn wt1_an_open_input_is_never_an_error() {
    let d = test_dir("open");
    let mut m = icosphere(1.0, 3);
    m.triangles.truncate(m.triangles.len() - 7);
    let inp = d.join("in.obj");
    io::save(&inp, &m).unwrap();
    for args in [
        vec!["decimate", s(&inp), "-o", "OUT/a.obj", "--target-faces", "200"],
        vec!["clean", s(&inp), "-o", "OUT/b.obj"],
    ] {
        let args: Vec<String> = args.iter().map(|a| a.replace("OUT", s(&d))).collect();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let o = cli(&args);
        assert_eq!(o.status.code(), Some(0), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        let w = &json_of(&o)["watertight_check"];
        assert_eq!(w["input_watertight"], false, "{w}");
        assert_eq!(w["opened"], false, "{w}");
    }
}

#[test]
fn wt1_drop_hidden_on_a_closed_input_exits_3_with_the_file_written() {
    let d = test_dir("drop");
    let inp = d.join("in.obj");
    let m = box_with_sunk_sphere();
    assert!(topo_summary(&m).watertight);
    io::save(&inp, &m).unwrap();
    let rec = d.join("drop.json");
    std::fs::write(&rec, DROP_HIDDEN).unwrap();
    let out = d.join("o1");
    let o = cli(&["run", s(&rec), s(&inp), "-o", s(&out)]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(3), "{err}");
    assert!(err.contains("watertight rule broken"), "{err}");
    let j = json_of(&o);
    let w = &j["watertight_check"];
    assert_eq!((w["opened"].as_bool(), w["open_by_design"].as_bool(), w["watertight"].as_bool()), (Some(true), Some(false), Some(false)), "{w}");
    assert!(w["boundary_edges"].as_u64().unwrap() > 0);
    // the output IS written, and run.json carries the same record
    let written = io::load(&out.join("out.obj")).unwrap();
    assert!(!topo_summary(&written).watertight);
    let rj: Value = serde_json::from_str(&std::fs::read_to_string(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(rj["watertight_check"]["opened"], true);

    // --allow-open: exit 0, the fields still say so
    let o = cli(&["run", s(&rec), s(&inp), "-o", s(&d.join("o2")), "--allow-open"]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let w = &json_of(&o)["watertight_check"];
    assert_eq!((w["opened"].as_bool(), w["allow_open"].as_bool()), (Some(true), Some(true)));

    // the recipe labels the output open on purpose: exit 0, labelled
    let o = cli(&["run", s(&rec), s(&inp), "-o", s(&d.join("o3")), "--set", "drop.open_by_design=true"]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let w = &json_of(&o)["watertight_check"];
    assert_eq!((w["opened"].as_bool(), w["open_by_design"].as_bool()), (Some(true), Some(true)), "{w}");
}

#[test]
fn wt1_voxel_and_quad_report_the_check() {
    let d = test_dir("vq");
    let inp = d.join("in.obj");
    io::save(&inp, &icosphere(1.0, 3)).unwrap();
    let o = cli(&["voxel", s(&inp), "-o", s(&d.join("v.glb")), "--cell", "0.1", "--no-project"]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let w = &json_of(&o)["watertight_check"];
    assert_eq!((w["watertight"].as_bool(), w["opened"].as_bool()), (Some(true), Some(false)), "{w}");
    let o = cli(&["quad", s(&inp), "--out", s(&d.join("q")), "--budgets", "600"]);
    assert!(matches!(o.status.code(), Some(0) | Some(3)), "{}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    let w = &j["watertight_check"];
    assert_eq!(w["meshes_checked"], 1, "{w}");
    assert_eq!(j["lods"][0]["opened"], w["opened"]);
    assert_eq!(o.status.code() == Some(3), w["opened"].as_bool().unwrap());
    // quad_report.json stays byte-identical to the router's file: no watertight record there
    let rep: Value = serde_json::from_str(&std::fs::read_to_string(d.join("q").join("quad_report.json")).unwrap()).unwrap();
    assert!(rep.get("watertight_check").is_none());
}

/// The check welds by exact position: an attribute writer that splits every vertex at UV seams does not make cracks.
#[test]
fn wt1_attributes_glb_seams_are_not_cracks() {
    let d = test_dir("attrs");
    let m = icosphere(1.0, 2);
    let mut obj = String::new();
    for p in &m.positions {
        obj.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
    }
    // one vt per face corner: every edge is a UV seam
    for (f, _) in m.triangles.iter().enumerate() {
        for k in 0..3 {
            obj.push_str(&format!("vt {} {}\n", (f % 17) as f64 / 17.0 + 0.01 * k as f64, (f / 17) as f64 / 17.0));
        }
    }
    for (f, t) in m.triangles.iter().enumerate() {
        obj.push_str(&format!("f {}/{} {}/{} {}/{}\n", t[0] + 1, 3 * f + 1, t[1] + 1, 3 * f + 2, t[2] + 1, 3 * f + 3));
    }
    let inp = d.join("in.obj");
    std::fs::write(&inp, obj).unwrap();
    let rec = d.join("dec.json");
    std::fs::write(&rec, r#"{"recipe":1,"id":"dec-attrs","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":200}},{"do":"save","id":"o","path":"out.glb"}]}"#).unwrap();
    let out = d.join("o");
    let o = cli(&["run", s(&rec), s(&inp), "-o", s(&out), "--attributes"]);
    // FYM-BH1: the keep-UV floor (320 faces for 200) exits 4; the subject here is the watertight check
    assert_eq!(o.status.code(), Some(4), "{}", String::from_utf8_lossy(&o.stderr));
    let w = &json_of(&o)["watertight_check"];
    assert_eq!((w["watertight"].as_bool(), w["input_watertight"].as_bool()), (Some(true), Some(true)), "{w}");
    // the written GLB is split at the seams (open per index), closed per position
    let (g, _) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert!(fymesher_core::topology_report(&g).boundary_edges > 0);
    assert!(topo_summary(&g).watertight);
}

/// Step 5: `clean` keeps a watertight input watertight, also far from the origin (BACKLOG D3: translated icosphere).
#[test]
fn wt1_clean_keeps_a_closed_input_closed_also_translated() {
    let d = test_dir("clean");
    for (i, off) in [0.0, 1e3, 1e5].iter().enumerate() {
        let inp = d.join(format!("in{i}.obj"));
        io::save(&inp, &moved(&icosphere(1.0, 3), [*off, -*off, 0.5 * *off], 1.0)).unwrap();
        let o = cli(&["clean", s(&inp), "-o", s(&d.join(format!("out{i}.obj")))]);
        let w = json_of(&o)["watertight_check"].clone();
        assert_eq!(o.status.code(), Some(0), "offset {off}: {w} {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(w["watertight"], true, "offset {off}: {w}");
    }
}

fn torus(rr: f64, r: f64, nu: usize, nv: usize) -> TriMesh {
    let mut p = Vec::new();
    let mut t = Vec::new();
    for i in 0..nu {
        let a = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
        for j in 0..nv {
            let b = 2.0 * std::f64::consts::PI * j as f64 / nv as f64;
            p.push([(rr + r * b.cos()) * a.cos(), (rr + r * b.cos()) * a.sin(), r * b.sin()]);
        }
    }
    for i in 0..nu {
        for j in 0..nv {
            let (q, i1, j1) = (|i: usize, j: usize| (i * nv + j) as u32, (i + 1) % nu, (j + 1) % nv);
            t.push([q(i, j), q(i1, j), q(i1, j1)]);
            t.push([q(i, j), q(i1, j1), q(i, j1)]);
        }
    }
    TriMesh::new(p, t)
}

/// Audit P1 (a): `decimate.qem_multipart`'s default stall recovery (passes 2-3, topology change on) used to leave a
/// non-manifold edge on a closed torus that stalls above its budget (main c7f0cee: thin torus @ 24 / 28 / 30 and the
/// 24x12 torus @ 12 -> 1-2 non-manifold edges, exit 0). Now the component stays closed (or stops above budget).
#[test]
fn wt1_multipart_stall_recovery_keeps_a_closed_torus_closed() {
    let d = test_dir("mp");
    for (name, m, budgets) in [
        ("thin", torus(1.0, 0.05, 48, 6), vec![24, 28, 30]),
        ("fat", torus(1.0, 0.3, 24, 12), vec![12]),
    ] {
        let inp = d.join(format!("{name}.obj"));
        io::save(&inp, &m).unwrap();
        for b in budgets {
            let out = d.join(format!("{name}_{b}"));
            let o = cli(&["run", "builtin:game-multipart", s(&inp), "-o", s(&out), "--set", &format!("budget.tris={b}")]);
            let j = json_of(&o);
            let w = &j["watertight_check"];
            // FYM-BH1: exit 4 exactly when the run reports a missed budget (the subject here is the watertight check)
            let want = if j["budget_missed"] == true { 4 } else { 0 };
            assert_eq!(o.status.code(), Some(want), "{name}@{b}: {w} {}", String::from_utf8_lossy(&o.stderr));
            assert_eq!((w["watertight"].as_bool(), w["opened"].as_bool()), (Some(true), Some(false)), "{name}@{b}: {w}");
            let g = io::load(&out.join("out.glb")).unwrap();
            assert!(topo_summary(&g).watertight, "{name}@{b}");
        }
    }
}

/// FYM-WT1v step 2: a `.glb` input duplicates vertex indices along UV seams (`load_gltf_attrs` loads raw unwelded
/// indices). Running `decimate.qem` under `--attributes` WITHOUT a preceding `clean.t210` step must exact-weld 3D
/// positions before decimating (keeping per-corner UVs untouched), instead of treating UV seams as open mesh borders
/// and cracking the closed mesh in 3D across `locked`, `slide`, and `free` seam modes.
#[test]
fn wt1_raw_decimate_attributes_on_seam_split_glb_welds_positions_without_cracking() {
    let d = test_dir("attrs_glb_in");
    let m = icosphere(1.0, 2);
    let mut uv0 = Vec::with_capacity(3 * m.n_faces());
    for t in &m.triangles {
        let cz = (m.positions[t[0] as usize][2] + m.positions[t[1] as usize][2] + m.positions[t[2] as usize][2]) / 3.0;
        let u_off = if cz >= 0.0 { 0.25f32 } else { 0.75f32 };
        for &v in t {
            let p = m.positions[v as usize];
            uv0.push([u_off + 0.2 * p[0] as f32, 0.5 + 0.2 * p[1] as f32]);
        }
    }
    let w = fymesher_core::attrs::WedgeAttrs { uv0, ..Default::default() };
    let inp_glb = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp_glb, &m, Some(&w)).unwrap();
    // Raw glTF load has split vertex indices along the equator UV seam, while position-welded topology is closed.
    let (raw_in, _) = fymesher_core::attrs::load_gltf_attrs(&inp_glb).unwrap();
    assert!(fymesher_core::topology_report(&raw_in).boundary_edges > 0);
    assert!(topo_summary(&raw_in).watertight);

    for mode in ["locked", "slide", "free"] {
        let rec = d.join(format!("dec_{mode}.json"));
        std::fs::write(
            &rec,
            format!(
                r#"{{"recipe":1,"id":"dec-attrs-{mode}","load":{{"weld":{{"mode":"raw"}}}},"steps":[{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":80,"attributes":{{"seam_mode":"{mode}"}}}}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#
            ),
        )
        .unwrap();
        let out = d.join(format!("out_{mode}"));
        let o = cli(&["run", s(&rec), s(&inp_glb), "-o", s(&out), "--attributes"]);
        assert_eq!(o.status.code(), Some(0), "mode={mode}: {}", String::from_utf8_lossy(&o.stderr));
        let j = json_of(&o);
        let wt = &j["watertight_check"];
        assert_eq!(
            (wt["watertight"].as_bool(), wt["input_watertight"].as_bool(), wt["opened"].as_bool(), wt["boundary_edges"].as_u64()),
            (Some(true), Some(true), Some(false), Some(0)),
            "mode={mode}: {wt}"
        );
        assert_eq!(j["decimate"][0]["attributes"]["uv_flips_out"], 0, "mode={mode}: {j}");
        let (g_out, w_out) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
        assert_eq!(w_out.uv0.len(), 3 * g_out.n_faces());
        assert!(topo_summary(&g_out).watertight, "mode={mode}");
    }
}

/// FYM-WT1v step 3: `fymesher info` rejects both an exposed inside-out component beside a larger outward shell
/// (total volume > 0) and an unwelded opposite-winding double wall (total volume 0), while accepting an enclosed cavity.
#[test]
fn wt1_inside_out_component_and_double_wall_are_not_watertight_in_info() {
    let d = test_dir("wt_attacks");
    let mut small_flipped = moved(&icosphere(0.5, 2), [5.0, 0.0, 0.0], 1.0);
    for t in &mut small_flipped.triangles {
        t.swap(1, 2);
    }
    let attack_a = concat(&[moved(&cube(), [0.0, 0.0, 0.0], 4.0), small_flipped]);
    let p_a = d.join("attack_a.obj");
    io::save(&p_a, &attack_a).unwrap();
    let oa = cli(&["info", s(&p_a)]);
    assert_eq!(oa.status.code(), Some(0));
    let ja = &json_of(&oa)["watertight"];
    assert!(ja["volume"].as_f64().unwrap() > 0.0, "{ja}");
    assert_eq!(ja["watertight"], false, "exposed inside-out component must fail: {ja}");

    let eps_shift = f64::from(f32::from_bits(0.5f32.to_bits() + 1) - 0.5f32);
    let mut cube_flipped = moved(&cube(), [eps_shift, 0.0, 0.0], 1.0);
    for t in &mut cube_flipped.triangles {
        t.swap(1, 2);
    }
    let attack_b = concat(&[cube(), cube_flipped]);
    let p_b = d.join("attack_b.obj");
    io::save(&p_b, &attack_b).unwrap();
    let ob = cli(&["info", s(&p_b)]);
    assert_eq!(ob.status.code(), Some(0));
    let jb = &json_of(&ob)["watertight"];
    assert_eq!(jb["watertight"], false, "unwelded opposite-winding double wall must fail: {jb}");
}

