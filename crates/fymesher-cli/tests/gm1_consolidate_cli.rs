//! FYM-GM1: the opt-in recipe recipes/gallery/generated_consolidate.json end to end (plain and --attributes): a sphere
//! split into 3 colour patches as separate meshes (OBJ `usemtl` per patch, duplicated border vertices) comes out as
//! one closed manifold skin with its three materials kept.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use fymesher_core::attrs::skin::{GltfSkinSource, SkinW};
use fymesher_core::attrs::{load_gltf_attrs, save_glb_attrs, WedgeAttrs};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::watertight::topo_summary;
use fymesher_core::{io, TriMesh};
use serde_json::{json, Value};

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("gm1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.arg("300").arg(bin()).args(args);
    c.output().unwrap()
}

fn recipe() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/gallery/generated_consolidate.json")
}

/// OBJ of an icosphere split into 3 patches by angle around z; each patch has its own vertices and material.
fn split_sphere_obj(d: &Path, step: f64) -> PathBuf {
    let s = icosphere(1.0, 3);
    let mut obj = String::from("mtllib m.mtl\n");
    let mut nv = 0usize;
    for k in 0..3usize {
        obj.push_str(&format!("usemtl p{k}\n"));
        let mut map = std::collections::HashMap::new();
        let mut faces = String::new();
        for (f, t) in s.triangles.iter().enumerate() {
            let (a, b, c) = s.tri(f);
            let ang = (a[1] + b[1] + c[1]).atan2(a[0] + b[0] + c[0]) + std::f64::consts::PI;
            if ((ang / (2.0 * std::f64::consts::PI / 3.0)) as usize).min(2) != k {
                continue;
            }
            let mut ids = [0usize; 3];
            for c in 0..3 {
                ids[c] = *map.entry(t[c]).or_insert_with(|| {
                    let q = s.positions[t[c] as usize];
                    let f = 1.0 + step * k as f64;
                    let p = [q[0] * f, q[1] * f, q[2] * f];
                    obj.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
                    nv += 1;
                    nv
                });
            }
            faces.push_str(&format!("f {} {} {}\n", ids[0], ids[1], ids[2]));
        }
        obj.push_str(&faces);
    }
    std::fs::write(d.join("m.mtl"), "newmtl p0\nKd 1 0 0\nnewmtl p1\nKd 0 1 0\nnewmtl p2\nKd 0 0 1\n").unwrap();
    let p = d.join("split.obj");
    std::fs::write(&p, obj).unwrap();
    p
}

fn info(p: &Path) -> Value {
    let o = run_cli(&["info", p.to_str().unwrap()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap()
}

#[test]
fn gm1_recipe_turns_split_colour_patches_into_one_closed_skin() {
    let d = test_dir("plain");
    // a 0.25 % radial step per patch: the border vertices no longer coincide (a plain load sees 3 open parts)
    let input = split_sphere_obj(&d, 0.0025);
    let raw = info(&input);
    assert_eq!(raw["topology"]["components"], 3);
    let out = d.join("out");
    let o = run_cli(&["run", recipe().to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let j = info(&out.join("consolidated.glb"));
    assert_eq!(j["topology"]["components"], 1, "{j}");
    assert_eq!(j["topology"]["boundary_edges"], 0, "{j}");
    assert_eq!(j["topology"]["closed_manifold"], true, "{j}");
}

#[test]
fn gm1_recipe_with_attributes_keeps_the_three_materials() {
    let d = test_dir("attrs");
    let input = split_sphere_obj(&d, 0.0);
    let out = d.join("out");
    let o = run_cli(&["run", recipe().to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(j["materials"], 3, "{j}");
    let z = &j["weld_components"][0];
    assert_eq!(z["after"]["boundary_edges"], 0, "{j}");
    assert_eq!(z["after"]["components"], 1, "{j}");
    let t = info(&out.join("consolidated.glb"));
    assert_eq!(t["topology"]["closed_manifold"], true, "{t}");
}

/// Write GM1b's `s5_metaball_blobs` fixture (two interpenetrating closed icospheres with two `usemtl` materials).
fn s5_metaball_obj(d: &Path) -> PathBuf {
    let a = icosphere(1.0, 3);
    let mut b = icosphere(0.8, 3);
    for p in &mut b.positions {
        p[0] += 1.2;
    }
    let mut obj = String::from("mtllib m.mtl\n");
    let mut nv = 0usize;
    for (k, m) in [&a, &b].into_iter().enumerate() {
        obj.push_str(&format!("usemtl p{k}\n"));
        for p in &m.positions {
            obj.push_str(&format!("v {:.9} {:.9} {:.9}\n", p[0], p[1], p[2]));
        }
        for t in &m.triangles {
            obj.push_str(&format!("f {} {} {}\n", t[0] as usize + 1 + nv, t[1] as usize + 1 + nv, t[2] as usize + 1 + nv));
        }
        nv += m.positions.len();
    }
    std::fs::write(d.join("m.mtl"), "newmtl p0\nKd 1 0 0\nnewmtl p1\nKd 0 1 0\n").unwrap();
    let p = d.join("s5_metaball_blobs.obj");
    std::fs::write(&p, obj).unwrap();
    p
}

/// FYM-I12: `weld.components`, `skin.outer` and `clean.t210` (`keep_closed`) go through WT1's `watertight_check`
/// post-condition (run-level record on stdout and `run.json`, exit 3 when a closed input becomes open without
/// `--allow-open`, and step-detail `watertight_*` / `*_watertight` fields unified with `watertight::topo_summary`).
#[test]
fn i12_consolidate_s5_metaball_unifies_wt1_watertight_check_and_step_detail() {
    let d = test_dir("i12_s5");
    let input = s5_metaball_obj(&d);

    // 1. Plain `run` on s5_metaball_blobs: 2 closed blobs -> 1 closed outer skin, exit 0, WT1 run-level record + step detail.
    let out_plain = d.join("out_plain");
    let o = run_cli(&["run", recipe().to_str().unwrap(), input.to_str().unwrap(), "-o", out_plain.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    let rj: Value = serde_json::from_str(&std::fs::read_to_string(out_plain.join("run.json")).unwrap()).unwrap();
    for rec in [&j["watertight_check"], &rj["watertight_check"]] {
        assert_eq!(rec["input_watertight"], true, "{rec}");
        assert_eq!(rec["watertight"], true, "{rec}");
        assert_eq!(rec["opened"], false, "{rec}");
        assert_eq!(rec["open_by_design"], false, "{rec}");
        assert_eq!(rec["boundary_edges"], 0, "{rec}");
        assert_eq!(rec["nonmanifold_edges"], 0, "{rec}");
    }
    let skin_rep = &j["steps"][1]["report"];
    assert_eq!(skin_rep["counts"]["merged"], 1, "{skin_rep}");
    assert_eq!(skin_rep["detail"]["watertight_in"], true, "{skin_rep}");
    assert_eq!(skin_rep["detail"]["watertight_out"], true, "{skin_rep}");
    let clean_rep = &j["steps"][2]["report"];
    assert_eq!(clean_rep["counts"]["input_watertight"], 1, "{clean_rep}");
    assert_eq!(clean_rep["counts"]["output_watertight"], 1, "{clean_rep}");
    assert_eq!(clean_rep["detail"]["keep_closed"]["input_watertight"], true, "{clean_rep}");
    assert_eq!(clean_rep["detail"]["keep_closed"]["output_watertight"], true, "{clean_rep}");

    // 2. `--attributes` run on s5_metaball_blobs: keeps 2 materials, step detail + WT1 run-level `watertight_check`.
    let out_attrs = d.join("out_attrs");
    let oa = run_cli(&[
        "run",
        recipe().to_str().unwrap(),
        input.to_str().unwrap(),
        "-o",
        out_attrs.to_str().unwrap(),
        "--attributes",
    ]);
    assert_eq!(oa.status.code(), Some(0), "{}", String::from_utf8_lossy(&oa.stderr));
    let ja: Value = serde_json::from_slice(&oa.stdout).unwrap();
    assert_eq!(ja["materials"], 2, "{ja}");
    assert_eq!(ja["watertight_check"]["input_watertight"], true, "{ja}");
    assert_eq!(ja["watertight_check"]["watertight"], true, "{ja}");
    assert_eq!(ja["watertight_check"]["opened"], false, "{ja}");
    assert_eq!(ja["skin_outer"][0]["merged"], 1, "{ja}");
    assert_eq!(ja["skin_outer"][0]["watertight_in"], true, "{ja}");
    assert_eq!(ja["skin_outer"][0]["watertight_out"], true, "{ja}");
    assert_eq!(ja["clean"][0]["keep_closed"]["input_watertight"], true, "{ja}");
    assert_eq!(ja["clean"][0]["keep_closed"]["output_watertight"], true, "{ja}");

    // 3. Skinned glTF (`FYM-SK1`) + `generated_consolidate.json --attributes`: skin influences carried cleanly.
    let a = icosphere(1.0, 2);
    let mut b = icosphere(0.8, 2);
    for p in &mut b.positions {
        p[0] += 1.2;
    }
    let na = a.positions.len() as u32;
    let mut pos = a.positions.clone();
    pos.extend_from_slice(&b.positions);
    let mut tris = a.triangles.clone();
    tris.extend(b.triangles.iter().map(|t| [t[0] + na, t[1] + na, t[2] + na]));
    let s5_mesh = TriMesh::new(pos, tris);
    let ident_ibm = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let sw = WedgeAttrs {
        skin: (0..3 * s5_mesh.n_faces())
            .map(|c| SkinW {
                joints: [u16::from(c >= 3 * a.n_faces()), 0, 0, 0, 0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            })
            .collect(),
        skin_src: Some(Arc::new(GltfSkinSource {
            sets: 1,
            skin: json!({"joints": [0, 1], "skeleton": 0}),
            n_joints: 2,
            ibm: vec![ident_ibm; 2],
            nodes: vec![json!({"children": [1]}), json!({})],
            roots: vec![0],
            animations: Vec::new(),
            accessors: Vec::new(),
        })),
        ..Default::default()
    };
    sw.validate(s5_mesh.n_faces()).unwrap();
    let s5_skin_glb = d.join("s5_skinned.glb");
    save_glb_attrs(&s5_skin_glb, &s5_mesh, Some(&sw)).unwrap();
    let out_skin = d.join("out_skin");
    let os = run_cli(&[
        "run",
        recipe().to_str().unwrap(),
        s5_skin_glb.to_str().unwrap(),
        "-o",
        out_skin.to_str().unwrap(),
        "--attributes",
    ]);
    assert_eq!(os.status.code(), Some(0), "{}", String::from_utf8_lossy(&os.stderr));
    let js: Value = serde_json::from_slice(&os.stdout).unwrap();
    assert_eq!(js["skin"]["joints"], 2, "{js}");
    assert_eq!(js["watertight_check"]["watertight"], true, "{js}");
    let (reloaded_m, reloaded_w) = load_gltf_attrs(&out_skin.join("consolidated.glb")).unwrap();
    assert!(topo_summary(&reloaded_m).watertight);
    assert_eq!(reloaded_w.skin.len(), 3 * reloaded_m.n_faces());

    // 4. No second, disagreeing definition of watertight: an inside-out closed sphere has 0 boundary and 0 non-manifold
    // edges, yet negative signed volume (`watertight::topo_summary == false`). `skin.outer` leaves it untouched (its step
    // detail says false, WT1's definition); `clean.t210` fixes the orientation (keep_closed: input false -> output true);
    // the run-level record is WT1's check of the written file and agrees with the last step.
    let mut inv = icosphere(1.0, 2);
    for t in &mut inv.triangles {
        t.swap(1, 2);
    }
    assert!(!topo_summary(&inv).watertight);
    let inv_p = d.join("inverted.obj");
    io::save(&inv_p, &inv).unwrap();
    let out_inv = d.join("out_inv");
    let oi = run_cli(&["run", recipe().to_str().unwrap(), inv_p.to_str().unwrap(), "-o", out_inv.to_str().unwrap()]);
    assert_eq!(oi.status.code(), Some(0), "{}", String::from_utf8_lossy(&oi.stderr));
    let ji: Value = serde_json::from_slice(&oi.stdout).unwrap();
    assert_eq!(ji["watertight_check"]["input_watertight"], false, "{ji}");
    assert_eq!(ji["watertight_check"]["watertight"], true, "{ji}");
    assert_eq!(ji["watertight_check"]["opened"], false, "{ji}");
    assert_eq!(ji["steps"][1]["report"]["detail"]["watertight_in"], false, "{ji}");
    assert_eq!(ji["steps"][1]["report"]["detail"]["watertight_out"], false, "{ji}");
    assert_eq!(ji["steps"][2]["report"]["detail"]["keep_closed"]["input_watertight"], false, "{ji}");
    assert_eq!(ji["steps"][2]["report"]["detail"]["keep_closed"]["output_watertight"], true, "{ji}");

    // 5. Closed input turned open after `weld.components` + `skin.outer` exits 3 (and 0 with `--allow-open`).
    let mut box_big = cube();
    for p in &mut box_big.positions {
        for x in p {
            *x *= 4.0;
        }
    }
    let mut sunk = icosphere(0.6, 3);
    for p in &mut sunk.positions {
        p[0] += 2.0;
    }
    let nb = box_big.positions.len() as u32;
    let mut cpos = box_big.positions;
    cpos.extend_from_slice(&sunk.positions);
    let mut ctris = box_big.triangles;
    ctris.extend(sunk.triangles.iter().map(|t| [t[0] + nb, t[1] + nb, t[2] + nb]));
    let closed_sunk = TriMesh::new(cpos, ctris);
    assert!(topo_summary(&closed_sunk).watertight);
    let sunk_p = d.join("closed_sunk.obj");
    io::save(&sunk_p, &closed_sunk).unwrap();
    let rec_open = d.join("open_after_new_mods.json");
    std::fs::write(
        &rec_open,
        r#"{"recipe":1,"id":"i12-open-check","load":{"weld":{"mode":"raw"}},"steps":[
            {"do":"run","id":"zip","module":"weld.components"},
            {"do":"run","id":"skin","module":"skin.outer","params":{"cut":false,"drop_buried":false}},
            {"do":"run","id":"vis","module":"analysis.visibility"},
            {"do":"run","id":"drop","module":"topo.drop_hidden","inputs":{"vis":"vis"}},
            {"do":"save","path":"out.glb"}
        ]}"#,
    )
    .unwrap();
    let o3 = run_cli(&["run", rec_open.to_str().unwrap(), sunk_p.to_str().unwrap(), "-o", d.join("o_rc3").to_str().unwrap()]);
    assert_eq!(o3.status.code(), Some(3), "{}", String::from_utf8_lossy(&o3.stderr));
    let j3: Value = serde_json::from_slice(&o3.stdout).unwrap();
    assert_eq!(j3["watertight_check"]["opened"], true, "{j3}");
    let o0 = run_cli(&[
        "run",
        rec_open.to_str().unwrap(),
        sunk_p.to_str().unwrap(),
        "-o",
        d.join("o_allow").to_str().unwrap(),
        "--allow-open",
    ]);
    assert_eq!(o0.status.code(), Some(0), "{}", String::from_utf8_lossy(&o0.stderr));
}

/// FYM-I12 (synthetic, always-run in the gate): open hemisphere cap run through `generated_consolidate.json` exits 0
/// with `watertight_check.input_watertight == false` and `opened == false`.
#[test]
fn i12_consolidate_synthetic_hat_open_input_exits_0_with_input_watertight_false() {
    let d = test_dir("i12_syn_hat");
    let full = icosphere(1.0, 3);
    let hemi_tris: Vec<[u32; 3]> = full
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            let cz = (full.positions[t[0] as usize][2] + full.positions[t[1] as usize][2] + full.positions[t[2] as usize][2]) / 3.0;
            cz >= 0.0
        })
        .collect();
    let mut hemi = TriMesh::new(full.positions.clone(), hemi_tris);
    hemi.remove_unreferenced();
    assert!(!topo_summary(&hemi).watertight);
    let syn_hat = d.join("syn_hat.obj");
    io::save(&syn_hat, &hemi).unwrap();
    for (tag, extra) in [("plain", &[][..]), ("attrs", &["--attributes"][..])] {
        let out = d.join(format!("syn_{tag}"));
        let recipe_path = recipe();
        let mut args = vec!["run", recipe_path.to_str().unwrap(), syn_hat.to_str().unwrap(), "-o", out.to_str().unwrap()];
        args.extend_from_slice(extra);
        let o = run_cli(&args);
        assert_eq!(o.status.code(), Some(0), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
        let j: Value = serde_json::from_slice(&o.stdout).unwrap();
        let wt = &j["watertight_check"];
        assert_eq!(wt["input_watertight"], false, "{tag}: {wt}");
        assert_eq!(wt["opened"], false, "{tag}: {wt}");
    }
}

/// FYM-I12 (external bench asset, nightly): `arena-trellis2-baseball-hat` run through `generated_consolidate.json`
/// exits 0 with `watertight_check.input_watertight == false`, `watertight == true`, and `opened == false`. FYM-FIX294:
/// the public hat, left open with 837 boundary edges before the recipe's `seal_zip`, now ends closed.
#[test]
#[ignore = "needs external bench cache (arena-trellis2-baseball-hat); synthetic hemisphere runs in the gate (~33s saved)"]
fn i12_consolidate_trellis2_hat_open_input_exits_0_with_input_watertight_false() {
    let d = test_dir("i12_hat");
    let bench_dir = std::env::var("FYM_BENCH_DIR")
        .ok()
        .or_else(|| std::env::var("HOME").ok().map(|h| format!("{h}/.cache/fymesher-bench")))
        .expect("FYM_BENCH_DIR or HOME must be set for external bench cache test");
    let dir = Path::new(&bench_dir).join("raw/arena-trellis2-baseball-hat");
    let hat_glb = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("external bench dir {} unavailable: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("glb"))
        .unwrap_or_else(|| panic!("no .glb found in {}", dir.display()));
    // Raw file requires `EXT_texture_webp`; strip geometry via `load_gltf_attrs` -> `io::save_glb` for plain `run`.
    let (raw_hat, _) = load_gltf_attrs(&hat_glb).unwrap();
    assert!(!topo_summary(&raw_hat).watertight);
    let geo_hat = d.join("trellis2_hat_geo.glb");
    io::save_glb(&geo_hat, &raw_hat).unwrap();

    let out_hat = d.join("out_hat_plain");
    let oh = run_cli(&["run", recipe().to_str().unwrap(), geo_hat.to_str().unwrap(), "-o", out_hat.to_str().unwrap()]);
    assert_eq!(oh.status.code(), Some(0), "{}", String::from_utf8_lossy(&oh.stderr));
    let jh: Value = serde_json::from_slice(&oh.stdout).unwrap();
    let wth = &jh["watertight_check"];
    assert_eq!(wth["input_watertight"], false, "{wth}");
    assert_eq!(wth["watertight"], true, "{wth}");
    assert_eq!(wth["opened"], false, "{wth}");
    assert_eq!(wth["boundary_edges"].as_u64(), Some(0), "{wth}");
    assert_eq!(jh["steps"][2]["report"]["detail"]["keep_closed"]["input_watertight"], false, "{jh}");
    assert_eq!(jh["steps"][2]["report"]["detail"]["keep_closed"]["output_watertight"], true, "{jh}");
}
