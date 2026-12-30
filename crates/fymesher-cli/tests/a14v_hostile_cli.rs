//! FYM-A14v: CLI-level validation for the attribute stack:
//! - Watertight rule (`closed in -> closed out, or exit 3`, `--allow-open` -> exit 0);
//! - Hostile CLI inputs (empty OBJ, NaN coordinates, stale `vis` across `skin.outer`, `decimate.qem_multipart` refusal
//!   of `attributes.diagnose_floor`) returning typed exit 2 without panic.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_a14v_cli_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn json_of(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout is not JSON ({e}): {}\nstderr: {}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        )
    })
}

/// Two overlapping closed icospheres (`r = 1.0` at origin and `r = 0.8` shifted by `+0.5` along X):
/// input is watertight (2 closed outward manifold components), and half of the smaller sphere's triangles are
/// completely buried inside the larger sphere so an unsealed clean drops them and opens the mesh.
fn crossing_spheres() -> (TriMesh, WedgeAttrs) {
    let a = icosphere(1.0, 2);
    let b = icosphere(0.8, 2);
    let mut pos = a.positions.clone();
    let mut tris = a.triangles.clone();
    let o = pos.len() as u32;
    for p in &b.positions {
        pos.push([p[0] + 0.5, p[1], p[2]]);
    }
    tris.extend(b.triangles.iter().map(|t| [t[0] + o, t[1] + o, t[2] + o]));
    let m = TriMesh::new(pos, tris);
    assert!(topo_summary(&m).watertight);
    let uv0: Vec<[f32; 2]> = (0..m.n_faces())
        .flat_map(|f| {
            let b = ((f % 100) as f32) * 0.005;
            let v = ((f / 100) as f32) * 0.05;
            [[b, v], [b + 0.004, v], [b, v + 0.03]]
        })
        .collect();
    (m, WedgeAttrs { uv0, ..Default::default() })
}

#[test]
fn a14v_cli_watertight_rule_exit_3_on_opened_closed_input_and_skin_keeps_closed() {
    let d = test_dir("wt");
    let (m, w) = crossing_spheres();
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();

    // 1. A recipe that drops hidden inner triangles without sealing (`seal: false`) opens the closed crossing input -> exit 3!
    let open_rec = d.join("unsealed.json");
    std::fs::write(
        &open_rec,
        r#"{"recipe":1,"id":"unsealed","load":{"weld":{"mode":"raw"}},"steps":[
 {"do":"run","id":"clean","module":"clean.t210","params":{"seal":false,"repair_k3":false,"repair_partner":false,"repair_patches":false,"strip":false,"strip_after_seal":false,"passes":1}},
 {"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let o3 = Command::new(bin())
        .args(["run", s(&open_rec), s(&inp), "-o", s(&d.join("out_rc3")), "--attributes"])
        .output()
        .unwrap();
    assert_eq!(o3.status.code(), Some(3), "closed in -> open out must exit 3: {}", String::from_utf8_lossy(&o3.stderr));
    let j3 = json_of(&o3);
    assert_eq!(j3["watertight_check"]["input_watertight"], true);
    assert_eq!(j3["watertight_check"]["opened"], true);

    // 2. With `--allow-open`, exit 0 while still labelling `opened: true`.
    let o_allow = Command::new(bin())
        .args(["run", s(&open_rec), s(&inp), "-o", s(&d.join("out_allow")), "--attributes", "--allow-open"])
        .output()
        .unwrap();
    assert_eq!(o_allow.status.code(), Some(0), "{}", String::from_utf8_lossy(&o_allow.stderr));
    assert_eq!(json_of(&o_allow)["watertight_check"]["opened"], true);

    // 3. `skin.outer` under `--attributes` merges the same crossing closed cubes into ONE closed watertight skin -> exit 0!
    let skin_rec = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/attrs/game_outer_skin_attrs.json");
    let o_skin = Command::new(bin())
        .args(["run", s(&skin_rec), s(&inp), "-o", s(&d.join("out_skin")), "--attributes", "--set", "budget.tris=200"])
        .output()
        .unwrap();
    assert_eq!(o_skin.status.code(), Some(0), "{}", String::from_utf8_lossy(&o_skin.stderr));
    let j_skin = json_of(&o_skin);
    assert_eq!(j_skin["watertight_check"]["watertight"], true, "{j_skin}");
    assert_eq!(j_skin["watertight_check"]["opened"], false, "{j_skin}");
    assert_eq!(j_skin["skin_outer"][0]["merged"], 1, "{j_skin}");
}

#[test]
fn a14v_cli_hostile_empty_nan_stale_vis_and_diagnose_floor_refusals() {
    let d = test_dir("hostile");
    let skin_rec = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/attrs/game_outer_skin_attrs.json");

    // 1. Empty OBJ -> exit 2, single-line typed error.
    let empty_obj = d.join("empty.obj");
    std::fs::write(&empty_obj, "# empty mesh\n").unwrap();
    let oe = Command::new(bin())
        .args(["run", s(&skin_rec), s(&empty_obj), "-o", s(&d.join("oe")), "--attributes"])
        .output()
        .unwrap();
    assert_eq!(oe.status.code(), Some(2), "{}", String::from_utf8_lossy(&oe.stderr));

    // 2. NaN coordinate OBJ -> exit 2, single-line typed error.
    let nan_obj = d.join("nan.obj");
    std::fs::write(&nan_obj, "v NaN 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1\n").unwrap();
    let onan = Command::new(bin())
        .args(["run", s(&skin_rec), s(&nan_obj), "-o", s(&d.join("onan")), "--attributes"])
        .output()
        .unwrap();
    assert_eq!(onan.status.code(), Some(2), "{}", String::from_utf8_lossy(&onan.stderr));

    // 3. Stale `vis` across `skin.outer` -> exit 2 naming stale vis.
    let (m, w) = crossing_spheres();
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let stale_rec = d.join("stale.json");
    std::fs::write(
        &stale_rec,
        r#"{"recipe":1,"id":"stale","load":{"weld":{"mode":"raw"}},"steps":[
 {"do":"run","id":"vis","module":"analysis.visibility"},
 {"do":"run","id":"skin","module":"skin.outer"},
 {"do":"run","id":"crumbs","module":"cull.crumbs","params":{"target_faces":20},"inputs":{"vis":"vis"}},
 {"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let ost = Command::new(bin())
        .args(["run", s(&stale_rec), s(&inp), "-o", s(&d.join("ost")), "--attributes"])
        .output()
        .unwrap();
    assert_eq!(ost.status.code(), Some(2), "{}", String::from_utf8_lossy(&ost.stderr));
    assert!(String::from_utf8_lossy(&ost.stderr).contains("stale"), "{}", String::from_utf8_lossy(&ost.stderr));

    // 4. `attributes.diagnose_floor` on `decimate.qem_multipart` -> exit 2.
    let mp_rec = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/attrs/game_multipart_attrs.json");
    let odf = Command::new(bin())
        .args([
            "run",
            s(&mp_rec),
            s(&inp),
            "-o",
            s(&d.join("odf")),
            "--attributes",
            "--set",
            "decimate.attributes.diagnose_floor=true",
        ])
        .output()
        .unwrap();
    assert_eq!(odf.status.code(), Some(2), "{}", String::from_utf8_lossy(&odf.stderr));
    assert!(
        String::from_utf8_lossy(&odf.stderr).contains("diagnose_floor"),
        "{}",
        String::from_utf8_lossy(&odf.stderr)
    );
}
