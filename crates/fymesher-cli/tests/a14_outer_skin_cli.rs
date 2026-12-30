//! FYM-A14: `recipes/attrs/game_outer_skin_attrs.json` under `--attributes`: the A13 reproducer (a body with closed
//! studs that cross its surface, glued at one body edge each) after `cut_sheets` + the hidden cull is cut into ONE outer
//! skin by `skin.outer` (keep_vertex_ids): the studs are merged into the body (not dropped), UVs per corner carried,
//! the written mesh closed, the intersection curves reported as new seams, and `skin.diagnose_floor` shows the sheets /
//! sheet floor before and after the skin.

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
    let d = std::env::temp_dir().join(format!("fym_a14_{tag}_{}_{t}", std::process::id()));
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
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/attrs/game_outer_skin_attrs.json")
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = dot(a, a).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// The body (icosphere `subdiv`, planar UV charts) and `studs` crossing tetrahedra on body edges that share no vertex
/// (same construction as scripts/attrs/a13_glued_sheets.py, edge studs only).
fn glued(subdiv: u32, studs: usize) -> (TriMesh, WedgeAttrs) {
    let sp = icosphere(1.0, subdiv);
    let mut p = sp.positions.clone();
    let mut t = sp.triangles.clone();
    let mut uv0: Vec<[f32; 2]> = Vec::new();
    for f in &sp.triangles {
        let c: [f64; 3] = [0, 1, 2].map(|k| f.iter().map(|&v| sp.positions[v as usize][k]).sum::<f64>());
        let ax = (0..3).max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs())).unwrap();
        let oth: Vec<usize> = (0..3).filter(|&i| i != ax).collect();
        let cell = ax * 2 + usize::from(c[ax] < 0.0);
        let (cu, cv) = ((cell % 3) as f64, (cell / 3) as f64);
        for &v in f {
            let q = sp.positions[v as usize];
            uv0.push([(0.3 * cu + 0.135 * (q[oth[0]] + 1.0)) as f32, (0.5 * cv + 0.225 * (q[oth[1]] + 1.0)) as f32]);
        }
    }
    let mut edges: Vec<(u32, u32)> =
        sp.triangles.iter().flat_map(|f| (0..3).map(move |k| (f[k].min(f[(k + 1) % 3]), f[k].max(f[(k + 1) % 3])))).collect();
    edges.sort_unstable();
    edges.dedup();
    let mut used = vec![false; p.len()];
    let mut made = 0;
    for (a, b) in edges {
        if made >= studs {
            break;
        }
        if used[a as usize] || used[b as usize] {
            continue;
        }
        let (pa, pb) = (p[a as usize], p[b as usize]);
        let m = [(pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0, (pa[2] + pb[2]) / 2.0];
        let n = unit(m);
        let l = dot(sub(pb, pa), sub(pb, pa)).sqrt();
        let tg = unit(cross(n, sub(pb, pa)));
        let at = |s: f64| [m[0] + s * l * n[0] + 0.3 * l * tg[0], m[1] + s * l * n[1] + 0.3 * l * tg[1], m[2] + s * l * n[2] + 0.3 * l * tg[2]];
        p.push(at(0.6));
        p.push(at(-0.6));
        let ids = [a, b, (p.len() - 2) as u32, (p.len() - 1) as u32];
        let c: [f64; 3] = [0, 1, 2].map(|k| ids.iter().map(|&i| p[i as usize][k]).sum::<f64>() / 4.0);
        for f in [[ids[0], ids[1], ids[2]], [ids[0], ids[3], ids[1]], [ids[1], ids[3], ids[2]], [ids[0], ids[2], ids[3]]] {
            let nn = cross(sub(p[f[1] as usize], p[f[0] as usize]), sub(p[f[2] as usize], p[f[0] as usize]));
            let f = if dot(nn, sub(p[f[0] as usize], c)) >= 0.0 { f } else { [f[0], f[2], f[1]] };
            t.push(f);
            let (u0, v0) = (0.905 + 0.09 * ((made as f64 * 0.618) % 1.0), (made as f64 * 0.0137) % 0.98);
            for &v in &f {
                let j = ids.iter().position(|&x| x == v).unwrap();
                uv0.push([(u0 + 0.004 * (j % 2) as f64) as f32, (v0 + 0.004 * (j / 2) as f64) as f32]);
            }
        }
        used[a as usize] = true;
        used[b as usize] = true;
        made += 1;
    }
    (TriMesh::new(p, t), WedgeAttrs { uv0, ..Default::default() })
}

fn run(inp: &Path, out: &Path, budget: usize, extra: &[&str]) -> Output {
    let mut c = Command::new(bin());
    c.args(["run", s(&recipe_path()), s(inp), "-o", s(out), "--attributes", "--set", &format!("budget.tris={budget}")]);
    for e in extra {
        c.args(["--set", e]);
    }
    c.output().unwrap()
}

#[test]
fn a14_outer_skin_recipe_merges_crossing_studs_with_uvs_carried() {
    let d = test_dir("skin");
    let (m, w) = glued(3, 40);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let budget = 600;
    let out = d.join("o1");
    let o = run(&inp, &out, budget, &["skin.diagnose_floor=true"]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    let sk = &j["skin_outer"][0];
    assert!(sk["merged"].as_u64().unwrap() >= 30, "studs merged into the body: {sk}");
    assert_eq!(sk["watertight_out"], true, "{sk}");
    let at = &sk["attributes"];
    assert!(at["input_faces_dropped"].as_u64().unwrap() > 0, "{at}");
    assert!(at["area_dropped_share"].as_f64().unwrap() > 0.0, "{at}");
    assert!(at["uv_area_freed"].as_f64().unwrap() > 0.0, "{at}");
    assert!(at["new_seam_edges"].as_u64().unwrap() > 0, "{at}");
    assert_eq!(at["open_components_kept"], 0, "{at}");
    // A13's floor statistics: the studs are no longer sheets of their own
    let (fi, fo) = (&sk["floor_in"], &sk["floor_out"]);
    assert!(fo["sheets"].as_u64().unwrap() < fi["sheets"].as_u64().unwrap(), "{fi} -> {fo}");
    assert!(fo["sheet_floor_faces"].as_u64().unwrap() < fi["sheet_floor_faces"].as_u64().unwrap(), "{fi} -> {fo}");
    // the stage list has the skin between the hidden cull and the crumbs
    let mods: Vec<&str> = j["stages"].as_array().unwrap().iter().filter_map(|x| x["module"].as_str()).collect();
    let pos = |name: &str| mods.iter().position(|&x| x == name).unwrap_or(usize::MAX);
    assert!(pos("cull.hidden_components") < pos("skin.outer") && pos("skin.outer") < pos("cull.crumbs"), "{mods:?}");
    let faces = j["faces"].as_u64().unwrap() as usize;
    assert!(faces <= budget, "budget {budget}: {faces}\n{j}");
    let mp = j["multipart"].as_array().unwrap();
    let dec = mp.iter().find(|x| x["module"] == "decimate.qem_multipart").unwrap();
    assert_eq!(dec["attributes"]["uv_flips_out"], 0, "{j}");
    // closed output, UVs on every corner
    let (om, ow) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(ow.uv0.len(), 3 * om.n_faces());
    let mut wm = om.clone();
    wm.weld(0.0);
    let t = topo_summary(&wm);
    assert_eq!(t.boundary_edges, 0, "{t:?}");
}

#[test]
fn a14_without_keep_vertex_ids_the_cut_sheets_are_welded_back() {
    // the module default (exact position weld) glues the cut studs back to the body: nothing is a solid, nothing merges
    let d = test_dir("weld");
    let (m, w) = glued(3, 20);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let o = run(&inp, &d.join("o"), 400, &["skin.keep_vertex_ids=false"]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    assert_eq!(j["skin_outer"][0]["merged"], 0, "{}", j["skin_outer"][0]);
    assert!(j["skin_outer"][0].get("floor_in").is_none(), "diagnose_floor is opt-in");
}

#[test]
fn a14_diagnose_floor_must_be_a_bool() {
    let d = test_dir("bad");
    let (m, w) = glued(2, 4);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let o = run(&inp, &d.join("o"), 100, &["skin.diagnose_floor=3"]);
    assert_ne!(o.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&o.stderr).contains("diagnose_floor"), "{}", String::from_utf8_lossy(&o.stderr));
}
