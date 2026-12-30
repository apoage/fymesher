//! FYM-A13: one welded piece made of many closed sheets (a body with small closed studs that cross its surface, glued
//! at one body edge each: the A11 angle cut pairs faces of different sheets there and the edge stays non-manifold).
//! A12's recipe floors above the budget (every stud keeps >= 4 faces, the culls see one piece); with the opt-in
//! `clean.cut_sheets` the studs become parts, the crumb cull drops them and the budget is reached, closed and with 0
//! UV flips. `stall_guard.until_budget` reports the bound's trip instead of stopping.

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
    let d = std::env::temp_dir().join(format!("fym_a13_{tag}_{}_{t}", std::process::id()));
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
fn a13_sheets_glued_at_edges_floor_and_cut_sheets_reaches_the_budget() {
    let d = test_dir("sheets");
    let (m, w) = glued(3, 80);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let budget = 200;
    // A12's chain as it is: one piece of 81 sheets, 80 studs x >= 4 faces > budget
    let o0 = run(&inp, &d.join("a12"), budget, &[]);
    // FYM-BH1: the floor above the budget exits 4 (output written)
    assert_eq!(o0.status.code(), Some(4), "{}", String::from_utf8_lossy(&o0.stderr));
    let j0 = json_of(&o0);
    assert!(j0["faces"].as_u64().unwrap() as usize > budget, "the floor must show: {j0}");
    assert_eq!(j0["budget_missed"], true, "{j0}");
    assert!(j0["clean"][0].get("sheet_cut").is_none(), "off by default: {j0}");
    // with the sheet cut
    let out = d.join("a13");
    let o1 = run(&inp, &out, budget, &["clean.cut_sheets=true"]);
    assert_eq!(o1.status.code(), Some(0), "{}", String::from_utf8_lossy(&o1.stderr));
    let j1 = json_of(&o1);
    let faces = j1["faces"].as_u64().unwrap() as usize;
    assert!(faces <= budget, "budget {budget} not reached: {faces}\n{j1}");
    let sc = &j1["clean"][0]["sheet_cut"];
    assert_eq!(sc["edges_separated"], 80, "{j1}");
    assert_eq!(sc["nonmanifold_edges_after"], 0, "{j1}");
    assert_eq!(sc["components_after"], 81, "{j1}");
    let mp = j1["multipart"].as_array().unwrap();
    assert!(mp[1]["dropped"]["components_dropped"].as_u64().unwrap() >= 1, "crumbs took studs: {j1}");
    assert_eq!(mp[2]["attributes"]["uv_flips_out"], 0, "{j1}");
    // the written mesh is closed (position-welded: 0 open edges) and carries UVs on every corner
    let (om, ow) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(ow.uv0.len(), 3 * om.n_faces());
    let mut wm = om.clone();
    wm.weld(0.0);
    assert_eq!(topo_summary(&wm).boundary_edges, 0);
}

#[test]
fn a13_until_budget_reports_the_error_bound_and_goes_on() {
    // the single-mesh recipe on the same input: with the default bound vs `until_budget` (never more faces, and the
    // trip is in the report when the bound fired)
    let d = test_dir("until");
    let (m, w) = glued(3, 0);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    let rec = d.join("single.json");
    let mk = |sg: &str| {
        format!(
            r#"{{"recipe":1,"id":"single","load":{{"weld":{{"mode":"raw"}}}},"steps":[
 {{"do":"run","id":"clean","module":"clean.t210","params":{{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"repair_k3":false,"repair_partner":false,"repair_patches":false,"fix_nonmanifold":false,"fix_orientation":false,"seal":false,"passes":1}}}},
 {{"do":"run","id":"dec","module":"decimate.qem","params":{{"target_faces":12,"stall_guard":{sg},"attributes":{{"seam_mode":"locked"}}}}}},
 {{"do":"save","id":"o","path":"out.glb"}}]}}"#
        )
    };
    let go = |sg: &str, tag: &str| {
        std::fs::write(&rec, mk(sg)).unwrap();
        let o = Command::new(bin()).args(["run", s(&rec), s(&inp), "-o", s(&d.join(tag)), "--attributes"]).output().unwrap();
        // FYM-BH1: written; exit 4 exactly when the output is above the budget x 1.1 (the report says so)
        let over = json_of(&o)["budget_missed"] == true;
        assert_eq!(o.status.code(), Some(if over { 4 } else { 0 }), "{}", String::from_utf8_lossy(&o.stderr));
        (json_of(&o), String::from_utf8_lossy(&o.stderr).to_string())
    };
    let (j0, _) = go("true", "g");
    let (j1, e1) = go(r#"{"until_budget":true}"#, "u");
    let (j2, _) = go("false", "n");
    let (f0, f1, f2) = (j0["faces"].as_u64().unwrap(), j1["faces"].as_u64().unwrap(), j2["faces"].as_u64().unwrap());
    assert!(f1 <= f0, "until_budget never stops earlier: {f1} vs {f0}");
    assert_eq!(f1, f2, "until_budget = the unguarded run");
    if j0["decimate"][0]["stopped"] == "error_bound" {
        let x = &j1["decimate"][0]["error_bound_passed"];
        assert_eq!(x["faces"].as_u64(), Some(f0), "{j1}");
        assert!(e1.contains("error bound passed"), "{e1}");
    } else {
        assert!(j1["decimate"][0].get("error_bound_passed").is_none(), "{j1}");
    }
}
