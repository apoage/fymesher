//! FYM-GM4: the generated-mesh consolidation recipe (recipes/gallery/generated_consolidate.json, opt-in) ends CLOSED
//! and in ONE component on a small synthetic that carries the three opening causes measured on the owner's hi-res
//! reference: an OPEN skin whose rim loop sits on a fold (a spike through the cut, FYM-C1's `near_fold` class), an
//! INVERTED closed component (a tiny inside-out sphere) and a NON-MANIFOLD fan (a fin on a body edge). The recipe as it
//! was before FYM-GM4 (kept here verbatim) leaves this fixture open: that is the red half. FYM-GM4b: the fixture is
//! run as the loaders hand it on ([`fixture_as_loaded`]); the same pair on the CLI path:
//! `crates/fymesher-cli/tests/gm4_recipe_closed_cli.rs`.

use fymesher_core::asset::Asset;
use fymesher_core::primitives::icosphere;
use fymesher_core::registry::Registry;
use fymesher_core::router::exec::{execute, ExecOpts};
use fymesher_core::router::plan_recipe;
use fymesher_core::router::recipe::Recipe;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;

/// The consolidation recipe on main before FYM-GM4 (steps only; no save).
const BEFORE: &str = r#"{"recipe": 1, "id": "generated-consolidate-before-gm4", "load": {"weld": {"mode": "raw"}},
  "steps": [
    {"do": "run", "id": "zip", "module": "weld.components"},
    {"do": "run", "id": "skin", "module": "skin.outer"},
    {"do": "run", "id": "clean", "module": "clean.t210", "params": {"inner_parts": "drop", "keep_closed": true}},
    {"do": "run", "id": "self_shell", "module": "skin.self_shell"}
  ]}"#;

/// The gallery recipe as committed, without its save steps (the test writes nothing).
fn gallery(name: &str) -> Recipe {
    serde_json::from_value(gallery_json(name)).unwrap()
}

fn gallery_json(name: &str) -> serde_json::Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/gallery").join(name);
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    v["steps"].as_array_mut().unwrap().retain(|s| s["do"] != "save");
    v
}

/// Icosphere (r 1, 4 subdivisions) with its cap (face centroid z > 0.6) cut off; the highest vertex not on the cut
/// pulled to (0, 0, 0.65), so its fan stands up through the hole (the fill of the rim loop is pierced by its own
/// neighbourhood); a tiny inside-out sphere (r 0.025) beside it; a fin triangle on the body edge nearest the equator
/// at +x (three faces on that edge).
fn fixture() -> TriMesh {
    let s = icosphere(1.0, 4);
    let cz = |t: &[u32; 3]| (s.positions[t[0] as usize][2] + s.positions[t[1] as usize][2] + s.positions[t[2] as usize][2]) / 3.0;
    let (kept, cut): (Vec<[u32; 3]>, Vec<[u32; 3]>) = s.triangles.iter().copied().partition(|t| cz(t) <= 0.6);
    let on_cut: std::collections::HashSet<u32> = cut.iter().flatten().copied().collect();
    let used: std::collections::HashSet<u32> = kept.iter().flatten().copied().collect();
    let top = *used
        .iter()
        .filter(|v| !on_cut.contains(*v))
        .max_by(|a, b| s.positions[**a as usize][2].total_cmp(&s.positions[**b as usize][2]).then(b.cmp(a)))
        .unwrap();
    let mut pos = s.positions.clone();
    pos[top as usize] = [0.0, 0.0, 0.65];
    let mut tris = kept.clone();
    // fin on the kept edge with the smallest |z mid| - 0.001 x (x mid), first found in face order on a tie
    let mut best: Option<(f64, u32, u32)> = None;
    for t in &kept {
        for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (px, py) = (pos[x as usize], pos[y as usize]);
            let key = (px[2] + py[2]).abs() - 0.001 * (px[0] + py[0]);
            if best.is_none_or(|b| key < b.0) {
                best = Some((key, x, y));
            }
        }
    }
    // the tiny inside-out sphere (appended before the fin vertex, as the fixture script that measured it)
    let small = icosphere(1.0, 2);
    let off = pos.len() as u32;
    pos.extend(small.positions.iter().map(|p| [p[0] * 0.025 + 2.0, p[1] * 0.025, p[2] * 0.025]));
    tris.extend(small.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
    let (_, x, y) = best.unwrap();
    let (px, py) = (pos[x as usize], pos[y as usize]);
    pos.push([(px[0] + py[0]) / 2.0 * 1.03, (px[1] + py[1]) / 2.0 * 1.03, (px[2] + py[2]) / 2.0]);
    tris.push([y, x, (pos.len() - 1) as u32]);
    // the cut cap's vertices stay (unreferenced) here; every loader drops them ([`fixture_as_loaded`])
    TriMesh::new(pos, tris)
}

fn run(r: &Recipe, m: &TriMesh) -> TriMesh {
    let reg = Registry::builtin();
    let plan = plan_recipe(r, &reg).unwrap();
    let mut a = Asset::from_mesh(m.clone(), plan.load.provenance);
    let out = std::env::temp_dir().join(format!("fym_gm4_recipe_{}", std::process::id()));
    execute(&plan, &mut a, &reg, ExecOpts { out_dir: Some(&out), write_run_json: false, candidate: None, design: None, explain: false })
        .unwrap();
    let _ = std::fs::remove_dir_all(&out);
    a.tri().unwrap().clone()
}

#[test]
fn gm4_fixture_carries_the_three_opening_causes() {
    let s = topo_summary(&fixture());
    assert!(s.boundary_edges > 0, "open skin: {s:?}");
    assert!(s.nonmanifold_edges >= 1, "non-manifold fan: {s:?}");
    assert!(s.nonpositive_volume_components >= 1, "inverted component: {s:?}");
}

/// The fixture as the CLI a user runs hands it on: written as OBJ and read back by `io::load`, which drops the cut cap's
/// 473 unreferenced vertices AND renumbers the rest in first-use order. FYM-GM4b, FYM-GM4's open question 4: the
/// renumbering decides it. The pre-GM4 recipe closes the in-memory fixture and the same mesh compacted in its own vertex
/// order (2 components, watertight), but ends the loaded one with open edges (7 on the CLI): the steps' results depend
/// on the vertex numbering (tie-breaks), not only on the geometry. FYM-GM4's in-process test was not red for that reason.
fn fixture_as_loaded() -> TriMesh {
    let d = std::env::temp_dir().join(format!("fym_gm4b_obj_{}_{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join("fixture.obj");
    fymesher_core::io::save(&p, &fixture()).unwrap();
    let l = fymesher_core::io::load(&p).unwrap();
    let _ = std::fs::remove_dir_all(&d);
    l
}

#[test]
fn gm4b_obj_round_trip_drops_and_renumbers_the_vertices() {
    let m = fixture();
    let l = fixture_as_loaded();
    let mut c = m.clone();
    c.remove_unreferenced();
    assert_eq!(l.n_faces(), m.n_faces());
    assert_eq!(l.n_verts(), c.n_verts());
    assert!(l.n_verts() < m.n_verts());
    // the same referenced positions (bit-exact), in another order
    let key = |q: &[f64; 3]| q.map(f64::to_bits);
    let mut a: Vec<_> = l.positions.iter().map(key).collect();
    let mut b: Vec<_> = c.positions.iter().map(key).collect();
    assert_ne!(a, b, "io::load renumbers in first-use order");
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    // in-process, the order-preserving compaction still closes on the pre-GM4 recipe (the numbering decides)
    let before: Recipe = serde_json::from_str(BEFORE).unwrap();
    assert!(topo_summary(&run(&before, &c)).watertight);
}

/// Red on main's recipe (kept verbatim above), green on the gallery recipe: the mesh a user's `fymesher run` sees.
#[test]
fn gm4_consolidation_recipe_ends_closed() {
    let m = fixture_as_loaded();
    let before: Recipe = serde_json::from_str(BEFORE).unwrap();
    let b = topo_summary(&run(&before, &m));
    assert!(!b.watertight && b.boundary_edges > 0, "the pre-GM4 recipe leaves this fixture open: {b:?}");
    let s = topo_summary(&run(&gallery("generated_consolidate.json"), &m));
    assert!(s.watertight, "{s:?}");
    assert_eq!((s.boundary_edges, s.nonmanifold_edges), (0, 0), "{s:?}");
}

/// The same mesh with its vertices renumbered by a fixed pseudo-random permutation (positions and face order unchanged).
fn renumbered(m: &TriMesh, seed: u64) -> TriMesh {
    let n = m.n_verts();
    let mut x = seed;
    let mut keys: Vec<(u64, usize)> = (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x, i)
        })
        .collect();
    keys.sort_unstable();
    let mut new_of_old = vec![0u32; n];
    for (new, &(_, old)) in keys.iter().enumerate() {
        new_of_old[old] = new as u32;
    }
    let mut pos = vec![[0.0; 3]; n];
    for (old, p) in m.positions.iter().enumerate() {
        pos[new_of_old[old] as usize] = *p;
    }
    let tris = m.triangles.iter().map(|t| t.map(|v| new_of_old[v as usize])).collect();
    TriMesh::new(pos, tris)
}

/// The surface as a sorted list of faces, each its three corner positions (bit patterns) starting at the smallest
/// corner (the orientation kept): equal for two meshes with the same faces whatever their numbering.
fn canonical(m: &TriMesh) -> Vec<[[u64; 3]; 3]> {
    let mut v: Vec<[[u64; 3]; 3]> = m
        .triangles
        .iter()
        .map(|t| {
            let mut c = t.map(|i| m.positions[i as usize].map(f64::to_bits));
            let k = (0..3).min_by_key(|&k| c[k]).unwrap();
            c.rotate_left(k);
            c
        })
        .collect();
    v.sort_unstable();
    v
}

/// FYM-GM4c (FYM-GM4b open question 1): the gallery recipe gives the same surface for the same geometry whatever the
/// vertex numbering (clean.t210 `order_free`); red half: without `order_free` a renumbering changes the result (the
/// seal's loop start and the orientation repair's edge order follow the vertex ids).
#[test]
fn gm4c_consolidation_does_not_depend_on_the_vertex_numbering() {
    let m = fixture_as_loaded();
    let seeds = [0x9e37_79b9_7f4a_7c15u64, 0x2545_f491_4f6c_dd1d];
    let g = gallery("generated_consolidate.json");
    let base = canonical(&run(&g, &m));
    for seed in seeds {
        assert!(canonical(&run(&g, &renumbered(&m, seed))) == base, "renumbering {seed:x} changed the result");
    }
    let mut v = gallery_json("generated_consolidate.json");
    for s in v["steps"].as_array_mut().unwrap() {
        if s["module"] == "clean.t210" {
            s["params"].as_object_mut().unwrap().remove("order_free");
        }
    }
    let off: Recipe = serde_json::from_value(v).unwrap();
    let b0 = canonical(&run(&off, &m));
    assert!(
        seeds.iter().any(|&seed| canonical(&run(&off, &renumbered(&m, seed))) != b0),
        "without order_free the numbering was expected to change the result on this fixture"
    );
}
