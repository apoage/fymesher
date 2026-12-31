//! `close: outer` should close repairable loops but not retain a pierced cap. One fixture per refused-loop class of the census
//! (`CloseStats::census`): a loop whose fill a separate part pierces far from it (`through_body`), a loop whose rim
//! crosses another layer (`crossing_layer`), and a loop whose fill its own neighbourhood pierces (`near_fold`, closed
//! by the MeshFix erosion without a pierced fill). Without the param every fixture stays open (`big_pierced`).

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::clean::{clean, CleanParams, CleanReport};
use fymesher_core::module::Module;
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use serde_json::json;

fn append(a: &mut TriMesh, b: &TriMesh) {
    let off = a.n_verts() as u32;
    a.positions.extend_from_slice(&b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

fn scaled_xyz(m: &TriMesh, s: [f64; 3], off: [f64; 3]) -> TriMesh {
    TriMesh::new(
        m.positions.iter().map(|p| [p[0] * s[0] + off[0], p[1] * s[1] + off[1], p[2] * s[2] + off[2]]).collect(),
        m.triangles.clone(),
    )
}

/// Unit cube without its top face (a 4-edge hole at z = 0.5).
fn open_top_cube() -> TriMesh {
    let mut c = cube();
    c.triangles.retain(|t| !(t[0] == 4 && (t[1] == 5 || t[1] == 6)));
    c
}

/// Class `through_body`: a separate closed pillar goes through the hole (and the cube's floor), off-centre so no edge
/// meets the fill's diagonal exactly.
fn pillar_fixture() -> TriMesh {
    let mut m = open_top_cube();
    append(&mut m, &scaled_xyz(&cube(), [0.1, 0.1, 1.6], [0.013, 0.021, 0.0]));
    m
}

/// Class `crossing_layer`: a closed slab crosses the cube's two side walls right under the rim and the hole's fill.
fn slab_fixture() -> TriMesh {
    let mut m = open_top_cube();
    append(&mut m, &scaled_xyz(&cube(), [0.4, 1.6, 0.6], [0.013, 0.0, 0.5]));
    m
}

/// Class `near_fold`: an icosphere with its cap (face centroid z > 0.75) cut off; the highest vertex left that is not
/// on the hole's loop is pulled to (0, 0, 0.8), so its fan of faces stands up through the hole.
fn spike_fixture() -> TriMesh {
    let s = icosphere(1.0, 3);
    let cz = |t: &[u32; 3]| (s.positions[t[0] as usize][2] + s.positions[t[1] as usize][2] + s.positions[t[2] as usize][2]) / 3.0;
    let (kept, cut): (Vec<[u32; 3]>, Vec<[u32; 3]>) = s.triangles.iter().copied().partition(|t| cz(t) <= 0.75);
    let on_cut: std::collections::HashSet<u32> = cut.iter().flatten().copied().collect();
    let used: std::collections::HashSet<u32> = kept.iter().flatten().copied().collect();
    let v = *used
        .iter()
        .filter(|v| !on_cut.contains(*v))
        .max_by(|a, b| s.positions[**a as usize][2].total_cmp(&s.positions[**b as usize][2]).then(a.cmp(b)))
        .unwrap();
    let mut m = TriMesh::new(s.positions.clone(), kept);
    m.positions[v as usize] = [0.0, 0.0, 0.8];
    m.remove_unreferenced();
    m
}

/// Every face kept (no visibility drop), one pass, every loop on the big-loop path (pierce test on).
fn base() -> CleanParams {
    CleanParams { min_escapes: 0, strip: false, strip_after_seal: false, seal_max_edges: 3, passes: 1, ..Default::default() }
}

fn run(m: &TriMesh, close: &str) -> (TriMesh, CleanReport) {
    clean(m, &CleanParams { close: close.into(), ..base() }, &|_| {})
}

/// The spike pierces 1 of the 38 fill faces: T210's 10 % pierce allowance would accept it, so the spike fixture runs
/// with the strict refusal (`seal_pierce_max_share: 0`).
fn run_strict(m: &TriMesh, close: &str) -> (TriMesh, CleanReport) {
    clean(m, &CleanParams { close: close.into(), seal_pierce_max_share: 0.0, ..base() }, &|_| {})
}

fn assert_open_big_pierced(m: &TriMesh, strict: bool) {
    let (out, rep) = if strict { run_strict(m, "") } else { run(m, "") };
    let s = topo_summary(&out);
    assert!(s.boundary_edges > 0 && !s.watertight, "without close the fixture must stay open: {s:?}");
    assert!(rep.passes[0].seal.open_reasons.get("big_pierced").copied().unwrap_or(0) >= 1, "{:?}", rep.passes[0].seal.open_reasons);
    assert!(rep.close.is_none());
}

fn assert_closed(out: &TriMesh, rep: &CleanReport) {
    let s = topo_summary(out);
    let c = rep.close.as_ref().expect("close report");
    assert!(s.watertight, "close: outer must end watertight: {s:?}, rounds {:?}", c.rounds);
    assert_eq!((s.boundary_edges, s.nonmanifold_edges, s.nonpositive_volume_components), (0, 0, 0), "{s:?}");
    assert!(c.watertight_after && c.boundary_edges_after == 0, "{c:?}");
    assert_eq!(rep.boundary_edges_final, 0);
    // every vertex of the input cube survives (the union adds the crossing-curve points)
    assert!(c.input_vertices >= 8, "{}", c.input_vertices);
}

#[test]
fn c1_through_body_loop_closes_and_the_parts_become_one_skin() {
    let m = pillar_fixture();
    assert_open_big_pierced(&m, false);
    let (out, rep) = run(&m, "outer");
    assert_closed(&out, &rep);
    let c = rep.close.as_ref().unwrap();
    assert_eq!(c.census.len(), 1, "{:?}", c.census);
    assert_eq!(c.census[0].class, "through_body", "{:?}", c.census[0]);
    assert_eq!(c.census[0].piercers_near, 0);
    assert!(c.census[0].piercers > 0 && c.census[0].pierced_tris > 0);
    // the pillar is not near the loop: nothing is eroded, the forced round takes the pierced fill, skin.outer unions
    assert_eq!(c.eroded_faces, 0);
    assert!(c.rounds.iter().any(|r| r.forced && r.forced_loops == 1), "{:?}", c.rounds);
    let sk = c.skin.as_ref().expect("skin.outer ran");
    assert_eq!(sk.merged, 1, "{sk:?}");
    assert_eq!(topo_summary(&out).components, 1);
}

#[test]
fn c1_crossing_layer_loop_closes_and_the_layers_are_unioned() {
    let m = slab_fixture();
    assert_open_big_pierced(&m, false);
    let (out, rep) = run(&m, "outer");
    assert_closed(&out, &rep);
    let c = rep.close.as_ref().unwrap();
    assert_eq!(c.census.len(), 1, "{:?}", c.census);
    assert_eq!(c.census[0].class, "crossing_layer", "{:?}", c.census[0]);
    assert!(c.census[0].rim_crossing_faces > 0);
    assert_eq!(c.skin.as_ref().map(|s| s.merged), Some(1), "{:?}", c.skin);
    assert_eq!(topo_summary(&out).components, 1);
}

#[test]
fn c1_near_fold_loop_is_eroded_and_refilled_without_a_pierced_fill() {
    let m = spike_fixture();
    assert_open_big_pierced(&m, true);
    let (out, rep) = run_strict(&m, "outer");
    assert_closed(&out, &rep);
    let c = rep.close.as_ref().unwrap();
    assert_eq!(c.census.len(), 1, "{:?}", c.census);
    assert!(c.census[0].piercers_near > 0, "{:?}", c.census[0]);
    assert!(c.census[0].class == "near_fold" || c.census[0].class == "crossing_layer", "{:?}", c.census[0]);
    assert!(c.eroded_faces > 0, "the MeshFix erosion must remove the spike: {:?}", c.rounds);
    let forced_pierced: usize = c.rounds.iter().map(|r| r.forced_pierced_tris).sum();
    assert_eq!(forced_pierced, 0, "closed by erosion + refill, not by a pierced fill: {:?}", c.rounds);
    assert_eq!(c.input_vertex_share, 1.0, "only the spike's vertex ring goes, no vertex moves");
    assert_eq!(topo_summary(&out).components, 1);
}

#[test]
fn clean_outer_leaves_the_bowl_rim_open_when_the_cap_still_pierces_a_post() {
    // Missing strip at the lip of a thick square bowl. The inner floor rises into a post
    // above both rims, too far from the lip in vertex rings for local erosion to remove.
    let mut m = open_top_cube();
    let mut ring = |r: f64, z: f64, first: bool| {
        let start = m.n_verts() as u32;
        for (x, y) in [(-r, -r), (r, -r), (r, r), (-r, r)] {
            m.positions.push([x, y, z]);
        }
        if !first {
            for i in 0..4 {
                let (a, b) = (start + i, start + (i + 1) % 4);
                m.triangles.extend([[a - 4, b - 4, b], [a - 4, b, a]]);
            }
        }
        start
    };
    for i in 0..=30 {
        ring(0.42, 0.48 - 0.029 * i as f64, i == 0);
    }
    ring(0.08, -0.39, false);
    let v = ring(0.08, 0.7, false);
    m.triangles.extend([[v, v + 1, v + 2], [v, v + 2, v + 3]]);
    append(&mut m, &scaled_xyz(&cube(), [0.1, 0.1, 0.3], [0.23, 0.1, 0.45]));

    let (open, _) = run(&m, "");
    let messages = std::sync::Mutex::new(Vec::new());
    let (_, default) = run(&m, "outer");
    assert!(!default.close.unwrap().undone);
    let params = CleanParams { close: "outer".into(), close_reject_crossings: true, ..base() };
    let (guarded, report) = clean(&m, &params, &|_| {});
    assert!(report.close.unwrap().undone);
    assert_eq!(guarded.triangles, open.triangles);
    assert_eq!(guarded.positions, open.positions);
    let params = CleanParams { close_max_hidden_gain: 1e-12, ..params };
    let (out, rep) = clean(&m, &params, &|s| messages.lock().unwrap().push(s.to_owned()));
    let c = rep.close.unwrap();
    assert!(c.rounds.iter().any(|r| r.forced_pierced_tris > 0));
    assert!(c.undone, "unresolved cap must not survive skin.outer");
    assert_eq!((c.hidden_area_before, c.hidden_area_after, c.hidden_gain), (None, None, None));
    let messages = messages.into_inner().unwrap();
    assert_eq!(messages.iter().filter(|s| s.contains("close undone")).count(), 1);
    assert!(messages.iter().any(|s| s.contains("fill crossings remain")));
    assert!(!c.watertight_after);
    assert_eq!(c.boundary_edges_after, topo_summary(&open).boundary_edges);
    assert_eq!(out.triangles, open.triangles);
    assert_eq!(out.positions, open.positions);
    assert!(rep.boundary_edges_final > 0);
}

#[test]
fn c1_force_mode_closes_without_erosion_or_skin() {
    let m = spike_fixture();
    let (out, rep) = run_strict(&m, "force");
    assert_closed(&out, &rep);
    let c = rep.close.as_ref().unwrap();
    assert_eq!(c.eroded_faces, 0);
    assert_eq!(c.rounds.len(), 1);
    assert!(c.rounds[0].forced && c.rounds[0].forced_pierced_tris > 0, "{:?}", c.rounds);
    assert!(c.skin.is_none());
}

#[test]
fn c1_off_by_default_and_not_in_the_report() {
    let v = serde_json::to_value(CleanParams::default()).unwrap();
    assert!(v.get("close").is_none(), "close must not be written while off (default bytes)");
    let (_, rep) = run(&pillar_fixture(), "none");
    assert!(rep.close.is_none());
    let r = serde_json::to_value(&rep).unwrap();
    assert!(r.get("close").is_none());
    let on = serde_json::to_value(CleanParams { close: "outer".into(), ..Default::default() }).unwrap();
    assert_eq!(on["close"], "outer");
}

#[test]
fn c1_module_accepts_outer_and_names_a_bad_value() {
    let m = &fymesher_core::modules::clean::CLEAN_T210;
    assert!(m.parse_params(&json!({"close": "outer"})).is_ok());
    assert!(m.parse_params(&json!({"close": "force"})).is_ok());
    let e = match m.parse_params(&json!({"close": "bogus"})) {
        Ok(_) => panic!("close: bogus must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("close") && e.contains("bogus"), "{e}");
}

#[test]
fn c1_attribute_tables_follow_the_closing_rounds() {
    let m = pillar_fixture();
    let n = m.n_faces();
    let uv: Vec<[f32; 2]> = (0..3 * n).map(|i| [(i % 7) as f32 * 0.1, (i % 5) as f32 * 0.2]).collect();
    let w = WedgeAttrs { uv0: uv, ..Default::default() };
    let p = CleanParams { close: "outer".into(), ..base() };
    let (out, rep, tab) = fymesher_core::attrs::clean::clean_attrs(&m, &w, &p, &|_| {}).unwrap();
    assert_eq!(tab.uv0.len(), 3 * out.n_faces());
    assert!(topo_summary(&out).watertight, "{:?}", rep.close);
    // same geometry as the table-free call
    let (out2, _) = run(&m, "outer");
    assert_eq!(out.triangles, out2.triangles);
    assert_eq!(out.positions, out2.positions);
}
