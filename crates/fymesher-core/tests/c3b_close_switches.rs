//! FYM-C3b: the two opt-in steps of `clean close: outer` (`close_resolve_fill_crossings`, `close_skin_arrangement`)
//! are off by default and not written while off; on C1's fixtures every switch setting ends watertight.

use fymesher_core::clean::{clean, CleanParams};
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

#[test]
fn c3b_opt_in_switches_are_off_by_default_and_not_written() {
    let d = CleanParams::default();
    assert!(!d.close_resolve_fill_crossings && !d.close_skin_arrangement);
    let v = serde_json::to_value(CleanParams { close: "outer".into(), ..Default::default() }).unwrap();
    assert!(v.get("close_resolve_fill_crossings").is_none() && v.get("close_skin_arrangement").is_none(), "{v}");
    let p: CleanParams = serde_json::from_value(json!({"close": "outer"})).unwrap();
    assert!(!p.close_resolve_fill_crossings && !p.close_skin_arrangement);
    let p: CleanParams =
        serde_json::from_value(json!({"close": "outer", "close_resolve_fill_crossings": true, "close_skin_arrangement": true})).unwrap();
    assert!(p.close_resolve_fill_crossings && p.close_skin_arrangement);
    // C3's opt-out key is gone (the opt-in keys replace it)
    assert!(serde_json::from_value::<CleanParams>(json!({"close": "outer", "close_keep_crossings": true})).is_err());
}

#[test]
fn c3b_every_switch_setting_ends_watertight_on_c1_fixtures() {
    for (name, m) in [("pillar", pillar_fixture()), ("slab", slab_fixture()), ("spike", spike_fixture())] {
        for (rf, sa) in [(false, false), (true, false), (false, true), (true, true)] {
            let p = CleanParams {
                close: "outer".into(),
                close_resolve_fill_crossings: rf,
                close_skin_arrangement: sa,
                seal_pierce_max_share: 0.0,
                ..base()
            };
            let (out, rep) = clean(&m, &p, &|_| {});
            let s = topo_summary(&out);
            assert!(s.watertight, "{name} resolve={rf} arrangement={sa}: {s:?}");
            let c = rep.close.as_ref().unwrap();
            assert!(c.watertight_after && c.optin_fallback.is_none(), "{name} {rf} {sa}: {:?}", c.optin_fallback);
            let r = serde_json::to_value(&rep).unwrap();
            assert_eq!(r["params"].get("close_resolve_fill_crossings").is_some(), rf, "{name}");
        }
    }
}
