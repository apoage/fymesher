//! FYM-T42 (design notes of FYM-E1v section 7): `decimate.qem_multipart` takes the opt-in `stall_guard` key.
//! A component whose budget is unreachable (locked rings) stops at the error bound with `error_bound`; the anchor
//! component is NOT asked to shrink for that overshoot; without the key (or with `false`) nothing changes.

use fymesher_core::multipart::{decimate_multipart, QemMultipartParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::{TriMesh, Visibility};
use serde_json::json;

/// Closed cone (apex, `nr` rings of `ns` sectors, base centre vertex); also the ids of the vertices of ring `r`.
fn cone(nr: usize, ns: usize) -> TriMesh {
    let mut v = vec![[0.0, 0.0, 2.0]];
    for r in 1..=nr {
        let t = r as f64 / nr as f64;
        for s in 0..ns {
            let a = 2.0 * std::f64::consts::PI * s as f64 / ns as f64;
            v.push([t * a.cos(), t * a.sin(), 2.0 * (1.0 - t)]);
        }
    }
    v.push([0.0, 0.0, 0.0]);
    let vid = |r: usize, s: usize| (1 + (r - 1) * ns + (s % ns)) as u32;
    let mut f = Vec::new();
    for s in 0..ns {
        f.push([0, vid(1, s), vid(1, s + 1)]);
    }
    for r in 1..nr {
        for s in 0..ns {
            let (a, b, c, d) = (vid(r, s), vid(r + 1, s), vid(r + 1, s + 1), vid(r, s + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    let cb = (v.len() - 1) as u32;
    for s in 0..ns {
        f.push([cb, vid(nr, s + 1), vid(nr, s)]);
    }
    TriMesh::new(v, f)
}

const NR: usize = 30;
const NS: usize = 48;

/// Component 0: the cone with three locked rings (cannot reach its share); component 1: a clean sphere with the
/// larger visible area (the budget anchor), 20 units away. Returns (mesh, locked ids, number of cone vertices).
fn fixture() -> (TriMesh, Vec<u32>, u32) {
    let c = cone(NR, NS);
    let s = icosphere(2.0, 3);
    let off = c.positions.len() as u32;
    let mut pos = c.positions.clone();
    pos.extend(s.positions.iter().map(|p| [p[0] + 20.0, p[1], p[2]]));
    let mut tri = c.triangles.clone();
    tri.extend(s.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let locked: Vec<u32> = [3usize, 10, 20].iter().flat_map(|&r| (0..NS).map(move |k| (1 + (r - 1) * NS + k) as u32)).collect();
    (TriMesh::new(pos, tri), locked, off)
}

fn vis(m: &TriMesh) -> Visibility {
    let score = vec![1.0f32; m.n_faces()];
    Visibility { score: score.clone(), outer: score, inner: vec![0.0; m.n_faces()], ..Default::default() }
}

fn params(extra: serde_json::Value) -> QemMultipartParams {
    let (_, locked, _) = fixture();
    let mut v = json!({
        "target_faces": 300,
        "controls": {"version": 1, "locked_vertices": locked},
        "stall_recovery": false
    });
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    serde_json::from_value(v).expect("params parse")
}

fn split_faces(out: &TriMesh) -> (usize, usize) {
    let sph = out.triangles.iter().filter(|t| out.positions[t[0] as usize][0] > 10.0).count();
    (out.n_faces() - sph, sph)
}

fn bits(m: &TriMesh) -> (Vec<[u64; 3]>, Vec<[u32; 3]>) {
    (m.positions.iter().map(|p| p.map(f64::to_bits)).collect(), m.triangles.clone())
}

#[test]
fn t42_stall_guard_stops_a_stalled_component_and_does_not_charge_the_anchor() {
    let (m, _, _) = fixture();
    let v = vis(&m);
    let (off_m, off_r) = decimate_multipart(m.clone(), &v, None, &params(json!({}))).unwrap();
    let (on_m, on_r) = decimate_multipart(m.clone(), &v, None, &params(json!({"stall_guard": true}))).unwrap();
    let (cone_off, sph_off) = split_faces(&off_m);
    let (cone_on, sph_on) = split_faces(&on_m);
    let jr = serde_json::to_value(&on_r).unwrap();
    // the cone component cannot reach its share without the guard either (fixture precondition)
    assert!(off_r.components_stalled_final >= 1, "fixture must stall: {} / {}", cone_off, sph_off);
    // with the guard the stalled component stops at the error bound
    assert_eq!(jr["stopped"], json!("error_bound"), "{jr} cone {cone_on} sphere {sph_on} (unguarded {cone_off} / {sph_off})");
    assert!(jr["components_stopped_error_bound"].as_u64().unwrap() >= 1, "{jr}");
    assert_eq!(jr["budget_reached"], json!(false), "{jr}");
    assert!(cone_on >= cone_off, "the bound stops no later than the unguarded run: {cone_on} vs {cone_off}");
    // the anchor (sphere, larger visible area) is not shrunk for the overshoot of the guard-stopped component, so it
    // keeps at least as many faces as when the stalled component's whole overshoot was charged to it
    assert!(sph_on >= sph_off, "anchor shrunk for a guard overshoot: {sph_on} vs {sph_off}");
    assert_eq!(on_m.n_faces(), on_r.faces_out);
}

#[test]
fn t42_without_the_key_or_with_false_nothing_changes() {
    let (m, _, _) = fixture();
    let v = vis(&m);
    let (a, ra) = decimate_multipart(m.clone(), &v, None, &params(json!({}))).unwrap();
    let (b, rb) = decimate_multipart(m.clone(), &v, None, &params(json!({"stall_guard": false}))).unwrap();
    assert_eq!(bits(&a), bits(&b));
    let (ja, jb) = (serde_json::to_value(&ra).unwrap(), serde_json::to_value(&rb).unwrap());
    assert_eq!(ja, jb);
    for k in ["stopped", "components_stopped_error_bound", "budget_reached"] {
        assert!(ja.get(k).is_none(), "'{k}' must not appear with the guard off: {ja}");
    }
    // the default params JSON (what `fymesher modules` shows) does not mention the key
    let d = serde_json::to_value(QemMultipartParams::default()).unwrap();
    assert!(d.get("stall_guard").is_none(), "{d}");
}

#[test]
fn t42_bad_guard_values_are_refused_at_validate() {
    let p = params(json!({"stall_guard": {"k": 0.5}}));
    let e = p.validate("decimate.qem_multipart").unwrap_err().to_string();
    assert!(e.contains("stall_guard.k"), "{e}");
    assert!(params(json!({"stall_guard": true})).validate("decimate.qem_multipart").is_ok());
    assert!(params(json!({"stall_guard": {"k": 6.0, "consecutive": 5}})).validate("decimate.qem_multipart").is_ok());
}
