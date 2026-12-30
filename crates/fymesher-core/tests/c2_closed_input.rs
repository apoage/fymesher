//! FYM-C2: `clean` must not open a CLOSED input (the WATERTIGHT RULE on the default path).
//!
//! Fixture: a closed, consistently oriented spiky icosphere (subdivision 4, every vertex pushed along its radius by a
//! hash of its index, +-30 %), cleaned with a ray offset `eps` (0.08) larger than its thin spikes, the same mechanism
//! that opens stanford-dragon at the default `eps` (2e-4 mesh units against 4.5e-4 mean edge length): the offset
//! origin of a face's back ray crosses the thin part and escapes, the face is "seen only from its back" and flipped,
//! the orientation fix drops the inconsistent faces and the seal refuses the holes (main f728af5: 42 boundary edges,
//! exit 3). The fix: on a closed input whose first result is open, clean runs once more with `orient_closed` (faces of
//! closed, consistently oriented, positive-volume components keep their orientation) and keeps that result only if it
//! is watertight; a result that was already watertight is never touched.

use fymesher_core::clean::{clean, CleanParams, CleanReport};
use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;

fn hash01(i: u64) -> f64 {
    let mut x = (i.wrapping_mul(2_654_435_761).wrapping_add(12_345)) & 0xffff_ffff;
    x ^= x >> 13;
    x = (x.wrapping_mul(0x5bd1_e995)) & 0xffff_ffff;
    x ^= x >> 15;
    x as f64 / 4_294_967_296.0 - 0.5
}

/// Closed spiky sphere (icosphere(1, subdiv), vertex i scaled by 1 + amp * hash(i)).
fn spiky(subdiv: u32, amp: f64) -> TriMesh {
    let s = icosphere(1.0, subdiv);
    let pos = s.positions.iter().enumerate().map(|(i, p)| {
        let k = 1.0 + amp * hash01(i as u64);
        [p[0] * k, p[1] * k, p[2] * k]
    });
    TriMesh::new(pos.collect(), s.triangles.clone())
}

fn params(eps: f64) -> CleanParams {
    CleanParams { eps, ..CleanParams::default() }
}

fn run(m: &TriMesh, p: &CleanParams) -> (TriMesh, CleanReport) {
    clean(m, p, &|_| {})
}

#[test]
fn c2_fixture_is_closed_and_the_plain_passes_open_it() {
    let m = spiky(4, 0.6);
    assert!(topo_summary(&m).watertight, "fixture must be watertight");
    // the first result (what main wrote) is open: the retry record says so
    let (_, rep) = run(&m, &params(0.08));
    let r = rep.closed_retry.as_ref().expect("closed input + open first result: the retry must run");
    assert!(r.first_boundary_edges + r.first_nonmanifold_edges + r.first_inconsistent_edges > 0, "{r:?}");
    assert!(rep.passes[0].back_only_flipped == 0, "the accepted retry flips no face of a closed component");
}

#[test]
fn c2_default_clean_keeps_a_closed_input_closed() {
    let m = spiky(4, 0.6);
    let (out, rep) = run(&m, &params(0.08));
    let w = topo_summary(&out);
    assert!(w.watertight, "closed in, open out: {w:?}");
    assert!(rep.closed_retry.as_ref().is_some_and(|r| r.accepted && r.retry_watertight));
    // the report's params are the caller's (orient_closed is not echoed as if the caller had set it)
    assert!(!rep.params.orient_closed);
    assert_eq!(rep.tris_out, out.n_faces());
}

#[test]
fn c2_orient_closed_alone_closes_it_and_flips_nothing() {
    let m = spiky(4, 0.6);
    let p = CleanParams { orient_closed: true, ..params(0.08) };
    let (out, rep) = run(&m, &p);
    assert!(topo_summary(&out).watertight);
    assert!(rep.closed_retry.is_none(), "orient_closed given: no retry");
    assert!(rep.passes.iter().all(|s| s.back_only_flipped == 0));
    let js = serde_json::to_value(&rep).unwrap();
    assert_eq!(js["params"]["orient_closed"], serde_json::json!(true));
}

#[test]
fn c2_no_retry_when_the_first_result_is_watertight() {
    // default eps: the same sphere stays closed without help -> no retry record, params without the new key
    let m = spiky(4, 0.6);
    let (out, rep) = run(&m, &CleanParams::default());
    assert!(topo_summary(&out).watertight);
    assert!(rep.closed_retry.is_none());
    let js = serde_json::to_value(&rep).unwrap();
    assert!(js.get("closed_retry").is_none());
    assert!(js["params"].get("orient_closed").is_none(), "off = not written (default bytes)");
}

#[test]
fn c2_no_retry_on_an_open_input() {
    // the same sphere with one face removed: not closed -> the rule does not apply, no retry
    let mut m = spiky(4, 0.6);
    m.triangles.remove(0);
    let (out, rep) = run(&m, &params(0.08));
    assert!(rep.closed_retry.is_none());
    assert!(!out.triangles.is_empty(), "open input returned empty mesh");
    assert!(out.positions.iter().all(|p| p.iter().all(|x| x.is_finite())), "non-finite position");
    let w = topo_summary(&out);
    assert_eq!(w.nonmanifold_edges, 0, "{w:?}");
    assert_eq!(w.inconsistent_edges, 0, "{w:?}");
    assert_eq!(w.boundary_edges, rep.boundary_edges_final, "mesh vs report boundary count: {w:?}");
}

#[test]
fn c2_retry_result_same_bytes_at_1_and_4_threads() {
    let m = spiky(4, 0.6);
    let go = |n: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        let (out, rep) = pool.install(|| run(&m, &params(0.08)));
        assert!(rep.closed_retry.as_ref().is_some_and(|r| r.accepted && r.retry_watertight), "threads={n}: retry must be accepted: {:?}", rep.closed_retry);
        assert!(topo_summary(&out).watertight, "threads={n}: output not watertight");
        let vol: f64 = out.triangles.iter().map(|t| {
            let [a, b, c] = t.map(|v| out.positions[v as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        }).sum();
        assert!(vol.is_finite() && vol > 0.0, "threads={n}: expected positive volume, got {vol}");
        out
    };
    let (a, b) = (go(1), go(4));
    assert_eq!(a.triangles, b.triangles);
    assert_eq!(a.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(), b.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>());
}

#[test]
fn c2v_retry_rejected_when_still_open_keeps_first_result() {
    // FYM-C2v Validator Mutant V1: a closed, watertight input whose first result AND `orient_closed: true` retry are
    // BOTH non-watertight (`seal: false`, overlapping closed shells so buried overlap faces drop in both runs while
    // thin-spike faces flip/drop only in pass 1). The rejected retry must NOT replace pass 1's output or report.
    let mut m = spiky(4, 0.6);
    let inner_overlap = icosphere(0.35, 2);
    let off = m.positions.len() as u32;
    m.positions.extend(inner_overlap.positions.iter().map(|p| [p[0] + 0.9, p[1], p[2]]));
    m.triangles.extend(inner_overlap.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    assert!(topo_summary(&m).watertight, "overlapping closed shells must be watertight in: {:?}", topo_summary(&m));

    let p = CleanParams {
        seal: false,
        repair_patches: false,
        repair_k3: false,
        repair_partner: false,
        ..params(0.08)
    };
    let (out, rep) = run(&m, &p);
    let r = rep.closed_retry.as_ref().expect("closed input + open pass 1 must run retry");
    assert!(!r.retry_watertight, "with seal=false and buried overlap, retry stays open: {r:?}");
    assert!(!r.accepted, "non-watertight retry must be rejected: {r:?}");
    assert_eq!(out.n_faces(), r.first_faces, "rejected retry must keep pass 1 mesh");
    assert_eq!(rep.tris_out, r.first_faces);
    assert!(rep.passes[0].back_only_flipped > 0, "kept pass 1 report must retain its back_only_flipped count");

    // Confirm the retry output actually differed from pass 1 so V1 (`if true`) cannot pass by coincidence.
    let (out_oc, _) = run(&m, &CleanParams { orient_closed: true, ..p });
    assert_ne!(out.n_faces(), out_oc.n_faces(), "pass 1 and orient_closed retry must differ in face count");
}

#[test]
fn c2v_orient_closed_does_not_lock_negative_volume_component() {
    // FYM-C2v Validator Mutant V2: an inside-out closed 2-manifold (`vol < 0`) is NOT positive-volume, so
    // `orient_closed: true` must NOT lock its inverted winding (`closed_component_faces` checks `vol > 0.0`);
    // visibility sees every face from its back only and flips the sphere outward to watertight.
    let mut m = icosphere(1.0, 2);
    for t in &mut m.triangles {
        t.swap(1, 2);
    }
    assert!(!topo_summary(&m).watertight && topo_summary(&m).volume < 0.0);
    let (out, rep) = run(&m, &CleanParams { orient_closed: true, ..CleanParams::default() });
    assert_eq!(rep.passes[0].back_only_flipped, m.n_faces(), "inside-out sphere must be flipped outward");
    assert!(topo_summary(&out).watertight, "flipped sphere must be watertight: {:?}", topo_summary(&out));
}

// ------------------------------------------------------------------------------------------------ FYM-STR7
// Closed stays closed, judged on the written file: same component count, every component closed, each component's
// signed volume keeps its sign and at least 98 % of its size.

/// Signed volume and vertex set of every edge-connected component, largest |volume| first.
fn str7_components(m: &TriMesh) -> Vec<f64> {
    let mut parent: Vec<usize> = (0..m.n_verts()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in &m.triangles {
        for k in 1..3 {
            let (a, b) = (find(&mut parent, t[0] as usize), find(&mut parent, t[k] as usize));
            parent[a] = b;
        }
    }
    let mut vol = std::collections::BTreeMap::new();
    for t in &m.triangles {
        let [a, b, c] = t.map(|v| m.positions[v as usize]);
        let v = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        *vol.entry(find(&mut parent, t[0] as usize)).or_insert(0.0) += v / 6.0;
    }
    let mut v: Vec<f64> = vol.into_values().collect();
    v.sort_by(|a: &f64, b| b.abs().total_cmp(&a.abs()));
    v
}

/// write as OBJ, read back: the mesh a caller gets
fn str7_reload(m: &TriMesh, name: &str) -> TriMesh {
    let p = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("str7_c2_{name}.obj"));
    fymesher_core::io::save(&p, m).unwrap();
    fymesher_core::io::load(&p).unwrap()
}

fn str7_assert_components_kept(name: &str, out: &TriMesh, want: &[f64]) {
    let w = topo_summary(out);
    assert_eq!((w.boundary_edges, w.nonmanifold_edges, w.inconsistent_edges), (0, 0, 0), "{name}: closed in, open out: {w:?}");
    let got = str7_components(out);
    assert_eq!(got.len(), want.len(), "{name}: component count: {got:?} vs {want:?}");
    for (g, v) in got.iter().zip(want) {
        assert!(g.signum() == v.signum() && g.abs() >= 0.98 * v.abs(), "{name}: component volume {g} of {v}");
    }
}

/// The two ways `clean` can damage a closed part: a wrongly wound cap locked in place by `orient_closed` (it may lock
/// only CONSISTENTLY wound parts), and a thin fin on one edge, where the fin must go and not a face of the part.
#[test]
fn str6_m3_clean_keeps_a_closed_input_closed_with_each_component_volume() {
    // 1: a closed sphere whose top cap is wound backwards, next to a second, smaller closed sphere
    let ball = icosphere(1.0, 3);
    let mut m = ball.clone();
    for t in &mut m.triangles {
        if t.iter().map(|&v| ball.positions[v as usize][2]).sum::<f64>() / 3.0 > 0.7 {
            t.swap(1, 2);
        }
    }
    let small = icosphere(0.4, 2);
    let off = m.positions.len() as u32;
    m.positions.extend(small.positions.iter().map(|p| [p[0] + 3.0, p[1], p[2]]));
    m.triangles.extend(small.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let want = [str7_components(&ball)[0], str7_components(&small)[0]];
    for orient_closed in [false, true] {
        let (out, _) = run(&m, &CleanParams { orient_closed, ..CleanParams::default() });
        str7_assert_components_kept("cap", &str7_reload(&out, &format!("cap{orient_closed}")), &want);
    }

    // 2: a thin fin on one edge of a closed sphere (three faces on that edge)
    let mut f = ball.clone();
    let [a, b, _] = f.triangles[0];
    let (pa, pb) = (f.positions[a as usize], f.positions[b as usize]);
    let tip = [0, 1, 2].map(|k| 0.5 * (pa[k] + pb[k]) * 1.02);
    f.positions.push(tip);
    f.triangles.push([a, b, (f.positions.len() - 1) as u32]);
    let (out, _) = run(&f, &CleanParams::default());
    let out = str7_reload(&out, "fin");
    str7_assert_components_kept("fin", &out, &want[..1]);
    assert!(out.positions.iter().all(|p| p.iter().map(|x| x * x).sum::<f64>() <= 1.0 + 1e-9), "the fin survived");
    assert_eq!(out.n_faces(), ball.n_faces(), "fin: the sphere's own faces stay");
}

/// an outward sphere with a thin fin on one edge and an inward cavity inside: the input, and the outer / cavity volumes
fn str7_fin_and_cavity() -> (TriMesh, [f64; 2]) {
    let (ball, cavity) = (icosphere(1.0, 3), icosphere(0.6, 2));
    let want = [str7_components(&ball)[0], -str7_components(&cavity)[0]];
    let mut m = ball;
    let [a, b, _] = m.triangles[0];
    let (pa, pb) = (m.positions[a as usize], m.positions[b as usize]);
    m.positions.push([0, 1, 2].map(|k| 0.5 * (pa[k] + pb[k]) * 1.02));
    m.triangles.push([a, b, (m.positions.len() - 1) as u32]);
    let off = m.positions.len() as u32;
    m.positions.extend_from_slice(&cavity.positions);
    m.triangles.extend(cavity.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
    (m, want)
}

/// The outer part stays closed with its volume when the input also has a fin and a cavity. (The cavity itself is a
/// hidden part: the default clean removes it, see the ignored test below.)
#[test]
fn str7_clean_keeps_the_outer_part_of_a_closed_input_with_a_fin_and_a_cavity() {
    let (m, want) = str7_fin_and_cavity();
    let (out, _) = run(&m, &CleanParams::default());
    str7_assert_components_kept("fin and cavity", &str7_reload(&out, "fin_cavity"), &want[..1]);
}

/// DIFFERENCE FROM THE FYM-STR7 INVARIANT, documented behaviour (`CleanParams::inner_parts`: "Cavities (inward-facing
/// nested shells) ... are cleaned as before"): the default clean removes the inward cavity: parts 2 -> 1 (volume
/// -0.874 gone), for `inner_parts` keep or drop alike; the CLI does print `note: clean: dropped 1 of 2 parts`.
#[test]
#[ignore = "FYM-STR7: the default clean removes an inward cavity (documented; lead to decide whether it is wanted)"]
fn str7_clean_keeps_an_inward_cavity() {
    let (m, want) = str7_fin_and_cavity();
    let (out, _) = run(&m, &CleanParams::default());
    str7_assert_components_kept("cavity", &str7_reload(&out, "cavity"), &want);
}
