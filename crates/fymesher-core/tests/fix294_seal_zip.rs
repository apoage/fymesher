//! FYM-FIX294: `clean.t210` `seal_zip` closes a long, folded slit loop that every other seal attempt pierces. The
//! fixture is the shape measured on a generated baseball hat (the slit between the sweatband flap and the crown wall):
//! a groove swept 300 degrees round an axis, whose one boundary loop is its narrow, wavy mouth.

use fymesher_core::clean::{clean, CleanParams, CleanReport};
use fymesher_core::{watertight, TriMesh};

/// Two annular walls (z = +-gap, waved), the floor at r = 0.5 and the two end walls; the mouth at r = 1 is open.
/// The one boundary loop has 2 x `N` + 2 edges.
fn groove() -> TriMesh {
    const N: usize = 150;
    const NR: usize = 2;
    let (span, gap, r0, r1) = (300.0_f64.to_radians(), 0.02, 0.5, 1.0);
    let (wz, fz, wr, fr) = (0.05, 15.0, 0.05, 40.0);
    let m = 2 * (NR + 1);
    let mut pos = Vec::with_capacity((N + 1) * m);
    for i in 0..=N {
        let t = span * i as f64 / N as f64;
        let lip = |s: f64| (r1 + wr * (fr * t + s).sin(), s * gap + wz * (fz * t).sin());
        let ((ru, zu), (rl, zl)) = (lip(1.0), lip(-1.0));
        let k = |k: usize| k as f64 / NR as f64;
        let upper = (0..=NR).map(|j| (ru + (r0 - ru) * k(j), zu + (gap - zu) * k(j)));
        let lower = (0..=NR).map(|j| (r0 + (rl - r0) * k(j), -gap + (zl + gap) * k(j)));
        for (r, z) in upper.chain(lower) {
            pos.push([r * t.cos(), r * t.sin(), z]);
        }
    }
    let at = |i: usize, k: usize| (i * m + k) as u32;
    let mut tris = Vec::new();
    for i in 0..N {
        for k in 0..m - 1 {
            tris.push([at(i, k), at(i + 1, k), at(i + 1, k + 1)]);
            tris.push([at(i, k), at(i + 1, k + 1), at(i, k + 1)]);
        }
    }
    for (i, flip) in [(0, false), (N, true)] {
        for k in 0..NR {
            let (a, b, c, d) = (at(i, k), at(i, k + 1), at(i, m - 2 - k), at(i, m - 1 - k));
            for t in [[a, b, c], [a, c, d]] {
                tris.push(if flip { [t[2], t[1], t[0]] } else { t });
            }
        }
    }
    TriMesh::new(pos, tris)
}

/// Every face kept and one pass: only the seal acts on the loop.
fn run(seal_zip: bool) -> (TriMesh, CleanReport) {
    let p = CleanParams { min_escapes: 0, strip: false, passes: 1, seal_zip, ..Default::default() };
    clean(&groove(), &p, &|_| {})
}

#[test]
fn folded_slit_loop_is_open_without_seal_zip() {
    let (out, rep) = run(false);
    let seal = &rep.passes[0].seal;
    assert_eq!(seal.open_reasons.get("big_pierced"), Some(&1), "{:?}", seal.open_reasons);
    assert_eq!(watertight::topo_summary(&out).boundary_edges, 302);
}

#[test]
fn seal_zip_closes_the_folded_slit_loop() {
    let (out, rep) = run(true);
    let t = watertight::topo_summary(&out);
    assert_eq!((t.boundary_edges, t.nonmanifold_edges, t.inconsistent_edges), (0, 0, 0), "{:?}", rep.passes[0].seal.open_reasons);
    assert_eq!(out.n_faces(), groove().n_faces() + 300, "n - 2 fill faces for the 302-edge loop");
    let (again, _) = run(true);
    assert_eq!(again.triangles, out.triangles, "deterministic");
}

#[test]
fn seal_zip_is_off_by_default_and_left_out_of_the_params() {
    let p = CleanParams::default();
    assert!(!p.seal_zip);
    assert!(serde_json::to_value(&p).unwrap().get("seal_zip").is_none());
    let on = CleanParams { seal_zip: true, ..p };
    assert_eq!(serde_json::to_value(&on).unwrap()["seal_zip"], true);
}
