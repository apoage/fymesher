//! FYM-DC3: the stall recovery of plain QEM may delete a whole closed part (FYM-DC2: 3 / 8 disjoint tori at a budget
//! of 4 faces end as 1 or 2). `DecimateParams::stall_keep_components` (opt-in) refuses such collapses.
//!
//! Every check here reads the decimated mesh itself, through an independent part count: the input faces are labelled
//! by vertex-connected part HERE (own union-find, not the library's), and `DecimateDetail::face_alive` says which input
//! faces survive (the output keeps their order), so a part that is split in two still counts once and a deleted part
//! is caught even when another part splits (the output component count alone would not see it).

use fymesher_core::decimate::{try_decimate_detailed, DecimateDetail, DecimateParams, PartsReport};
use fymesher_core::TriMesh;

/// FYM-DC2 / BH1v fixture: `n` tori R, r, 16 x 8 quads (256 triangles each), x offset `gap` per torus, faces
/// `(a,c,b),(b,c,d)` (outward). `g12 = true` rounds every coordinate to 12 significant digits like `%.12g`.
fn tori(n: usize, g12: bool) -> TriMesh {
    tori_sized(&(0..n).map(|k| (4.0 * k as f64, 1.0, 0.3)).collect::<Vec<_>>(), g12)
}

fn tori_sized(spec: &[(f64, f64, f64)], g12: bool) -> TriMesh {
    let (nu, nv) = (16usize, 8usize);
    let round = |x: f64| if g12 { format!("{x:.11e}").parse::<f64>().unwrap() } else { x };
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for &(ox, rr, r) in spec {
        let base = pos.len() as u32;
        for i in 0..nu {
            let u = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            for j in 0..nv {
                let v = 2.0 * std::f64::consts::PI * j as f64 / nv as f64;
                pos.push([round(ox + (rr + r * v.cos()) * u.cos()), round((rr + r * v.cos()) * u.sin()), round(r * v.sin())]);
            }
        }
        for i in 0..nu {
            for j in 0..nv {
                let a = base + (i * nv + j) as u32;
                let b = base + (i * nv + (j + 1) % nv) as u32;
                let c = base + (((i + 1) % nu) * nv + j) as u32;
                let d = base + (((i + 1) % nu) * nv + (j + 1) % nv) as u32;
                tri.push([a, c, b]);
                tri.push([b, c, d]);
            }
        }
    }
    TriMesh::new(pos, tri)
}

/// independent vertex-connected part label per face
fn part_labels(m: &TriMesh) -> (Vec<usize>, usize) {
    let mut p: Vec<usize> = (0..m.positions.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in &m.triangles {
        for k in 0..2 {
            let (a, b) = (find(&mut p, t[k] as usize), find(&mut p, t[k + 1] as usize));
            if a != b {
                p[a.max(b)] = a.min(b);
            }
        }
    }
    let mut ids = std::collections::BTreeMap::new();
    let lab: Vec<usize> = m
        .triangles
        .iter()
        .map(|t| {
            let r = find(&mut p, t[0] as usize);
            let n = ids.len();
            *ids.entry(r).or_insert(n)
        })
        .collect();
    (lab, ids.len())
}

/// What the written mesh says about the ORIGINAL parts.
#[derive(Debug, PartialEq)]
struct Census {
    parts_in: usize,
    parts_out: usize,
    /// per surviving original part: (faces, signed volume, closed + consistently wound)
    per_part: Vec<(usize, f64, bool)>,
    faces_out: usize,
}

fn census(input: &TriMesh, out: &TriMesh, alive: &[bool]) -> Census {
    assert_eq!(alive.len(), input.n_faces());
    assert_eq!(alive.iter().filter(|&&a| a).count(), out.n_faces(), "face_alive matches the output");
    let (lab, n) = part_labels(input);
    // output face i <-> i-th alive input face
    let owners: Vec<usize> = (0..input.n_faces()).filter(|&f| alive[f]).map(|f| lab[f]).collect();
    let mut faces = vec![0usize; n];
    let mut vol = vec![0.0f64; n];
    // FYM-DC3f: volumes about each part's input vertex mean (not the world origin)
    let mut sum = vec![[0.0f64; 4]; n];
    for (f, t) in input.triangles.iter().enumerate() {
        for &v in t {
            let q = input.positions[v as usize];
            let s = &mut sum[lab[f]];
            s[0] += q[0];
            s[1] += q[1];
            s[2] += q[2];
            s[3] += 1.0;
        }
    }
    let org: Vec<[f64; 3]> = sum.iter().map(|s| [s[0] / s[3], s[1] / s[3], s[2] / s[3]]).collect();
    let mut edges: Vec<std::collections::BTreeMap<(u32, u32), (i32, i32)>> = vec![Default::default(); n];
    for (i, t) in out.triangles.iter().enumerate() {
        let c = owners[i];
        faces[c] += 1;
        let o = org[c];
        let [a, b, d] = t.map(|v| {
            let q = out.positions[v as usize];
            [q[0] - o[0], q[1] - o[1], q[2] - o[2]]
        });
        vol[c] += (a[0] * (b[1] * d[2] - b[2] * d[1]) - a[1] * (b[0] * d[2] - b[2] * d[0]) + a[2] * (b[0] * d[1] - b[1] * d[0])) / 6.0;
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            let e = edges[c].entry((x.min(y), x.max(y))).or_default();
            if x < y { e.0 += 1 } else { e.1 += 1 }
        }
    }
    let per_part: Vec<(usize, f64, bool)> = (0..n)
        .filter(|&c| faces[c] > 0)
        .map(|c| (faces[c], vol[c], edges[c].values().all(|&(f, r)| f == 1 && r == 1)))
        .collect();
    Census { parts_in: n, parts_out: per_part.len(), per_part, faces_out: out.n_faces() }
}

fn params(target: usize, keep: bool) -> DecimateParams {
    // the plain `fymesher decimate` settings (FYM-DC1 defaults, drivers::decimate::plain_cli)
    DecimateParams {
        target_faces: target,
        crease_deg: 60.0,
        crease_weight: 0.5,
        max_normal_turn_deg: 90.0,
        stall_recovery: true,
        zero_ties_by_length: true,
        stall_keep_components: keep,
        ..Default::default()
    }
}

fn run(m: &TriMesh, p: &DecimateParams) -> (TriMesh, DecimateDetail, Census) {
    let (d, _st, det) = try_decimate_detailed(m, p).unwrap();
    let c = census(m, &d, &det.face_alive);
    (d, det, c)
}

/// the census agrees with the library's report (kills a report that lies)
fn report_matches(rep: &PartsReport, c: &Census) {
    assert_eq!(rep.parts_in, c.parts_in, "{rep:?} vs {c:?}");
    assert_eq!(rep.closed_parts_in, c.parts_in, "every fixture part is closed");
    assert_eq!(rep.closed_parts_out, c.parts_out, "{rep:?} vs {c:?}");
    assert_eq!(rep.closed_parts_out_closed, c.per_part.iter().filter(|x| x.2).count(), "{rep:?} vs {c:?}");
    assert_eq!(rep.closed_parts_out_sign_lost, c.per_part.iter().filter(|x| x.1 <= 0.0).count(), "{rep:?} vs {c:?}");
    assert_eq!(rep.closed_parts_lost_per_stage.iter().sum::<usize>(), c.parts_in - c.parts_out, "{rep:?} vs {c:?}");
}

#[test]
fn dc3_fixture_matches_dc2() {
    let m = tori(8, false);
    assert_eq!(m.n_faces(), 2048);
    let (_, n) = part_labels(&m);
    assert_eq!(n, 8);
    let all = vec![true; m.n_faces()];
    let c = census(&m, &m, &all);
    for &(f, v, closed) in &c.per_part {
        assert_eq!(f, 256);
        assert!((v - 1.558645).abs() < 1e-5, "volume {v}");
        assert!(closed);
    }
}

/// The census counts ORIGINAL parts: a part split in two counts once, so deleting another part is still seen even
/// though the output has as many connected components as the input.
#[test]
fn dc3_census_catches_deletion_when_another_part_splits() {
    let m = tori(2, false);
    // torus 0: keep two disjoint bands of quads (i in 0..2 and 8..10), torus 1: nothing
    let alive: Vec<bool> = (0..m.n_faces()).map(|f| f < 256 && matches!((f / 2) / 8, 0 | 1 | 8 | 9)).collect();
    let tris: Vec<[u32; 3]> = (0..m.n_faces()).filter(|&f| alive[f]).map(|f| m.triangles[f]).collect();
    let out = TriMesh::new(m.positions.clone(), tris);
    // part_labels labels faces only, so unreferenced vertices do not count
    let (_, comps_out) = part_labels(&out);
    assert!(comps_out >= 2, "the kept faces form two components");
    let c = census(&m, &out, &alive);
    assert_eq!(c.parts_in, 2);
    assert_eq!(c.parts_out, 1, "torus 1 was deleted although the output has two components: {c:?}");
}

/// Where the loss happens (DC2 hypothesis, now measured): strict pass 1 and the manifold recovery stage keep every
/// part; the topology-changing stages delete them. Same-input repeats are identical.
#[test]
fn dc3_unlimited_recovery_deletes_parts_in_the_topology_stages() {
    for (n, g12) in [(3, false), (3, true), (8, false), (8, true)] {
        let m = tori(n, g12);
        let mut strict = params(4, false);
        strict.stall_recovery = false;
        let (_, _, c0) = run(&m, &strict);
        assert_eq!(c0.parts_out, n, "pass 1 keeps every part (n={n}, g12={g12})");

        let mut manifold = params(4, false);
        manifold.stall_allow_topology_change = false;
        let (_, _, c1) = run(&m, &manifold);
        assert_eq!(c1.parts_out, n, "the manifold recovery stage keeps every part (n={n}, g12={g12})");

        // FYM-FIX295: by default the recovery's volume limit now keeps every part; the loss below is with the limit off
        let (_, _, kept) = run(&m, &params(4, false));
        assert_eq!(kept.parts_out, n, "the default keeps every part (n={n}, g12={g12}): {kept:?}");

        let mut track = params(4, false);
        track.stall_min_volume_ratio = 0.0;
        track.stall_track_parts = true;
        let (d, det, c) = run(&m, &track);
        let rep = det.parts.clone().expect("tracked");
        assert!(!rep.guarded);
        report_matches(&rep, &c);
        assert!(c.parts_out < n, "the unlimited recovery deletes parts on this input (n={n}, g12={g12}): {c:?}");
        assert_eq!(rep.closed_parts_lost_per_stage[0] + rep.closed_parts_lost_per_stage[1], 0, "{rep:?}");
        // tracking does not change the output
        let mut plain = params(4, false);
        plain.stall_min_volume_ratio = 0.0;
        let (d_plain, _, _) = run(&m, &plain);
        assert_eq!((&d.positions, &d.triangles), (&d_plain.positions, &d_plain.triangles), "tracking changed the output");
        // identical input, identical output
        let (d_rep, _, _) = run(&m, &track);
        assert_eq!((&d.positions, &d.triangles), (&d_rep.positions, &d_rep.triangles));
    }
}

/// The guard: every closed part survives, closed and wound consistently with positive volume; the impossible budget
/// is reported (faces_out above it) instead of met by deleting parts.
#[test]
fn dc3_keep_components_keeps_every_closed_part() {
    let mut cases: Vec<(String, TriMesh, usize)> = Vec::new();
    for n in [3usize, 8] {
        for g12 in [false, true] {
            cases.push((format!("tori{n}_{}", if g12 { "g12" } else { "repr" }), tori(n, g12), 4));
        }
    }
    // asymmetric: one large and one small torus (the small one is cheap to delete)
    cases.push(("small_large".into(), tori_sized(&[(0.0, 2.0, 0.6), (4.0, 0.25, 0.08)], false), 4));
    cases.push(("large_small_large".into(), tori_sized(&[(0.0, 2.0, 0.6), (3.5, 0.25, 0.08), (7.0, 2.0, 0.6)], true), 8));
    for (tag, m, target) in &cases {
        let (_, _, before) = run(m, &params(*target, false));
        let (d, det, c) = run(m, &params(*target, true));
        let rep = det.parts.clone().expect("parts report");
        assert!(rep.guarded);
        report_matches(&rep, &c);
        assert_eq!(c.parts_out, c.parts_in, "{tag}: a part was deleted: {c:?} (default kept {})", before.parts_out);
        for &(f, v, closed) in &c.per_part {
            assert!(f >= 4 && v > 0.0 && closed, "{tag}: part faces {f} volume {v} closed {closed}");
        }
        assert!(d.n_faces() > *target, "{tag}: the budget cannot be met with every part kept");
        assert_eq!(c.faces_out, d.n_faces());
        if before.parts_out < c.parts_in {
            assert!(rep.refused_empties_part > 0, "{tag}: the guard had to refuse: {rep:?}");
        }
        let t = fymesher_core::topology_report(&d);
        assert!(t.closed_manifold, "{tag}: {t:?}");
        // deterministic
        let (d2, _, _) = run(m, &params(*target, true));
        assert_eq!((&d.positions, &d.triangles), (&d2.positions, &d2.triangles), "{tag}");
    }
}

/// Feasible budgets and single parts: nothing to protect, the guard is a no-op (same mesh as without it).
#[test]
fn dc3_keep_components_is_a_noop_on_feasible_controls() {
    let cases: Vec<(&str, TriMesh, usize)> = vec![
        ("tori3@192", tori(3, false), 192),
        ("tori8_g12@512", tori(8, true), 512),
        ("torus@4", tori(1, false), 4),
        ("torus@64", tori(1, true), 64),
        ("small_large@200", tori_sized(&[(0.0, 2.0, 0.6), (4.0, 0.25, 0.08)], false), 200),
    ];
    for (tag, m, target) in &cases {
        let (d0, det0, c0) = run(m, &params(*target, false));
        let (d1, det1, c1) = run(m, &params(*target, true));
        assert_eq!((&d0.positions, &d0.triangles), (&d1.positions, &d1.triangles), "{tag}: guard changed a feasible run");
        assert!(det0.parts.is_none(), "no report when off");
        report_matches(det1.parts.as_ref().unwrap(), &c1);
        assert_eq!(c0.parts_out, c0.parts_in, "{tag}");
    }
}

/// Open parts are not guarded and are counted as such.
#[test]
fn dc3_open_parts_are_reported_not_guarded() {
    let mut m = tori(2, false);
    // open torus 1: drop one quad
    m.triangles.truncate(m.n_faces() - 2);
    let (_, det, c) = run(&m, &params(4, true));
    let rep = det.parts.unwrap();
    assert_eq!((rep.parts_in, rep.closed_parts_in), (2, 1), "{rep:?}");
    // the closed torus survives
    assert!(c.per_part.iter().any(|x| x.0 >= 4 && x.2), "{c:?}");
    assert!(rep.closed_parts_out == 1, "{rep:?}");
}
