//! FYM-DC3f: `stall_keep_components` must protect the retained GEOMETRY of every closed part (present, closed, its
//! orientation sign kept), not only a face count, and the report must say what the written mesh holds. These cases
//! reproduce the review GPT-DC3v counterexamples: translated tetrahedra (world-origin volumes cancel), two tetrahedra at
//! a budget of 4 (strict pass 1 flattens each to two back-to-back faces), a nested inward cavity, a closed part next to
//! an open sheet (the global closure check is disarmed by the sheet).
//!
//! Every check reads the output through an INDEPENDENT census: own union-find labels on the input, the output face ->
//! input face map from `DecimateDetail::face_alive` (the output keeps face order), and each part's signed volume about
//! its own vertex mean (not the world origin; any fixed point gives the same exact volume for a closed surface).

use fymesher_core::decimate::{try_decimate_detailed, DecimateDetail, DecimateParams};
use fymesher_core::TriMesh;

type V3 = [f64; 3];

fn vol6(a: V3, b: V3, c: V3) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// signed volume of faces `fs` about point `o`
fn vol_about(pos: &[V3], fs: &[[u32; 3]], o: V3) -> f64 {
    let s = |p: V3| [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
    fs.iter().map(|t| vol6(s(pos[t[0] as usize]), s(pos[t[1] as usize]), s(pos[t[2] as usize]))).sum::<f64>() / 6.0
}

/// Tetrahedron with corners `v`; faces wound so the volume is positive (`outward`) or negative (a cavity).
fn tet(pos: &mut Vec<V3>, tris: &mut Vec<[u32; 3]>, v: [V3; 4], outward: bool) {
    let b = pos.len() as u32;
    pos.extend_from_slice(&v);
    let mut fs = vec![[b + 1, b + 2, b + 3], [b, b + 3, b + 2], [b, b + 1, b + 3], [b, b + 2, b + 1]];
    let o = [0, 1, 2].map(|k| v.iter().map(|p| p[k]).sum::<f64>() / 4.0);
    if (vol_about(pos, &fs, o) > 0.0) != outward {
        for t in &mut fs {
            t.swap(1, 2);
        }
    }
    tris.extend(fs);
}

fn torus(pos: &mut Vec<V3>, tris: &mut Vec<[u32; 3]>, c: V3, rr: f64, r: f64, outward: bool) {
    let (nu, nv) = (16usize, 8usize);
    let base = pos.len() as u32;
    for i in 0..nu {
        let u = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
        for j in 0..nv {
            let v = 2.0 * std::f64::consts::PI * j as f64 / nv as f64;
            pos.push([c[0] + (rr + r * v.cos()) * u.cos(), c[1] + (rr + r * v.cos()) * u.sin(), c[2] + r * v.sin()]);
        }
    }
    for i in 0..nu {
        for j in 0..nv {
            let a = base + (i * nv + j) as u32;
            let b = base + (i * nv + (j + 1) % nv) as u32;
            let cc = base + (((i + 1) % nu) * nv + j) as u32;
            let d = base + (((i + 1) % nu) * nv + (j + 1) % nv) as u32;
            if outward {
                tris.push([a, cc, b]);
                tris.push([b, cc, d]);
            } else {
                tris.push([a, b, cc]);
                tris.push([b, d, cc]);
            }
        }
    }
}

/// open n x n quad sheet in the plane y = `y`
fn sheet(pos: &mut Vec<V3>, tris: &mut Vec<[u32; 3]>, y: f64, n: usize) {
    let base = pos.len() as u32;
    for i in 0..=n {
        for k in 0..=n {
            pos.push([i as f64 * 0.5, y, k as f64 * 0.5 + 0.01 * ((i * 7 + k * 3) % 5) as f64]);
        }
    }
    let id = |i: usize, k: usize| base + (i * (n + 1) + k) as u32;
    for i in 0..n {
        for k in 0..n {
            tris.push([id(i, k), id(i + 1, k), id(i + 1, k + 1)]);
            tris.push([id(i, k), id(i + 1, k + 1), id(i, k + 1)]);
        }
    }
}

fn labels(m: &TriMesh) -> (Vec<usize>, usize) {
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
    let lab = m.triangles.iter().map(|t| {
        let r = find(&mut p, t[0] as usize);
        let n = ids.len();
        *ids.entry(r).or_insert(n)
    });
    let lab: Vec<usize> = lab.collect();
    (lab, ids.len())
}

/// closed + consistently wound (every edge one forward and one backward use)
fn closed(fs: &[[u32; 3]]) -> bool {
    let mut e: std::collections::BTreeMap<(u32, u32), (i32, i32)> = Default::default();
    for t in fs {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            return false;
        }
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            let s = e.entry((x.min(y), x.max(y))).or_default();
            if x < y { s.0 += 1 } else { s.1 += 1 }
        }
    }
    !fs.is_empty() && e.values().all(|&(f, r)| f == 1 && r == 1)
}

/// Per ORIGINAL part: (input volume, output faces, output volume about the input vertex mean, output closed).
#[derive(Debug)]
struct Part {
    vin: f64,
    faces: usize,
    vout: f64,
    closed: bool,
}

fn census(input: &TriMesh, out: &TriMesh, alive: &[bool]) -> Vec<Part> {
    assert_eq!(alive.len(), input.n_faces());
    assert_eq!(alive.iter().filter(|&&a| a).count(), out.n_faces(), "face_alive matches the output");
    let (lab, n) = labels(input);
    let owners: Vec<usize> = (0..input.n_faces()).filter(|&f| alive[f]).map(|f| lab[f]).collect();
    (0..n)
        .map(|c| {
            let fin: Vec<[u32; 3]> = (0..input.n_faces()).filter(|&f| lab[f] == c).map(|f| input.triangles[f]).collect();
            let mut vs: Vec<u32> = fin.iter().flatten().copied().collect();
            vs.sort_unstable();
            vs.dedup();
            let o = [0, 1, 2].map(|k| vs.iter().map(|&v| input.positions[v as usize][k]).sum::<f64>() / vs.len() as f64);
            let fout: Vec<[u32; 3]> = out.triangles.iter().zip(&owners).filter(|(_, &w)| w == c).map(|(t, _)| *t).collect();
            Part { vin: vol_about(&input.positions, &fin, o), faces: fout.len(), vout: vol_about(&out.positions, &fout, o), closed: closed(&fout) }
        })
        .collect()
}

fn params(target: usize) -> DecimateParams {
    DecimateParams {
        target_faces: target,
        crease_deg: 60.0,
        crease_weight: 0.5,
        max_normal_turn_deg: 90.0,
        stall_recovery: true,
        zero_ties_by_length: true,
        stall_keep_components: true,
        ..Default::default()
    }
}

fn run(m: &TriMesh, p: &DecimateParams) -> (TriMesh, DecimateDetail, Vec<Part>) {
    let (d, _, det) = try_decimate_detailed(m, p).unwrap();
    let c = census(m, &d, &det.face_alive);
    (d, det, c)
}

/// every original closed part is present, closed, with its input sign and not (relatively) flat
fn assert_kept(tag: &str, c: &[Part]) {
    for (i, p) in c.iter().enumerate() {
        assert!(p.faces >= 4 && p.closed, "{tag}: part {i} lost or opened: {p:?} (all {c:?})");
        assert!(p.vout * p.vin.signum() > 1e-9 * p.vin.abs(), "{tag}: part {i} flat or inverted: {p:?} (all {c:?})");
    }
}

/// the library's own report agrees with the census (sign kept per part, counts)
fn assert_report(tag: &str, det: &DecimateDetail, c: &[Part]) {
    let rep = det.parts.as_ref().expect("parts report");
    let present = c.iter().filter(|p| p.faces > 0).count();
    let wrong = c.iter().filter(|p| p.faces > 0 && p.vout * p.vin.signum() <= 1e-9 * p.vin.abs()).count();
    assert_eq!(rep.closed_parts_out, present, "{tag}: {rep:?} vs {c:?}");
    assert_eq!(rep.closed_parts_out_sign_lost, wrong, "{tag}: {rep:?} vs {c:?}");
}

fn regular(o: V3, s: f64) -> [V3; 4] {
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]].map(|p| [o[0] + s * p[0], o[1] + s * p[1], o[2] + s * p[2]])
}

/// GPT-DC3v finding 1: far from the origin the world-origin determinants of a 0.1-unit tetrahedron cancel (the review
/// computed -3.26 instead of +1.67e-4); the report and the guard must use a part-local origin.
#[test]
fn dc3f_translated_tetrahedra_keep_their_true_sign() {
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    for k in 0..2 {
        let a = [1e6 + 3.0 * k as f64, 1e6, 1e6];
        let h = 0.1;
        tet(&mut pos, &mut tris, [a, [a[0] + h, a[1], a[2]], [a[0], a[1] + h, a[2]], [a[0], a[1], a[2] + h]], true);
    }
    let m = TriMesh::new(pos, tris);
    for target in [8usize, 4] {
        let tag = format!("translated tets @{target}");
        let (_, det, c) = run(&m, &params(target));
        for p in &c {
            assert!((p.vin - 0.1f64.powi(3) / 6.0).abs() < 1e-9, "{tag}: fixture volume {p:?}");
        }
        assert_kept(&tag, &c);
        assert_report(&tag, &det, &c);
    }
}

/// GPT-DC3v finding 2: two disjoint regular tetrahedra at a budget of 4. Strict pass 1's link check passes on a
/// tetrahedron edge and leaves two coincident opposite triangles per part (signed volume 0, budget "met").
#[test]
fn dc3f_two_tetrahedra_at_four_faces_are_not_flattened() {
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    tet(&mut pos, &mut tris, regular([0.0; 3], 1.0), true);
    tet(&mut pos, &mut tris, regular([8.0, 0.0, 0.0], 1.0), true);
    let m = TriMesh::new(pos, tris);
    let mut p = params(4);
    p.crease_weight = 0.0;
    p.max_normal_turn_deg = 180.0;
    let (d, det, c) = run(&m, &p);
    assert_kept("two tets @4", &c);
    assert_report("two tets @4", &det, &c);
    assert_eq!(d.n_faces(), 8, "no collapse of a tetrahedron keeps its volume");
}

/// Nested cavity: a big outward torus around a small INWARD torus (a hollow inside the solid; WT1-valid). The cavity
/// must stay a cavity (negative volume), not be skipped by the guard nor turned outward.
#[test]
fn dc3f_nested_cavity_keeps_its_orientation() {
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    torus(&mut pos, &mut tris, [0.0; 3], 10.0, 3.0, true);
    torus(&mut pos, &mut tris, [10.0, 0.0, 0.0], 1.0, 0.3, false);
    let m = TriMesh::new(pos, tris);
    let (_, det, c) = run(&m, &params(4));
    assert!(c[0].vin > 0.0 && c[1].vin < 0.0, "fixture: outer solid, inner cavity {c:?}");
    assert_kept("cavity @4", &c);
    assert_report("cavity @4", &det, &c);
}

/// GPT-DC3v finding 4: one open sheet disarms the global "closed stays closed" check for the whole mesh; each closed
/// part must still stay closed.
#[test]
fn dc3f_open_sheet_does_not_disarm_closure_of_closed_parts() {
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    for k in 0..3 {
        torus(&mut pos, &mut tris, [4.0 * k as f64, 0.0, 0.0], 1.0, 0.3, true);
    }
    sheet(&mut pos, &mut tris, 10.0, 6);
    let m = TriMesh::new(pos, tris);
    let (_, det, c) = run(&m, &params(4));
    assert_kept("tori + sheet @4", &c[..3]);
    let rep = det.parts.as_ref().unwrap();
    assert_eq!(rep.closed_parts_in, 3, "{rep:?}");
    assert_eq!(rep.closed_parts_out_closed, 3, "{rep:?}");
}

/// The output check ([`check_kept_parts`]) is independent of the loop: it sees a deleted part, an opened part, a part
/// turned inside out, f32 precision loss and output faces that cannot be traced to the input.
#[test]
fn dc3f_output_check_catches_each_failure() {
    use fymesher_core::decimate::{check_kept_parts, PartCensus};
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    torus(&mut pos, &mut tris, [0.0; 3], 1.0, 0.3, true);
    torus(&mut pos, &mut tris, [4.0, 0.0, 0.0], 1.0, 0.3, false); // a cavity-wound part counts by its own sign
    let m = TriMesh::new(pos.clone(), tris.clone());
    let census = PartCensus::of(&m.positions, &m.triangles);
    assert_eq!((census.n_parts(), census.guarded(0), census.guarded(1)), (2, true, true));
    assert!(census.volume[0] > 0.0 && census.volume[1] < 0.0, "{:?}", census.volume);
    let all = vec![true; m.n_faces()];
    assert_eq!(check_kept_parts(&census, &all, &m, false), Ok(2));
    assert_eq!(check_kept_parts(&census, &all, &m, true), Ok(2));
    // part 1 deleted
    let alive: Vec<bool> = (0..m.n_faces()).map(|f| f < 256).collect();
    let out = TriMesh::new(pos.clone(), tris[..256].to_vec());
    let e = check_kept_parts(&census, &alive, &out, false).unwrap_err();
    assert!(e.contains("closed part 1") && e.contains("no face left"), "{e}");
    // part 0 opened (one face gone)
    let alive: Vec<bool> = (0..m.n_faces()).map(|f| f != 7).collect();
    let out = TriMesh::new(pos.clone(), tris.iter().enumerate().filter(|(f, _)| *f != 7).map(|(_, t)| *t).collect());
    let e = check_kept_parts(&census, &alive, &out, false).unwrap_err();
    assert!(e.contains("closed part 0") && e.contains("no longer a closed surface"), "{e}");
    // part 0 inside out
    let flipped: Vec<[u32; 3]> = tris.iter().enumerate().map(|(f, t)| if f < 256 { [t[0], t[2], t[1]] } else { *t }).collect();
    let out = TriMesh::new(pos.clone(), flipped);
    let e = check_kept_parts(&census, &all, &out, false).unwrap_err();
    assert!(e.contains("closed part 0") && e.contains("inside out"), "{e}");
    // provenance mismatch
    let e = check_kept_parts(&census, &all[1..], &m, false).unwrap_err();
    assert!(e.contains("traced"), "{e}");
    // f32: a unit tetrahedron at 1e8 is exact in f64 and one point in f32
    let (mut p2, mut t2) = (Vec::new(), Vec::new());
    let a = [1e8; 3];
    tet(&mut p2, &mut t2, [a, [a[0] + 1.0, a[1], a[2]], [a[0], a[1] + 1.0, a[2]], [a[0], a[1], a[2] + 1.0]], true);
    let far = TriMesh::new(p2, t2);
    let cf = PartCensus::of(&far.positions, &far.triangles);
    assert!(cf.guarded(0), "{cf:?}");
    assert_eq!(check_kept_parts(&cf, &[true; 4], &far, false), Ok(1));
    let e = check_kept_parts(&cf, &[true; 4], &far, true).unwrap_err();
    assert!(e.contains("f32"), "{e}");
}

/// The driver refuses a flat closed part before the QEM and a part the f32 seam weld would drop after it (nothing
/// is returned to write); the guarded tori go through.
#[test]
fn dc3f_driver_fails_closed() {
    use fymesher_core::drivers::decimate::decimate_keep_components;
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    torus(&mut pos, &mut tris, [0.0; 3], 1.0, 0.3, true);
    let b = pos.len() as u32;
    pos.extend_from_slice(&[[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0]]);
    tris.extend_from_slice(&[[b, b + 1, b + 2], [b, b + 2, b + 1]]);
    let e = decimate_keep_components(TriMesh::new(pos, tris), 64, 60.0, 0.5, 90.0, false).unwrap_err().to_string();
    assert!(e.contains("flat") && e.contains("refused before decimating"), "{e}");

    // seam tetrahedron (corner copies 1 f64 ULP apart per face) + a tiny closed tetrahedron inside one f32 cell
    let corners = [[0.0f64, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let fsets = [[1usize, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    for (fi, f) in fsets.iter().enumerate() {
        let b = pos.len() as u32;
        for &c in f {
            let mut p = corners[c];
            for _ in 0..fi {
                p[0] = f64::from_bits(p[0].to_bits() + 1);
            }
            pos.push(p);
        }
        tris.push([b, b + 1, b + 2]);
    }
    let e9 = 1e-9;
    tet(&mut pos, &mut tris, [[5.0; 3], [5.0 + e9, 5.0, 5.0], [5.0, 5.0 + e9, 5.0], [5.0, 5.0, 5.0 + e9]], true);
    let e = decimate_keep_components(TriMesh::new(pos, tris), 4, 60.0, 0.5, 90.0, false).unwrap_err().to_string();
    assert!(e.contains("closed part") && e.contains("nothing written"), "{e}");

    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    for k in 0..3 {
        torus(&mut pos, &mut tris, [4.0 * k as f64, 0.0, 0.0], 1.0, 0.3, true);
    }
    let (out, rep, chk) = decimate_keep_components(TriMesh::new(pos, tris), 4, 60.0, 0.5, 90.0, true).unwrap();
    assert_eq!((chk.precision, chk.parts_checked), ("f32", 3));
    assert_eq!((rep.closed_parts_out, rep.closed_parts_out_closed, rep.closed_parts_out_sign_lost), (3, 3, 0), "{rep:?}");
    assert!(out.mesh.n_faces() > 4);
}
