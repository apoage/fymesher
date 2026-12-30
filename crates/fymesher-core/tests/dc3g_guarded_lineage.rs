//! FYM-DC3g: `decimate_keep_components` checks the parts the decimator ACTUALLY guarded (after its f32 seam weld)
//! at the precision the output is written with, and closure by POSITION, not only by index. Cases from review
//! GPT-DC3fr: (1) a part that is open before the seam weld and closed after it, written flat as f32 (GLB); the same
//! seam with a flat welded part (bypassed the pre-weld flat veto); (2) two disjoint tetrahedra that share a whole
//! edge once rounded to f32, and the same with an unrelated open face. Controls: no seam, a safe seam, a pinch vertex
//! (two parts sharing one corner position is not an edge collision), a pre-weld closed part the weld changes.
//!
//! Every accepted output is re-read here with an INDEPENDENT census: own f32/f64 position weld, own closure and
//! signed-volume sums (not the crate's `PartCensus` / `check_kept_parts`).

use fymesher_core::decimate::{check_kept_parts, PartCensus};
use fymesher_core::drivers::decimate::decimate_keep_components;
use fymesher_core::TriMesh;

type V3 = [f64; 3];

const Z: f64 = 100_000_000.0;

fn vol6(a: V3, b: V3, c: V3) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// tetrahedron over vertex ids `v` (already in `pos`), wound outward
fn tet_idx(pos: &[V3], tris: &mut Vec<[u32; 3]>, v: [u32; 4]) {
    let mut fs = vec![[v[1], v[2], v[3]], [v[0], v[3], v[2]], [v[0], v[1], v[3]], [v[0], v[2], v[1]]];
    let o = [0, 1, 2].map(|k| v.iter().map(|&i| pos[i as usize][k]).sum::<f64>() / 4.0);
    let s = |p: V3| [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
    let vol: f64 = fs.iter().map(|t| vol6(s(pos[t[0] as usize]), s(pos[t[1] as usize]), s(pos[t[2] as usize]))).sum();
    if vol < 0.0 {
        for t in &mut fs {
            t.swap(1, 2);
        }
    }
    tris.extend(fs);
}

fn tet(pos: &mut Vec<V3>, tris: &mut Vec<[u32; 3]>, c: [V3; 4]) {
    let b = pos.len() as u32;
    pos.extend_from_slice(&c);
    tet_idx(pos, tris, [b, b + 1, b + 2, b + 3]);
}

/// GPT-DC3fr case 1: tetrahedron A B C D at height `z` (D one unit higher when `lift`), faces BCD ADC ABD ACB; the
/// first face uses a copy D' of D one f64 ULP away on x (same f32 point): index-open, closed after the f32 seam weld.
fn seam_tet(z: f64, lift: bool) -> TriMesh {
    let dz = if lift { z + 1.0 } else { z };
    let a = [1.0, 1.0, z];
    let b = [2.0, 1.0, z];
    let c = [1.0, 2.0, z];
    let d = [2.0, 2.0, dz];
    let d2 = [f64::from_bits(2.0f64.to_bits() + 1), 2.0, dz];
    assert_eq!(d2[0] as f32, 2.0f32);
    assert_ne!(d2[0], 2.0);
    let pos = vec![a, b, c, d, d2];
    let tris = vec![[1, 2, 4], [0, 3, 2], [0, 1, 3], [0, 2, 1]];
    TriMesh::new(pos, tris)
}

/// the same tetrahedron with D everywhere (no seam)
fn plain_tet(z: f64) -> TriMesh {
    let m = seam_tet(z, true);
    TriMesh::new(m.positions[..4].to_vec(), vec![[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
}

/// GPT-DC3fr case 2: two disjoint tetrahedra whose edges A B and A' B' are 1 apart in f64 and one f32 edge at 1e8
fn edge_twins() -> TriMesh {
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    tet(&mut pos, &mut tris, [[0.0, 0.0, Z], [1.0, 0.0, Z], [0.0, 1.0, Z], [0.0, 0.0, Z + 16.0]]);
    tet(&mut pos, &mut tris, [[0.0, 0.0, Z - 1.0], [1.0, 0.0, Z - 1.0], [0.0, -1.0, Z - 1.0], [0.0, 0.0, Z - 16.0]]);
    assert_eq!((Z - 1.0) as f32, Z as f32);
    TriMesh::new(pos, tris)
}

/// Independent re-read: weld positions at `f32` or exact `f64`, then per vertex-connected part (of the welded index
/// topology): closed (every edge one forward + one backward use, no degenerate face) and its signed volume.
fn reread(m: &TriMesh, f32_positions: bool) -> Vec<(bool, f64)> {
    let key = |p: V3| -> [u64; 3] {
        p.map(|x| {
            let x = if f32_positions { x as f32 as f64 } else { x };
            if x == 0.0 {
                0
            } else {
                x.to_bits()
            }
        })
    };
    let mut ids = std::collections::BTreeMap::new();
    let mut wpos = Vec::new();
    let remap: Vec<u32> = m
        .positions
        .iter()
        .map(|&p| {
            let k = key(p);
            let n = ids.len() as u32;
            *ids.entry(k).or_insert_with(|| {
                wpos.push(k.map(f64::from_bits));
                n
            })
        })
        .collect();
    let t: Vec<[u32; 3]> = m.triangles.iter().map(|t| t.map(|v| remap[v as usize])).collect();
    let mut par: Vec<usize> = (0..wpos.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for f in &t {
        for k in 0..2 {
            let (a, b) = (find(&mut par, f[k] as usize), find(&mut par, f[k + 1] as usize));
            if a != b {
                par[a.max(b)] = a.min(b);
            }
        }
    }
    let mut lab = std::collections::BTreeMap::new();
    let fl: Vec<usize> = t
        .iter()
        .map(|f| {
            let r = find(&mut par, f[0] as usize);
            let n = lab.len();
            *lab.entry(r).or_insert(n)
        })
        .collect();
    let n = lab.len();
    let mut ok = vec![true; n];
    let mut vol = vec![0.0f64; n];
    let mut e: std::collections::BTreeMap<(u32, u32), Vec<(usize, bool)>> = Default::default();
    for (fi, f) in t.iter().enumerate() {
        let c = fl[fi];
        if f[0] == f[1] || f[1] == f[2] || f[0] == f[2] {
            ok[c] = false;
            continue;
        }
        // about one fixed point of the mesh (a closed part's volume does not depend on it; no 1e8 cancellation)
        let o = wpos[0];
        let r = |v: u32| -> V3 { [0, 1, 2].map(|k| wpos[v as usize][k] - o[k]) };
        vol[c] += vol6(r(f[0]), r(f[1]), r(f[2])) / 6.0;
        for k in 0..3 {
            let (x, y) = (f[k], f[(k + 1) % 3]);
            e.entry((x.min(y), x.max(y))).or_default().push((c, x < y));
        }
    }
    for uses in e.values() {
        if !(uses.len() == 2 && uses[0].0 == uses[1].0 && uses[0].1 != uses[1].1) {
            for u in uses {
                ok[u.0] = false;
            }
        }
    }
    ok.into_iter().zip(vol).collect()
}

/// Case 1: open before the seam weld, closed (guarded) after it, flat once written as f32: refused for a GLB; an OBJ
/// (exact f64) keeps it, and the JSON-side counts say the part was checked as a WELDED part, not as an input part.
#[test]
fn dc3g_preweld_open_guarded_closed_f32_flat_is_refused() {
    let m = seam_tet(Z, true);
    let c = PartCensus::of(&m.positions, &m.triangles);
    assert_eq!((c.n_parts(), c.closed[0]), (1, false), "index-open before the weld: {c:?}");
    let e = decimate_keep_components(m.clone(), 4, 60.0, 0.5, 90.0, true).unwrap_err().to_string();
    assert!(e.contains("seam weld") && e.contains("f32") && e.contains("nothing written"), "{e}");

    let (out, rep, chk) = decimate_keep_components(m, 4, 60.0, 0.5, 90.0, false).unwrap();
    assert_eq!(chk.parts_checked, 0, "no closed part before the weld: {chk:?}");
    let w = chk.seam_weld.as_ref().expect("the seam weld ran and is reported");
    assert_eq!((w.faces_dropped, w.parts, w.closed_parts, w.parts_checked), (0, 1, 1, 1), "{chk:?}");
    assert_eq!(rep.closed_parts_in, w.parts_checked, "the report counts the parts the check verified: {rep:?}");
    assert_eq!((rep.closed_parts_out_closed, rep.closed_parts_out_sign_lost), (1, 0), "{rep:?}");
    let rr = reread(&out.mesh, false);
    assert_eq!(rr.len(), 1);
    assert!(rr[0].0 && rr[0].1 > 0.0, "{rr:?}");
    // the independent f32 re-read confirms what the refusal prevented: flat
    let rr32 = reread(&out.mesh, true);
    assert!(rr32[0].1.abs() < 1e-9, "{rr32:?}");
}

/// Case 1, flat variant: D at the base height, so the WELDED part is closed and flat; the pre-weld flat veto never saw
/// a closed part. Refused before decimating, at either precision.
#[test]
fn dc3g_part_flat_after_the_seam_weld_is_refused() {
    for f32_out in [false, true] {
        let e = decimate_keep_components(seam_tet(Z, false), 4, 60.0, 0.5, 90.0, f32_out).unwrap_err().to_string();
        assert!(e.contains("flat") && e.contains("after the f32 seam weld") && e.contains("refused before decimating"), "{e}");
    }
}

/// Control: the same tetrahedron without a seam: an input part, refused at f32, kept as f64, no seam report.
#[test]
fn dc3g_no_seam_control() {
    let e = decimate_keep_components(plain_tet(Z), 4, 60.0, 0.5, 90.0, true).unwrap_err().to_string();
    assert!(e.contains("closed part 0 of the input") && e.contains("f32"), "{e}");
    assert!(!e.contains("seam weld"), "{e}");
    let (_, rep, chk) = decimate_keep_components(plain_tet(Z), 4, 60.0, 0.5, 90.0, false).unwrap();
    assert_eq!((chk.parts_checked, chk.parts_position_checked), (1, 1), "{chk:?}");
    assert!(chk.seam_weld.is_none(), "{chk:?}");
    assert_eq!(rep.closed_parts_in, 1);
}

/// Control: a safe seam (near the origin) is welded, guarded and kept at f32; the independent f32 re-read is one
/// closed outward part.
#[test]
fn dc3g_safe_seam_control_is_kept_at_f32() {
    let (out, rep, chk) = decimate_keep_components(seam_tet(0.0, true), 4, 60.0, 0.5, 90.0, true).unwrap();
    assert_eq!(chk.precision, "f32");
    let w = chk.seam_weld.as_ref().expect("seam weld");
    assert_eq!((chk.parts_checked, w.parts_checked), (0, 1), "{chk:?}");
    assert_eq!(rep.closed_parts_in, 1);
    let rr = reread(&out.mesh, true);
    assert_eq!(rr.len(), 1, "{rr:?}");
    assert!(rr[0].0 && rr[0].1 > 0.0, "{rr:?}");
}

/// Case 2: index-closed, sign-keeping, yet the f32 positions make one edge with four faces: refused for f32, kept
/// for f64 (two parts, distinct positions).
#[test]
fn dc3g_f32_edge_collision_between_parts_is_refused() {
    let m = edge_twins();
    let e = decimate_keep_components(m.clone(), 8, 60.0, 0.5, 90.0, true).unwrap_err().to_string();
    assert!(e.contains("position") && e.contains("f32") && e.contains("nothing written"), "{e}");
    let (out, _, chk) = decimate_keep_components(m, 8, 60.0, 0.5, 90.0, false).unwrap();
    assert_eq!((chk.parts_checked, chk.parts_position_checked), (2, 2), "{chk:?}");
    let rr = reread(&out.mesh, false);
    assert_eq!(rr.len(), 2, "{rr:?}");
    assert!(rr.iter().all(|&(ok, v)| ok && v > 0.0), "{rr:?}");
    // the independent f32 re-read sees what was refused: the two parts merge over a 4-face edge
    let rr32 = reread(&out.mesh, true);
    assert!(rr32.iter().any(|&(ok, _)| !ok), "{rr32:?}");
}

/// Case 2, mixed: a closed tetrahedron and an unrelated open triangle whose edge lands on the tetrahedron's edge in
/// f32 (three faces on one edge). The open face is not guarded; the closed part it collides with is.
#[test]
fn dc3g_f32_edge_collision_with_an_open_face_is_refused() {
    let (mut pos, mut tris) = (Vec::new(), Vec::new());
    tet(&mut pos, &mut tris, [[0.0, 0.0, Z], [1.0, 0.0, Z], [0.0, 1.0, Z], [0.0, 0.0, Z + 16.0]]);
    let b = pos.len() as u32;
    pos.extend_from_slice(&[[0.0, 0.0, Z - 1.0], [1.0, 0.0, Z - 1.0], [0.0, -5.0, Z - 64.0]]);
    tris.push([b, b + 1, b + 2]);
    let m = TriMesh::new(pos, tris);
    let e = decimate_keep_components(m.clone(), 5, 60.0, 0.5, 90.0, true).unwrap_err().to_string();
    assert!(e.contains("closed part 0") && e.contains("position"), "{e}");
    let (_, _, chk) = decimate_keep_components(m, 5, 60.0, 0.5, 90.0, false).unwrap();
    assert_eq!(chk.parts_checked, 1, "{chk:?}");
}

/// Positive control: two tetrahedra sharing one vertex (a pinch: split into two copies at one position) share a
/// corner, not an edge: kept at f32, two closed outward parts in the independent re-read.
#[test]
fn dc3g_pinch_copies_sharing_one_corner_are_kept() {
    let pos = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ];
    let mut tris = Vec::new();
    tet_idx(&pos, &mut tris, [0, 1, 2, 3]);
    tet_idx(&pos, &mut tris, [0, 4, 5, 6]);
    let (out, rep, chk) = decimate_keep_components(TriMesh::new(pos, tris), 8, 60.0, 0.5, 90.0, true).unwrap();
    assert_eq!((chk.parts_checked, chk.parts_position_checked), (2, 2), "{chk:?}");
    assert_eq!((rep.closed_parts_in, rep.closed_parts_out_closed), (2, 2), "{rep:?}");
    let rr = reread(&out.mesh, true);
    assert!(rr.iter().all(|&(ok, v)| ok && v > 0.0), "{rr:?}");
}

/// A closed input part that the seam weld changes (here: all its faces collapse in one f32 cell) has no unambiguous
/// welded counterpart: refused before decimating, naming the weld.
#[test]
fn dc3g_closed_part_changed_by_the_seam_weld_is_refused_as_ambiguous() {
    let mut m = seam_tet(0.0, true);
    let (mut pos, mut tris) = (std::mem::take(&mut m.positions), std::mem::take(&mut m.triangles));
    let e9 = 1e-9;
    tet(&mut pos, &mut tris, [[5.0; 3], [5.0 + e9, 5.0, 5.0], [5.0, 5.0 + e9, 5.0], [5.0, 5.0, 5.0 + e9]]);
    let e = decimate_keep_components(TriMesh::new(pos, tris), 4, 60.0, 0.5, 90.0, false).unwrap_err().to_string();
    assert!(e.contains("seam weld") && e.contains("ambiguous") && e.contains("nothing written"), "{e}");
}

/// The output check itself: closure by position at the checked precision (direct call, no decimation).
#[test]
fn dc3g_output_check_requires_position_closure() {
    let m = edge_twins();
    let c = PartCensus::of(&m.positions, &m.triangles);
    assert_eq!(c.pos_closed, vec![true, true], "exact positions are clean");
    let all = vec![true; m.n_faces()];
    assert_eq!(check_kept_parts(&c, &all, &m, false), Ok(2));
    let e = check_kept_parts(&c, &all, &m, true).unwrap_err();
    assert!(e.contains("position") && e.contains("f32"), "{e}");
    // a part that already collides by position in the input is not newly broken: not required
    let mut p = m.positions.clone();
    for q in p.iter_mut().skip(4) {
        if q[2] == Z - 1.0 && q[1] == 0.0 {
            q[2] = Z;
        }
    }
    let touching = TriMesh::new(p, m.triangles.clone());
    let ct = PartCensus::of(&touching.positions, &touching.triangles);
    assert_eq!(ct.pos_closed, vec![false, false], "{ct:?}");
    assert_eq!(check_kept_parts(&ct, &all, &touching, true), Ok(2));
}

// ---- FYM-DC3h (review GPT-DC3gr finding 1): a guarded face must not be degenerate at the written precision even when
// its three corners stay distinct positions (zero area by collinearity, not by a repeated key).

/// GPT-DC3gr repro: tetrahedron A B C D at y = Z with face ACB split around E: faces BCD ADC ABD ACE CBE BAE. `e` is
/// E, `cy` the y of C. With E = (1, Z + 1, 0) E rounds in f32 to (1, Z, 0), strictly between A and B: BAE has zero
/// area as f32, all corners distinct, every edge still balanced, positive volume.
fn split_tet(e: V3, cy: f64) -> TriMesh {
    let pos = vec![[0.0, Z, 0.0], [2.0, Z, 0.0], [0.0, cy, 0.0], [0.0, Z, 16.0], e];
    TriMesh::new(pos, vec![[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 4], [2, 1, 4], [1, 0, 4]])
}

/// independent: number of faces whose corners (rounded to f32 when asked) span zero area: exact cross product of the
/// edge vectors (small integers here, so the f64 products are exact)
fn zero_area_faces(m: &TriMesh, f32_positions: bool) -> usize {
    let q = |v: u32| m.positions[v as usize].map(|x| if f32_positions { x as f32 as f64 } else { x });
    m.triangles
        .iter()
        .filter(|t| {
            let (a, b, c) = (q(t[0]), q(t[1]), q(t[2]));
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let x = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
            x == [0.0, 0.0, 0.0]
        })
        .count()
}

/// distinct f32 corner keys of every face (not the repeated-key case DC3g already refused)
fn f32_corners_distinct(m: &TriMesh) -> bool {
    m.triangles.iter().all(|t| {
        let k = t.map(|v| m.positions[v as usize].map(|x| (x as f32).to_bits()));
        k[0] != k[1] && k[1] != k[2] && k[0] != k[2]
    })
}

#[test]
fn dc3h_f32_collinear_face_is_refused_obj_is_kept() {
    let m = split_tet([1.0, Z + 1.0, 0.0], Z + 16.0);
    assert_eq!((Z + 1.0) as f32, Z as f32, "E rounds onto the line A B");
    assert_eq!(zero_area_faces(&m, false), 0, "the f64 input has no degenerate face");
    assert_eq!(zero_area_faces(&m, true), 1, "as f32 face BAE has zero area");
    assert!(f32_corners_distinct(&m), "no repeated corner key as f32");
    let rr32 = reread(&m, true);
    assert_eq!(rr32.len(), 1);
    assert!(rr32[0].0 && rr32[0].1 > 0.0, "balanced edges and positive volume as f32 (what DC3g checked): {rr32:?}");

    let e = decimate_keep_components(m.clone(), 6, 60.0, 0.5, 90.0, true).unwrap_err().to_string();
    assert!(e.contains("zero area") && e.contains("f32") && e.contains("nothing written"), "{e}");

    let (out, _rep, chk) = decimate_keep_components(m, 6, 60.0, 0.5, 90.0, false).unwrap();
    assert_eq!((chk.parts_checked, chk.parts_position_checked), (1, 1), "{chk:?}");
    assert!(chk.seam_weld.is_none(), "{chk:?}");
    assert_eq!(out.mesh.n_faces(), 6);
    assert_eq!(zero_area_faces(&out.mesh, false), 0, "f64 output: no zero-area face");
    let rr = reread(&out.mesh, false);
    assert!(rr.len() == 1 && rr[0].0 && rr[0].1 > 0.0, "{rr:?}");
}

/// Near-neighbour control at the written precision: E = (1, Z + 8, 0) is an f32 point off the line A B (C raised to
/// Z + 32 so E stays inside A C B): kept as f32, no zero-area face once rounded.
#[test]
fn dc3h_f32_safe_split_control_is_kept() {
    let m = split_tet([1.0, Z + 8.0, 0.0], Z + 32.0);
    assert_eq!((Z + 8.0) as f32 as f64, Z + 8.0);
    assert_eq!(zero_area_faces(&m, true), 0);
    let (out, _rep, chk) = decimate_keep_components(m, 6, 60.0, 0.5, 90.0, true).unwrap();
    assert_eq!((chk.precision, chk.parts_checked, chk.parts_position_checked), ("f32", 1, 1), "{chk:?}");
    assert_eq!(zero_area_faces(&out.mesh, true), 0, "f32 output: no zero-area face");
    let rr = reread(&out.mesh, true);
    assert!(rr.len() == 1 && rr[0].0 && rr[0].1 > 0.0, "{rr:?}");
}

/// The area requirement is per part and only for parts nondegenerate in the input (like the DC3g position closure):
/// an input whose E already lies on A B in f64 is not newly broken; position-key closure is still required for it.
#[test]
fn dc3h_zero_area_present_in_the_input_is_not_required() {
    let m = split_tet([1.0, Z, 0.0], Z + 16.0);
    assert_eq!(zero_area_faces(&m, false), 1);
    let c = PartCensus::of(&m.positions, &m.triangles);
    assert!(c.guarded(0), "{c:?}");
    assert_eq!(c.pos_closed, vec![true], "keys and edges are clean: the key check stays required");
    assert_eq!(c.pos_nondegenerate, vec![false], "{c:?}");
    let all = vec![true; m.n_faces()];
    assert_eq!(check_kept_parts(&c, &all, &m, true), Ok(1));
    assert_eq!(check_kept_parts(&c, &all, &m, false), Ok(1));
    // the f64-clean input checked against an f32 output: refused; against itself at f64: kept
    let clean = split_tet([1.0, Z + 1.0, 0.0], Z + 16.0);
    let cc = PartCensus::of(&clean.positions, &clean.triangles);
    assert_eq!((cc.pos_closed.clone(), cc.pos_nondegenerate.clone()), (vec![true], vec![true]), "{cc:?}");
    assert_eq!(check_kept_parts(&cc, &all, &clean, false), Ok(1));
    let e = check_kept_parts(&cc, &all, &clean, true).unwrap_err();
    assert!(e.contains("zero area") && e.contains("f32"), "{e}");
}
