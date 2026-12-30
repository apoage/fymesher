//! FYM-A2v validation & red-first regression tests:
//! - D1: FP-permutation degeneracy split (degenerate face 0 preceding live twin face 1 on the same vertex triple)
//!   must carry face 1's wedges & material, not face 0's (requires exact face-origin threading through clean_pass).
//! - D2: Zero-area UV triangles on hole-fill caps must be counted and recorded in `WedgeAttrs::notes`.
//! - Attack vectors: duplicate faces (same & opposite orientation with differing UVs/materials), post-weld duplicates,
//!   orientation flips (visibility & fix_orientation), weld-collapsed degenerates, hole fills across UV seams, and
//!   material-table identity (name + base_color, killing shift-by-one mutants on both `material` and `materials`).

use fymesher_core::attrs::clean::*;
use fymesher_core::attrs::*;
use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::mesh::TriMesh;
use fymesher_core::primitives::icosphere;
use std::collections::{BTreeMap, BTreeSet};

fn mat(name: &str, r: f32) -> MatRef {
    MatRef { name: Some(name.into()), base_color: Some([r, 0.5, 0.5, 1.0]) }
}

fn bits2(u: [f32; 2]) -> [u32; 2] {
    u.map(f32::to_bits)
}

fn pk(p: [f64; 3]) -> [i64; 3] {
    p.map(|x| (x * 1e6).round() as i64)
}

/// D1 red-first: Face 0 `[0,1,2]` has `norm(cross(b-a, c-a)) = 9.9868e-15 < 1e-14` (dropped as degenerate by
/// `clean_pass::face_nc`), while Face 1 `[1,2,0]` has `1.0011e-14 >= 1e-14` (kept by `clean_pass`).
/// After-the-fact sorted-vertex-triple matching stole Face 0's poison wedges and material for Face 1.
#[test]
fn d1_degen_fp_permutation_twin_keeps_live_face_wedges() {
    let a = [0.1, 0.2, 0.3];
    let b = [1.1, 0.5, 0.7];
    let c = [0.6, 0.35000000000000925, 0.4999999999999997];
    let d = [0.0, 2.0, 0.0];
    let e = [1.0, 2.0, 0.0];
    let f = [0.0, 3.0, 0.0];
    let m = TriMesh::new(vec![a, b, c, d, e, f], vec![[0, 1, 2], [1, 2, 0], [3, 4, 5]]);
    let w = WedgeAttrs {
        uv0: vec![
            // Face 0 (degenerate in clean_pass): poison UVs
            [0.11, 0.12], [0.13, 0.14], [0.15, 0.16],
            // Face 1 (non-degenerate live twin): expected UVs
            [0.71, 0.72], [0.81, 0.82], [0.91, 0.92],
            // Face 2 (anchor)
            [0.20, 0.30], [0.40, 0.50], [0.60, 0.70],
        ],
        normal: vec![
            [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
        ],
        color0: vec![
            [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0],
        ],
        material: vec![0, 1, 2],
        materials: vec![mat("degen_poison", 0.1), mat("live_twin", 0.5), mat("other", 0.9)],
        notes: vec![],
        ..Default::default()
    };
    let p = CleanParams { strip: false, strip_after_seal: false, seal: false, passes: 1, ..Default::default() };
    let (out, rep, ow) = clean_attrs(&m, &w, &p, &|_| {}).unwrap();
    assert_eq!(rep.passes[0].degenerate, 1, "face 0 must be dropped as degenerate");
    assert_eq!(out.n_faces(), 2, "face 1 and face 2 survive");

    // Find the surviving triangle on {a, b, c} (face 0 of output) and verify every corner matches Face 1!
    let live_key = {
        let mut k = [pk(a), pk(b), pk(c)];
        k.sort_unstable();
        k
    };
    let g = (0..out.n_faces())
        .find(|&fi| {
            let mut k = out.triangles[fi].map(|v| pk(out.positions[v as usize]));
            k.sort_unstable();
            k == live_key
        })
        .expect("live twin face must survive");
    let src_pos = [pk(b), pk(c), pk(a)]; // Face 1 corners [0, 1, 2] = [b, c, a]
    for c_i in 0..3 {
        let q = pk(out.positions[out.triangles[g][c_i] as usize]);
        let sc = src_pos.iter().position(|&sp| sp == q).unwrap();
        assert_eq!(bits2(ow.uv0[3 * g + c_i]), bits2(w.uv0[3 + sc]), "corner {c_i} must carry Face 1 UV, not Face 0");
        assert_eq!(ow.normal[3 * g + c_i], w.normal[3 + sc], "corner {c_i} normal");
        assert_eq!(ow.color0[3 * g + c_i], w.color0[3 + sc], "corner {c_i} color0");
    }
    assert_eq!(ow.materials[ow.material[g] as usize], mat("live_twin", 0.5), "material name & base_color must be live_twin");
    ow.validate(out.n_faces()).unwrap();
}

/// D2 red-first: Hole-fill caps whose copied corner UVs produce zero-area UV triangles must be counted and recorded
/// explicitly in `WedgeAttrs::notes` (both on Liepa DP collinear-UV caps and on multi-pass clean).
#[test]
fn d2_hole_fill_zero_area_uv_triangles_are_counted_and_noted() {
    // Open cube missing top face (z=1: vertices 4,5,6,7); top-rim vertices all lie on UV line v=1.0,
    // so both fill triangles on the top cap have exact UV area 0, plus a UV seam at vertex 4.
    let verts = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
    ];
    let c_tris: [[usize; 3]; 10] = [
        [0, 2, 1], [0, 3, 2], // bottom
        [0, 1, 5], [0, 5, 4], // front
        [1, 2, 6], [1, 6, 5], // right
        [2, 3, 7], [2, 7, 6], // back
        [3, 0, 4], [3, 4, 7], // left
    ];
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut w = WedgeAttrs { materials: vec![mat("lower", 0.2), mat("upper", 0.8)], ..Default::default() };
    for (fi, t) in c_tris.iter().enumerate() {
        let base = pos.len() as u32;
        for &vi in t {
            let p = verts[vi];
            pos.push(p);
            let uv = if vi == 4 && fi >= 8 {
                [1.0f32, 1.0] // UV seam on top-rim vertex 4
            } else {
                [0.25 * (vi % 4) as f32, if p[2] > 0.5 { 1.0 } else { 0.0 }]
            };
            w.uv0.push(uv);
            w.normal.push([0.0, 0.0, 1.0]);
            w.color0.push([0.1 * fi as f32, 0.5, 0.5, 1.0]);
        }
        tris.push([base, base + 1, base + 2]);
        w.material.push(u32::from(fi >= 5));
    }
    let m = TriMesh::new(pos, tris);
    let (out, _rep, ow) = clean_attrs(&m, &w, &CleanParams::default(), &|_| {}).unwrap();
    assert_eq!(out.n_faces(), 12, "10 kept + 2 cap fill faces");
    assert!(
        ow.notes.iter().any(|n| n.contains("2 of 2 hole-fill face(s) have zero-area UV triangles")),
        "expected zero-area UV fill note, got {:?}",
        ow.notes
    );
    // Seam at vertex 4 must survive on the kept faces
    let seam_p = pk([0.0, 0.0, 1.0]);
    let uvs_at_4: BTreeSet<[u32; 2]> = (0..out.n_faces())
        .flat_map(|f| (0..3).map(move |c| (f, c)))
        .filter(|&(f, c)| pk(out.positions[out.triangles[f][c] as usize]) == seam_p)
        .map(|(f, c)| bits2(ow.uv0[3 * f + c]))
        .collect();
    assert!(uvs_at_4.contains(&bits2([0.0, 1.0])) && uvs_at_4.contains(&bits2([1.0, 1.0])), "UV seam at hole rim must survive");
    // Material names & base colours follow kept faces (kills shift-by-one mutant on `materials`)
    assert_eq!(ow.materials, w.materials);
    ow.validate(out.n_faces()).unwrap();
}

/// Attack vectors: opposite-orientation duplicates (inward lower index kept & flipped, outward higher index dropped),
/// post-weld duplicates (1e-8 offset), `fix_orientation` flips on an open sheet, and full material-entry verification
/// (name + base_color) so shifting either `material` or `materials` by one turns red.
#[test]
fn attack_duplicates_post_weld_fix_orientation_and_material_table_identity() {
    let s = icosphere(1.0, 2);
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut w = WedgeAttrs {
        materials: vec![mat("north", 0.2), mat("south", 0.6), mat("poison_dup", 0.9)],
        ..Default::default()
    };
    for (fi, t) in s.triangles.iter().enumerate() {
        let base = pos.len() as u32;
        let zc: f64 = t.iter().map(|&v| s.positions[v as usize][2]).sum::<f64>() / 3.0;
        // Invert first 12 faces so the lower-index face is inward; we append outward twins below.
        let ord = if fi < 12 { [t[0], t[2], t[1]] } else { *t };
        for (c, &v) in ord.iter().enumerate() {
            let p = s.positions[v as usize];
            pos.push(p);
            w.uv0.push([(fi as f32 + 0.1 * c as f32) * 0.001, (p[2] as f32 + 1.0) * 0.5]);
            w.normal.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            w.color0.push([(fi % 5) as f32 * 0.2, c as f32 * 0.3, 0.5, 1.0]);
        }
        tris.push([base, base + 1, base + 2]);
        w.material.push(u32::from(zc < 0.0));
    }
    // Append 12 outward twins (6 exact, 6 perturbed by 1e-8 so identical only after weld_grid) with poison attrs/mat 2
    for fi in 0..12 {
        let t = s.triangles[fi];
        let base = pos.len() as u32;
        let eps = if fi < 6 { 0.0 } else { 1e-8 };
        for &v in &t {
            let p = s.positions[v as usize];
            pos.push([p[0] + eps, p[1] - eps, p[2] + eps]);
            w.uv0.push([0.99, 0.99]);
            w.normal.push([0.0, 0.0, -1.0]);
            w.color0.push([1.0, 0.0, 1.0, 1.0]);
        }
        tris.push([base, base + 1, base + 2]);
        w.material.push(2);
    }
    let m = TriMesh::new(pos, tris);
    let (out, rep, ow) = clean_attrs(&m, &w, &CleanParams::default(), &|_| {}).unwrap();
    let (plain, _) = clean(&m, &CleanParams::default(), &|_| {});
    assert_eq!((&plain.positions, &plain.triangles), (&out.positions, &out.triangles));
    assert_eq!(out.n_faces(), s.n_faces());
    assert_eq!(rep.passes[0].duplicate, 12);

    // Every surviving face must match the LOWER-index face (0..s.n_faces()), with flipped corners swapped and
    // material name+base_color strictly matching "north"/"south" (never "poison_dup" and never shifted).
    let mut by_key: BTreeMap<[[i64; 3]; 3], usize> = BTreeMap::new();
    for fi in 0..s.n_faces() {
        let mut k = m.triangles[fi].map(|v| pk(m.positions[v as usize]));
        k.sort_unstable();
        by_key.insert(k, fi);
    }
    for g in 0..out.n_faces() {
        let mut k = out.triangles[g].map(|v| pk(out.positions[v as usize]));
        k.sort_unstable();
        let fi = by_key[&k];
        let sp = m.triangles[fi].map(|v| pk(m.positions[v as usize]));
        let perm: Vec<usize> = (0..3).map(|c| sp.iter().position(|&q| q == pk(out.positions[out.triangles[g][c] as usize])).unwrap()).collect();
        // FYM-A4: a flipped face (odd corner permutation) carries the negated normal
        let odd = [[0, 2, 1], [2, 1, 0], [1, 0, 2]].iter().any(|p| p[..] == perm[..]);
        for (c, &sc) in perm.iter().enumerate() {
            assert_eq!(bits2(ow.uv0[3 * g + c]), bits2(w.uv0[3 * fi + sc]));
            let sn = w.normal[3 * fi + sc];
            assert_eq!(ow.normal[3 * g + c], if odd { [-sn[0], -sn[1], -sn[2]] } else { sn });
            assert_eq!(ow.color0[3 * g + c], w.color0[3 * fi + sc]);
        }
        assert_eq!(
            ow.materials[ow.material[g] as usize],
            w.materials[w.material[fi] as usize],
            "material table entry (name + base_color) must not shift"
        );
    }

    // Open sheet with inverted faces triggers `fix_orientation` flips: verify exact corner swap!
    let mut gpos = Vec::new();
    let mut gtris = Vec::new();
    let n = 4usize;
    for iy in 0..=n {
        for ix in 0..=n {
            gpos.push([ix as f64, iy as f64, 0.05 * ((ix + iy) as f64).sin()]);
        }
    }
    for iy in 0..n {
        for ix in 0..n {
            let v00 = (iy * (n + 1) + ix) as u32;
            let v10 = v00 + 1;
            let v01 = v00 + (n + 1) as u32;
            let v11 = v01 + 1;
            let t1 = if (ix + iy) % 3 == 0 { [v00, v11, v10] } else { [v00, v10, v11] };
            gtris.push(t1);
            gtris.push([v00, v11, v01]);
        }
    }
    let nf = gtris.len();
    let gw = WedgeAttrs {
        uv0: (0..3 * nf).map(|i| [i as f32 * 0.01, (i % 3) as f32 * 0.25]).collect(),
        normal: (0..3 * nf).map(|i| [0.0, 0.0, 1.0 + i as f32 * 0.001]).collect(),
        color0: (0..3 * nf).map(|i| [(i % 7) as f32 * 0.1, 0.5, 0.25, 1.0]).collect(),
        material: (0..nf).map(|i| (i % 2) as u32).collect(),
        materials: vec![mat("sheet_a", 0.3), mat("sheet_b", 0.7)],
        notes: vec![],
        ..Default::default()
    };
    let gm = TriMesh::new(gpos, gtris);
    let gp = CleanParams { strip: false, strip_after_seal: false, seal: false, passes: 1, ..Default::default() };
    let (gout, grep, gow) = clean_attrs(&gm, &gw, &gp, &|_| {}).unwrap();
    assert!(grep.passes[0].orientation_flipped_tris > 0, "must exercise fix_orientation flip");
    assert_eq!(gout.n_faces(), nf);
    let mut gkey: BTreeMap<[[i64; 3]; 3], usize> = BTreeMap::new();
    for fi in 0..nf {
        let mut k = gm.triangles[fi].map(|v| pk(gm.positions[v as usize]));
        k.sort_unstable();
        gkey.insert(k, fi);
    }
    for g in 0..gout.n_faces() {
        let mut k = gout.triangles[g].map(|v| pk(gout.positions[v as usize]));
        k.sort_unstable();
        let fi = gkey[&k];
        let sp = gm.triangles[fi].map(|v| pk(gm.positions[v as usize]));
        let perm: Vec<usize> = (0..3).map(|c| sp.iter().position(|&q| q == pk(gout.positions[gout.triangles[g][c] as usize])).unwrap()).collect();
        // FYM-A4: a flipped face (odd corner permutation) carries the negated normal
        let odd = [[0, 2, 1], [2, 1, 0], [1, 0, 2]].iter().any(|p| p[..] == perm[..]);
        for (c, &sc) in perm.iter().enumerate() {
            assert_eq!(bits2(gow.uv0[3 * g + c]), bits2(gw.uv0[3 * fi + sc]));
            let sn = gw.normal[3 * fi + sc];
            assert_eq!(gow.normal[3 * g + c], if odd { [-sn[0], -sn[1], -sn[2]] } else { sn });
            assert_eq!(gow.color0[3 * g + c], gw.color0[3 * fi + sc]);
        }
        assert_eq!(gow.materials[gow.material[g] as usize], gw.materials[gw.material[fi] as usize]);
    }
}

/// Mutant killer for M2a: when a collapsed face in `weld_attrs` is NOT the trailing face (index 0 of 3),
/// its wedges and material must be dropped while faces 1 and 2 keep their exact wedges and materials (truncating
/// the tail instead of filtering by the collapse mask fails loudly).
#[test]
fn m2a_weld_attrs_drops_non_trailing_collapsed_face_wedges() {
    let mut m = TriMesh::new(
        vec![
            // Face 0: collapses under tol=1e-6 (verts 0 and 1 within 1e-8)
            [5.0, 5.0, 5.0], [5.0 + 1e-8, 5.0, 5.0], [6.0, 5.0, 5.0],
            // Face 1: survives
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0],
            // Face 2: survives, shares seam edge with Face 1 at (0,0,0) and (1,1,0)
            [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]],
    );
    let mut w = WedgeAttrs {
        uv0: vec![
            [0.91, 0.92], [0.93, 0.94], [0.95, 0.96], // face 0 (collapsed -> must drop)
            [0.10, 0.11], [0.12, 0.13], [0.14, 0.15], // face 1 (kept -> out 0)
            [0.50, 0.51], [0.52, 0.53], [0.54, 0.55], // face 2 (kept -> out 1)
        ],
        normal: vec![
            [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
        ],
        color0: vec![
            [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0],
        ],
        material: vec![0, 1, 2],
        materials: vec![mat("collapsed_mat", 0.1), mat("keep_a", 0.5), mat("keep_b", 0.9)],
        notes: vec![],
        ..Default::default()
    };
    let before = w.clone();
    weld_attrs(&mut m, &mut w, 1e-6).unwrap();
    assert_eq!(m.n_faces(), 2);
    assert_eq!(w.uv0, before.uv0[3..9].to_vec(), "must keep faces 1 & 2 UVs, not faces 0 & 1");
    assert_eq!(w.normal, before.normal[3..9].to_vec());
    assert_eq!(w.color0, before.color0[3..9].to_vec());
    assert_eq!(w.material, vec![1, 2]);
    assert_eq!(w.materials[w.material[0] as usize], mat("keep_a", 0.5));
    assert_eq!(w.materials[w.material[1] as usize], mat("keep_b", 0.9));
    // UV seam at welded position (0,0,0) must survive
    assert_eq!(m.triangles[0][0], m.triangles[1][0]);
    assert_ne!(w.uv0[0], w.uv0[3]);
    w.validate(m.n_faces()).unwrap();
}
