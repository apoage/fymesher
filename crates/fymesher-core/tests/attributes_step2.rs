//! FYM-A2 step 2: `clean` / weld carry per-corner attributes. Oracle = positions: every output corner is compared to
//! the source corner at the same POSITION of the same face (found by its sorted position triple), independent of the
//! order, flips and index remaps the clean performs. Synthetic meshes only.

use fymesher_core::attrs::clean::*;
use fymesher_core::attrs::*;
use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::mesh::TriMesh;
use fymesher_core::primitives::icosphere;
use std::collections::{BTreeMap, BTreeSet, HashMap};

type K = [i64; 3];
type Corner = (K, [u32; 2], Option<String>);
fn pk(p: [f64; 3]) -> K {
    p.map(|x| (x * 1e6).round() as i64)
}
fn fk(m: &TriMesh, t: [u32; 3]) -> [K; 3] {
    let mut k = t.map(|v| pk(m.positions[v as usize]));
    k.sort_unstable();
    k
}
fn bits(u: [f32; 2]) -> [u32; 2] {
    u.map(f32::to_bits)
}

/// Soup of `src` (3 vertices per face, so every corner is a seam candidate) with lat/long UVs (wrap seam at
/// longitude +-pi), a per-corner normal derived from the corner position, a colour from the face index, material 0
/// for z >= 0 faces and 1 below.
fn soup_with_attrs(src: &TriMesh, offset: [f64; 3]) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::new();
    let mut w = WedgeAttrs { materials: vec![MatRef { name: Some("top".into()), base_color: None }, MatRef { name: Some("bottom".into()), base_color: None }], ..Default::default() };
    for (f, t) in src.triangles.iter().enumerate() {
        let ps = t.map(|v| src.positions[v as usize]);
        let lon: Vec<f64> = ps.iter().map(|p| p[1].atan2(p[0])).collect();
        let wrap = lon.iter().any(|&l| l > 2.0) && lon.iter().any(|&l| l < -2.0);
        let c = (ps[0][2] + ps[1][2] + ps[2][2]) / 3.0;
        for k in 0..3 {
            let mut l = lon[k];
            if wrap && l < 0.0 {
                l += std::f64::consts::TAU;
            }
            w.uv0.push([(l / std::f64::consts::TAU) as f32, ((ps[k][2] + 1.0) / 2.0) as f32]);
            let n = ps[k];
            w.normal.push([n[0] as f32, n[1] as f32, n[2] as f32]);
            w.color0.push([(f % 7) as f32 / 7.0, 0.5, 0.25, 1.0]);
            pos.push([ps[k][0] + offset[0], ps[k][1] + offset[1], ps[k][2] + offset[2]]);
        }
        w.material.push(u32::from(c < 0.0));
    }
    let tris: Vec<[u32; 3]> = (0..src.n_faces() as u32).map(|f| [3 * f, 3 * f + 1, 3 * f + 2]).collect();
    (TriMesh::new(pos, tris), w)
}

/// Scene: sphere A (outward, a hole cut at the top) + sphere B (inward, translated) + degenerate and duplicate faces.
fn scene() -> (TriMesh, WedgeAttrs) {
    let mut a = icosphere(1.0, 2);
    a.triangles.retain(|t| {
        let z: f64 = t.iter().map(|&v| a.positions[v as usize][2]).sum::<f64>() / 3.0;
        z < 0.8
    });
    let mut b = icosphere(1.0, 2);
    for t in &mut b.triangles {
        t.swap(1, 2);
    }
    let (ma, wa) = soup_with_attrs(&a, [0.0; 3]);
    let (mb, wb) = soup_with_attrs(&b, [4.0, 0.0, 0.0]);
    let mut m = ma;
    let mut w = wa;
    let off = m.n_verts() as u32;
    m.positions.extend(mb.positions.iter().copied());
    m.triangles.extend(mb.triangles.iter().map(|t| t.map(|v| v + off)));
    w.uv0.extend(wb.uv0);
    w.normal.extend(wb.normal);
    w.color0.extend(wb.color0);
    w.material.extend(wb.material);
    // a degenerate face (two corners at one position) and an exact duplicate of face 0
    let n = m.n_verts() as u32;
    let p0 = m.positions[m.triangles[5][0] as usize];
    let p1 = m.positions[m.triangles[5][1] as usize];
    m.positions.extend([p0, p0, p1]);
    m.triangles.push([n, n + 1, n + 2]);
    let t0 = m.triangles[0];
    let base = m.n_verts() as u32;
    m.positions.extend(t0.map(|v| m.positions[v as usize]));
    m.triangles.push([base, base + 1, base + 2]);
    for _ in 0..2 {
        for c in 0..3 {
            w.uv0.push([0.99, 0.01 * c as f32]);
            w.normal.push([0.0, 0.0, 1.0]);
            w.color0.push([0.0, 0.0, 0.0, 1.0]);
        }
        w.material.push(1);
    }
    w.validate(m.n_faces()).unwrap();
    (m, w)
}

fn seam_positions(m: &TriMesh, w: &WedgeAttrs, faces: impl Iterator<Item = usize>) -> BTreeSet<K> {
    let mut at: BTreeMap<K, BTreeSet<[u32; 2]>> = BTreeMap::new();
    for f in faces {
        for c in 0..3 {
            at.entry(pk(m.positions[m.triangles[f][c] as usize])).or_default().insert(bits(w.uv0[3 * f + c]));
        }
    }
    at.into_iter().filter(|(_, s)| s.len() > 1).map(|(k, _)| k).collect()
}

struct Checked {
    matched: usize,
    fills: Vec<usize>,
    flipped: usize,
}

/// The source-corner permutation of an output face `t` (corner c of the output = corner perm[c] of the source).
fn perm_of(sp: &[K], out: &TriMesh, t: &[u32; 3]) -> [usize; 3] {
    let mut perm = [0usize; 3];
    for c in 0..3 {
        let p = pk(out.positions[t[c] as usize]);
        perm[c] = sp.iter().position(|&q| q == p).unwrap();
    }
    perm
}

/// Compare every output face to its source face by positions. Returns how many faces matched, which are fills, and
/// how many matched faces came out with the opposite winding.
fn check_against_source(src: &TriMesh, sw: &WedgeAttrs, out: &TriMesh, ow: &WedgeAttrs) -> Checked {
    ow.validate(out.n_faces()).unwrap();
    let mut by: HashMap<[K; 3], usize> = HashMap::new();
    for (f, t) in src.triangles.iter().enumerate() {
        let k = fk(src, *t);
        if k[0] != k[1] && k[1] != k[2] {
            by.entry(k).or_insert(f); // duplicates: the first is the one clean keeps
        }
    }
    let mut r = Checked { matched: 0, fills: vec![], flipped: 0 };
    for (g, t) in out.triangles.iter().enumerate() {
        let Some(&f) = by.get(&fk(out, *t)) else {
            r.fills.push(g);
            continue;
        };
        r.matched += 1;
        let st = src.triangles[f];
        let sp: Vec<K> = st.iter().map(|&v| pk(src.positions[v as usize])).collect();
        let mut perm = [0usize; 3];
        for c in 0..3 {
            let p = pk(out.positions[t[c] as usize]);
            perm[c] = sp.iter().position(|&q| q == p).expect("corner position exists in the source face");
            assert_eq!(bits(ow.uv0[3 * g + c]), bits(sw.uv0[3 * f + perm[c]]), "uv0 face {g} corner {c}");
            // a flipped face (odd corner permutation) carries the NEGATED normal (FYM-A4: the face is reversed)
            let odd = [[0, 2, 1], [2, 1, 0], [1, 0, 2]].contains(&perm_of(&sp, out, t));
            let sn = sw.normal[3 * f + perm[c]];
            let want = if odd { [-sn[0], -sn[1], -sn[2]] } else { sn };
            assert_eq!(ow.normal[3 * g + c], want, "normal face {g} corner {c}");
            assert_eq!(ow.color0[3 * g + c], sw.color0[3 * f + perm[c]], "color face {g} corner {c}");
        }
        assert_eq!(ow.material[g], sw.material[f], "material follows the face {g}");
        if perm == [0, 2, 1] || perm == [2, 1, 0] || perm == [1, 0, 2] {
            r.flipped += 1;
        }
    }
    r
}

#[test]
fn clean_drops_flips_welds_and_fills_with_exact_wedges() {
    let (m, w) = scene();
    let (out, rep, ow) = clean_attrs(&m, &w, &CleanParams::default(), &|_| {}).unwrap();
    let c = check_against_source(&m, &w, &out, &ow);
    // geometry is exactly the table-free clean
    let (plain, _) = clean(&m, &CleanParams::default(), &|_| {});
    assert_eq!((&plain.positions, &plain.triangles), (&out.positions, &out.triangles));
    // dropped: the degenerate face and the duplicate; kept: both spheres; filled: the cut at the top of A
    assert!(rep.passes[0].degenerate >= 1 && rep.passes[0].duplicate >= 1, "{:?}", rep.passes[0]);
    assert!(!c.fills.is_empty(), "the hole is filled");
    assert_eq!(c.matched + c.fills.len(), out.n_faces());
    assert_eq!(c.matched, m.n_faces() - 2, "2 faces dropped (degenerate + duplicate), none else");
    // the inverted sphere B was flipped as a whole (every face of it)
    let b_faces = icosphere(1.0, 2).n_faces();
    assert!(c.flipped >= b_faces, "flipped {} < {b_faces}", c.flipped);
    // wedge tables are 3 x n_faces, materials 1 x n_faces
    assert_eq!((ow.uv0.len(), ow.normal.len(), ow.color0.len(), ow.material.len()), (3 * out.n_faces(), 3 * out.n_faces(), 3 * out.n_faces(), out.n_faces()));
    // seams: welding merged the soup positions but kept every UV disagreement
    let src_faces = (0..m.n_faces()).filter(|&f| {
        let k = fk(&m, m.triangles[f]);
        k[0] != k[1] && k[1] != k[2] && f != m.n_faces() - 1
    });
    let seams_in = seam_positions(&m, &w, src_faces);
    let seams_out = seam_positions(&out, &ow, 0..out.n_faces());
    assert!(!seams_in.is_empty());
    assert_eq!(seams_in, seams_out, "a weld never merges corner values");
    // both materials survive, followed their faces
    assert_eq!(ow.material.iter().copied().collect::<BTreeSet<_>>(), BTreeSet::from([0, 1]));
    assert!(ow.notes.iter().any(|n| n.contains("hole-fill")));
}

#[test]
fn deterministic_across_thread_counts() {
    let (m, w) = scene();
    let run = |n: usize| {
        rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| clean_attrs(&m, &w, &CleanParams::default(), &|_| {}).unwrap())
    };
    let (m1, _, w1) = run(1);
    let (m16, _, w16) = run(16);
    assert_eq!(m1.positions, m16.positions);
    assert_eq!(m1.triangles, m16.triangles);
    assert_eq!(w1, w16);
}

#[test]
fn clean_without_wedge_tables_is_unchanged_by_the_attrs_path() {
    let (m, _) = scene();
    let (plain, rep) = clean(&m, &CleanParams::default(), &|_| {});
    let (o, rep2, w) = clean_attrs(&m, &WedgeAttrs::default(), &CleanParams::default(), &|_| {}).unwrap();
    assert_eq!((&plain.positions, &plain.triangles), (&o.positions, &o.triangles));
    assert_eq!(rep.tris_out, rep2.tris_out);
    assert!(w.is_empty());
}

#[test]
fn weld_attrs_drops_collapsed_faces_with_their_wedges_and_keeps_seams() {
    // quad (two faces) with duplicated positions (a soup), different UVs at the shared diagonal; plus a face whose
    // corners weld together
    let mut m = TriMesh::new(
        vec![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0], [5.0, 5.0, 5.0], [6.0, 5.0, 5.0],
        ],
        vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]],
    );
    let mut w = WedgeAttrs {
        uv0: (0..9).map(|i| [i as f32, 0.5]).collect(),
        normal: (0..9).map(|i| [0.0, 0.0, 1.0 + i as f32]).collect(),
        color0: Vec::new(),
        material: vec![1, 0, 1],
        materials: vec![MatRef { name: Some("a".into()), base_color: None }, MatRef { name: Some("b".into()), base_color: None }],
        notes: vec![],
        ..Default::default()
    };
    let before = w.clone();
    let remap = weld_attrs(&mut m, &mut w, 1e-9).unwrap();
    assert_eq!(remap.len(), 9);
    assert_eq!(m.n_faces(), 2, "the collapsed face is gone");
    assert_eq!(w.uv0, before.uv0[0..6].to_vec());
    assert_eq!(w.normal, before.normal[0..6].to_vec());
    assert_eq!(w.material, vec![1, 0]);
    // seam kept: welded position (0,0,0) is one vertex but its two corners keep UV 0 and UV 3
    assert_eq!(m.triangles[0][0], m.triangles[1][0]);
    assert_ne!(w.uv0[0], w.uv0[3]);
    w.validate(m.n_faces()).unwrap();
}

#[test]
fn weld_grid_remove_unreferenced_and_split_pinch_leave_tables_untouched() {
    let (m, w) = scene();
    let (pos, tris) = weld_grid_attrs(&m, &w, 1e-6).unwrap();
    assert_eq!(tris.len(), m.n_faces());
    assert!(pos.len() < m.n_verts());
    // remove_unreferenced: an unused vertex disappears, tables identical
    let nv = pos.len();
    let mut m2 = TriMesh::new(pos, tris);
    m2.positions.push([9.0, 9.0, 9.0]);
    let r = remove_unreferenced_attrs(&mut m2, &w).unwrap();
    assert_eq!((r.len(), m2.n_verts()), (nv + 1, nv));
    assert_eq!(m2.n_faces(), m.n_faces());
    // split_pinch: a bow-tie (two fans meeting at one vertex) splits, face count and tables unchanged
    let mut bt = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        vec![[0, 1, 2], [0, 3, 4]],
    );
    let bw = WedgeAttrs { uv0: (0..6).map(|i| [i as f32, 0.0]).collect(), material: vec![0, 0], materials: vec![MatRef { name: None, base_color: None }], ..Default::default() };
    let added = split_pinch_vertices_attrs(&mut bt, &bw).unwrap();
    assert_eq!(added, 1);
    assert_eq!(bt.n_faces(), 2);
    bw.validate(bt.n_faces()).unwrap();
    // a table of the wrong size is refused by every wrapper
    let mut wrong = bw.clone();
    wrong.uv0.pop();
    assert!(split_pinch_vertices_attrs(&mut bt, &wrong).is_err());
    assert!(remove_unreferenced_attrs(&mut bt, &wrong).is_err());
    assert!(weld_attrs(&mut bt, &mut wrong, 0.0).is_err());
    assert!(weld_grid_attrs(&bt, &wrong, 1e-6).is_err());
}

#[test]
fn hostile_attribute_tables_are_clean_errors() {
    let (m, w) = scene();
    let p = CleanParams::default();
    let mut cases: Vec<(&str, WedgeAttrs)> = Vec::new();
    let mut a = w.clone();
    a.uv0.truncate(a.uv0.len() - 1);
    cases.push(("uv0 one short", a));
    let mut a = w.clone();
    a.normal.push([0.0, 0.0, 1.0]);
    cases.push(("normal one long", a));
    let mut a = w.clone();
    a.material.pop();
    cases.push(("material one short", a));
    let mut a = w.clone();
    a.material[3] = 99;
    cases.push(("material id out of range", a));
    let mut a = w.clone();
    a.uv0[7] = [f32::NAN, 0.0];
    cases.push(("NaN uv", a));
    let mut a = w.clone();
    a.color0 = vec![[1.0; 4]; 3];
    cases.push(("colour table of a different mesh", a));
    for (name, bad) in cases {
        let r = clean_attrs(&m, &bad, &p, &|_| {});
        let e = r.err().unwrap_or_else(|| panic!("{name}: accepted"));
        assert!(e.to_string().contains("attributes"), "{name}: {e}");
    }
    // a mesh with an index outside the vertex table is not a panic either way (validate is the caller's job; the
    // clean itself is table-free here) -- the table check comes first
    let mut bad_mesh = m.clone();
    bad_mesh.triangles.pop();
    assert!(clean_attrs(&bad_mesh, &w, &p, &|_| {}).is_err(), "tables of another face count");
}

#[test]
fn round_trip_after_clean_through_obj_and_glb() {
    let (m, w) = scene();
    let (out, _, ow) = clean_attrs(&m, &w, &CleanParams::default(), &|_| {}).unwrap();
    let d = std::env::temp_dir().join(format!("fym_attrs2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let canon = |m: &TriMesh, w: &WedgeAttrs| -> Vec<Vec<Corner>> {
        let mut v: Vec<Vec<Corner>> = (0..m.n_faces())
            .map(|f| {
                let mut c: Vec<_> = (0..3)
                    .map(|k| (m.positions[m.triangles[f][k] as usize].map(|x| (x * 1e4).round() as i64), bits(w.uv0[3 * f + k]), w.materials[w.material[f] as usize].name.clone()))
                    .collect();
                c.sort_unstable();
                c
            })
            .collect();
        v.sort_unstable();
        v
    };
    let want = canon(&out, &ow);
    for name in ["o.obj", "o.glb"] {
        save_attrs(&d.join(name), &out, Some(&ow)).unwrap();
        let (m2, w2) = load_attrs(&d.join(name)).unwrap();
        assert_eq!(m2.n_faces(), out.n_faces(), "{name}");
        assert_eq!(w2.uv0.len(), 3 * out.n_faces(), "{name}");
        assert_eq!(canon(&m2, &w2), want, "{name}: per-corner uv + material survive the write");
    }
    let _ = std::fs::remove_dir_all(&d);
}

// ---- FYM-A4 F1: an orientation flip reverses the face, so the carried normal must be negated with it ----

/// Faces whose corner normal points against the face's own (winding) normal: dot(face normal, corner normal) < 0.
fn opposed_faces(m: &TriMesh, w: &WedgeAttrs) -> usize {
    (0..m.n_faces())
        .filter(|&f| {
            let t = m.triangles[f];
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            (0..3).any(|k| {
                let cn = w.normal[3 * f + k];
                (n[0] * cn[0] as f64 + n[1] * cn[1] as f64 + n[2] * cn[2] as f64) < 0.0
            })
        })
        .count()
}

/// An inward-wound sphere with a hole (so the clean flips every kept face AND fills the hole) whose normals agree
/// with the winding (point inward).
fn inward_sphere_with_hole() -> (TriMesh, WedgeAttrs) {
    let mut s = icosphere(1.0, 2);
    s.triangles.retain(|t| {
        let z: f64 = t.iter().map(|&v| s.positions[v as usize][2]).sum::<f64>() / 3.0;
        z < 0.8
    });
    for t in &mut s.triangles {
        t.swap(1, 2);
    }
    let mut w = WedgeAttrs::default();
    for t in &s.triangles {
        for &v in t {
            let p = s.positions[v as usize];
            w.normal.push([-p[0] as f32, -p[1] as f32, -p[2] as f32]);
            w.uv0.push([p[0] as f32, p[1] as f32]);
        }
    }
    (s, w)
}

#[test]
fn a4_f1_clean_keeps_normals_agreeing_with_the_face_after_a_flip() {
    let (m, w) = inward_sphere_with_hole();
    assert_eq!(opposed_faces(&m, &w), 0, "input premise: normals agree with the winding");
    let (out, rep, ow) = clean_attrs(&m, &w, &CleanParams::default(), &|_| {}).unwrap();
    assert!(rep.passes.iter().map(|p| p.back_only_flipped + p.orientation_flipped_tris).sum::<usize>() > 0, "premise: faces flipped");
    assert!(ow.notes.iter().any(|n| n.contains("hole-fill")), "premise: the hole was filled");
    assert_eq!(opposed_faces(&out, &ow), 0, "no output face may have a normal against its winding");
}

/// The reviewer's reproducer (GLM-R9 F1): a 1,205-face component of the public Khronos ToyCar; 0 opposed faces in,
/// 66 of 1,233 out before the fix.
#[test]
fn a4_f1_reviewer_reproducer_has_no_opposed_faces_after_clean() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/a4_f1_component.glb");
    let (m, w) = load_gltf_attrs(&path).unwrap();
    assert_eq!(opposed_faces(&m, &w), 0, "input premise");
    let (out, rep, ow) = clean_attrs(&m, &w, &CleanParams::default(), &|_| {}).unwrap();
    assert!(rep.passes.len() >= 2, "premise: multi-pass clean");
    assert!(
        rep.passes[1..].iter().any(|p| p.back_only_flipped + p.orientation_flipped_tris > 0),
        "premise: later pass flips faces (incl. earlier fills)"
    );
    assert_eq!(opposed_faces(&out, &ow), 0);
}

/// FYM-A4v property test: random small meshes with random flips, holes, and duplicate faces; when the input has
/// 0 faces with dot(face normal, corner normal) < 0, `clean_attrs` must output 0 such faces on every non-degenerate
/// triangle (kept, flipped, and filled across passes).
#[test]
fn a4v_f1_property_random_flips_holes_duplicates_zero_opposed() {
    let mut state: u64 = 0x5EED_A4F1_CAFE_BABEu64;
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state
    };
    let mut next_f64 = || ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);

    let mut total_back_flips = 0usize;
    let mut total_orient_flips = 0usize;
    let mut total_fills = 0usize;
    let mut multipass_cases = 0usize;

    for case in 0..32usize {
        let mut s = if case.is_multiple_of(3) {
            let mut outer = icosphere(1.0, 2);
            let inner = icosphere(0.6, 1);
            let off = outer.n_verts() as u32;
            outer.positions.extend(inner.positions);
            outer.triangles.extend(inner.triangles.into_iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
            outer
        } else {
            icosphere(1.0, 2)
        };
        // random hole(s)
        let hole_dir = [next_f64() * 2.0 - 1.0, next_f64() * 2.0 - 1.0, next_f64() * 2.0 - 1.0];
        let hole_len = (hole_dir[0] * hole_dir[0] + hole_dir[1] * hole_dir[1] + hole_dir[2] * hole_dir[2]).sqrt().max(1e-6);
        let hd = [hole_dir[0] / hole_len, hole_dir[1] / hole_len, hole_dir[2] / hole_len];
        let cut = 0.65 + 0.25 * next_f64();
        let invert_all = case.is_multiple_of(2);
        let flip_prob = if invert_all { 0.85 } else { 0.25 };
        let dup_prob = 0.08;

        let mut tris = Vec::new();
        for mut t in s.triangles {
            let cen = [
                (s.positions[t[0] as usize][0] + s.positions[t[1] as usize][0] + s.positions[t[2] as usize][0]) / 3.0,
                (s.positions[t[0] as usize][1] + s.positions[t[1] as usize][1] + s.positions[t[2] as usize][1]) / 3.0,
                (s.positions[t[0] as usize][2] + s.positions[t[1] as usize][2] + s.positions[t[2] as usize][2]) / 3.0,
            ];
            let proj = cen[0] * hd[0] + cen[1] * hd[1] + cen[2] * hd[2];
            if proj > cut {
                continue;
            }
            if next_f64() < flip_prob {
                t.swap(1, 2);
            }
            tris.push(t);
            if next_f64() < dup_prob {
                let mut d = t;
                if next_f64() < 0.5 {
                    d.swap(1, 2);
                }
                tris.push(d);
            }
        }
        if tris.len() < 12 {
            continue;
        }
        s.triangles = tris;
        // Build per-corner normals strictly agreeing with each face's initial winding (with slight smooth-like jitter).
        let mut w = WedgeAttrs {
            materials: vec![
                MatRef { name: Some("m0".into()), base_color: Some([0.8, 0.2, 0.2, 1.0]) },
                MatRef { name: Some("m1".into()), base_color: Some([0.2, 0.2, 0.8, 1.0]) },
            ],
            ..Default::default()
        };
        for (fi, t) in s.triangles.iter().enumerate() {
            let (a, b, c) = (s.positions[t[0] as usize], s.positions[t[1] as usize], s.positions[t[2] as usize]);
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let gn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            let gl = (gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]).sqrt().max(1e-12);
            let u = [gn[0] / gl, gn[1] / gl, gn[2] / gl];
            for k in 0..3 {
                let jitter = [next_f64() - 0.5, next_f64() - 0.5, next_f64() - 0.5];
                let raw = [u[0] + 0.3 * jitter[0], u[1] + 0.3 * jitter[1], u[2] + 0.3 * jitter[2]];
                let rl = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt().max(1e-12);
                w.normal.push([(raw[0] / rl) as f32, (raw[1] / rl) as f32, (raw[2] / rl) as f32]);
                w.uv0.push([((fi + k) as f32) * 0.01, (k as f32) * 0.25]);
                w.color0.push([0.5, 0.5, 0.5, 1.0]);
            }
            w.material.push((fi % 2) as u32);
        }
        assert_eq!(opposed_faces(&s, &w), 0, "case {case}: input premise");
        let (out, rep, ow) = clean_attrs(&s, &w, &CleanParams::default(), &|_| {}).unwrap();
        if out.n_faces() == 0 {
            continue;
        }
        assert_eq!(opposed_faces(&out, &ow), 0, "case {case}: output has opposed faces after clean");
        total_back_flips += rep.passes.iter().map(|p| p.back_only_flipped).sum::<usize>();
        total_orient_flips += rep.passes.iter().map(|p| p.orientation_flipped_tris).sum::<usize>();
        total_fills += rep.passes.iter().map(|p| p.seal.fill_tris).sum::<usize>();
        if rep.passes.len() >= 2 {
            multipass_cases += 1;
        }
    }
    assert!(total_back_flips > 0, "property test must exercise back-only flips");
    assert!(total_orient_flips > 0, "property test must exercise fix_orientation flips");
    assert!(total_fills > 0, "property test must exercise hole fills");
    assert!(multipass_cases > 0, "property test must exercise multi-pass clean");
}
