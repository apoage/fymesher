//! FYM-A14: `skin.outer` under `--attributes` (attrs::outer::outer_skin_attrs): every output triangle is a piece of
//! ONE input triangle, so its UVs / normals / colours / material / skin weights are the barycentric interpolation of
//! that triangle's wedges (Zhou et al. 2016 mesh arrangements: cut, classify, keep; attributes per source face).
//! The texture-leak proof (step 2): for every output face centre, the UV carried to it equals the UV of the INPUT
//! surface at the same point (found independently: nearest input triangle by distance, its own wedges), so a texture
//! sampled at output UVs shows the same texel as the input.

use fymesher_core::attrs::outer::outer_skin_attrs;
use fymesher_core::attrs::skin::{GltfSkinSource, SkinW};
use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::primitives::{cube, grid};
use fymesher_core::skin::{outer_skin, SkinParams};
use fymesher_core::zip::topo;
use fymesher_core::TriMesh;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// rotation about x, then y, then z (radians)
fn rot(p: V3, ax: f64, ay: f64, az: f64) -> V3 {
    let (s, c) = ax.sin_cos();
    let p = [p[0], c * p[1] - s * p[2], s * p[1] + c * p[2]];
    let (s, c) = ay.sin_cos();
    let p = [c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2]];
    let (s, c) = az.sin_cos();
    [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
}

const ROT: (f64, f64, f64) = (0.31, 0.17, 0.23);
const OFF: V3 = [0.53, 0.31, 0.27];
const SCALE: f64 = 0.9;

/// box B: the unit cube scaled, rotated and moved (generic: no coplanar pairs with box A)
fn box_b_point(p: V3) -> V3 {
    let q = rot([p[0] * SCALE, p[1] * SCALE, p[2] * SCALE], ROT.0, ROT.1, ROT.2);
    [q[0] + OFF[0], q[1] + OFF[1], q[2] + OFF[2]]
}

/// inside box B (strictly, margin `eps`): undo the placement and test the unit cube
fn inside_b(p: V3, eps: f64) -> bool {
    let q = sub(p, OFF);
    let q = rot(rot(rot(q, 0.0, 0.0, -ROT.2), 0.0, -ROT.1, 0.0), -ROT.0, 0.0, 0.0);
    q.iter().all(|&x| (x / SCALE).abs() < 0.5 - eps)
}

fn inside_a(p: V3, eps: f64) -> bool {
    p.iter().all(|&x| x.abs() < 0.5 - eps)
}

/// per-face UV chart: an affine map of the face's own plane, different per input face (every input edge is a seam)
fn face_uv(f: usize, p: V3) -> [f32; 2] {
    let s = f as f64;
    [(0.05 + 0.3 * p[0] + 0.11 * p[1] - 0.07 * p[2] + 0.013 * s) as f32, (0.4 + 0.2 * p[1] - 0.1 * p[2] + 0.09 * p[0] + 0.017 * s) as f32]
}

/// skin weight of joint 0 at a point (linear in position, so barycentric interpolation is exact)
fn w0(p: V3) -> f64 {
    (p[0] + 1.0) / 3.0
}

/// two interpenetrating textured boxes (+ optionally an open sheet crossing box A); attributes per corner
fn two_boxes(open_sheet: bool) -> (TriMesh, WedgeAttrs, usize) {
    let a = cube();
    let mut pos: Vec<V3> = a.positions.clone();
    let mut tris: Vec<[u32; 3]> = a.triangles.clone();
    let o = pos.len() as u32;
    pos.extend(a.positions.iter().map(|&p| box_b_point(p)));
    tris.extend(a.triangles.iter().map(|t| [t[0] + o, t[1] + o, t[2] + o]));
    let n_closed = tris.len();
    if open_sheet {
        // an open sheet through box A, away from box B (generic tilt)
        let g = grid(4);
        let o = pos.len() as u32;
        pos.extend(g.positions.iter().map(|p| rot([p[0] * 1.0 - 0.6, p[1] * 1.0 - 0.6, 0.013], 0.05, 0.07, 0.0)));
        tris.extend(g.triangles.iter().map(|t| [t[0] + o, t[1] + o, t[2] + o]));
    }
    let m = TriMesh::new(pos, tris);
    let mut w = WedgeAttrs::default();
    for (f, t) in m.triangles.iter().enumerate() {
        for &v in t {
            let p = m.positions[v as usize];
            w.uv0.push(face_uv(f, p));
            w.color0.push([(0.5 + 0.3 * p[0]) as f32, (0.5 + 0.2 * p[1]) as f32, 0.25, 1.0]);
            let x = w0(p) as f32;
            let mut s = SkinW::default();
            if x >= 0.5 {
                s.joints[0] = 0;
                s.weights[0] = x;
                s.joints[1] = 1;
                s.weights[1] = 1.0 - x;
            } else {
                s.joints[0] = 1;
                s.weights[0] = 1.0 - x;
                s.joints[1] = 0;
                s.weights[1] = x;
            }
            w.skin.push(s);
        }
        w.material.push(if f < 12 { 0 } else if f < n_closed { 1 } else { 2 });
    }
    w.materials = (0..3).map(|_| MatRef { name: None, base_color: None }).collect();
    let mut id = [0.0f32; 16];
    for k in 0..4 {
        id[5 * k] = 1.0;
    }
    w.skin_src = Some(std::sync::Arc::new(GltfSkinSource {
        sets: 1,
        skin: serde_json::json!({"joints": [0, 1], "skeleton": 0}),
        n_joints: 2,
        ibm: vec![id; 2],
        nodes: vec![serde_json::json!({"children": [1]}), serde_json::json!({})],
        roots: vec![0],
        animations: Vec::new(),
        accessors: Vec::new(),
    }));
    (m, w, n_closed)
}

/// closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5): (distance^2, barycentric)
fn closest(p: V3, a: V3, b: V3, c: V3) -> (f64, [f64; 3]) {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let l = if d1 <= 0.0 && d2 <= 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        let bp = sub(p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        let cp = sub(p, c);
        let (d5, d6) = (dot(ab, cp), dot(ac, cp));
        let (vc, vb, va) = (d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4);
        if d3 >= 0.0 && d4 <= d3 {
            [0.0, 1.0, 0.0]
        } else if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            [1.0 - v, v, 0.0]
        } else if d6 >= 0.0 && d5 <= d6 {
            [0.0, 0.0, 1.0]
        } else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            [1.0 - w, 0.0, w]
        } else if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            [0.0, 1.0 - w, w]
        } else {
            let den = 1.0 / (va + vb + vc);
            let (v, w) = (vb * den, vc * den);
            [1.0 - v - w, v, w]
        }
    };
    let q = [0, 1, 2].map(|k| l[0] * a[k] + l[1] * b[k] + l[2] * c[k]);
    let d = sub(p, q);
    (dot(d, d), l)
}

/// procedural texture: 256 x 256 texels, colour = texel index
fn texel(uv: [f64; 2]) -> (i64, i64) {
    ((uv[0] * 256.0).floor() as i64, (uv[1] * 256.0).floor() as i64)
}

fn centroid_uv(uv: &[[f32; 2]], f: usize) -> [f64; 2] {
    let a = &uv[3 * f..3 * f + 3];
    [(a[0][0] as f64 + a[1][0] as f64 + a[2][0] as f64) / 3.0, (a[0][1] as f64 + a[1][1] as f64 + a[2][1] as f64) / 3.0]
}

#[test]
fn a14_two_boxes_one_closed_skin_with_attributes() {
    let (m, w, _) = two_boxes(false);
    let o = outer_skin_attrs(&m, &w, &SkinParams::default()).unwrap();
    o.attrs.validate(o.mesh.n_faces()).unwrap();
    let t = topo(&o.mesh.triangles, o.mesh.n_verts());
    assert_eq!((t.components, t.boundary_edges, t.nonmanifold_edges), (1, 0, 0), "{t:?}");
    assert_eq!(o.report.merged, 1, "{:?}", o.report);
    assert_eq!(o.report.perturbed_pairs, 0, "generic placement: {:?}", o.report);
    let a = &o.attrs_report;
    assert_eq!(a.faces_in, 24);
    assert_eq!(a.faces_out, o.mesh.n_faces());
    // every face of a 12-triangle box is crossed by the other box: all are cut, none is fully inside
    assert!(a.input_faces_cut > 0, "{a:?}");
    assert_eq!(a.input_faces_kept_whole + a.input_faces_cut + a.input_faces_dropped, 24, "{a:?}");
    assert!(a.area_dropped_share > 0.01 && a.area_dropped_share < 0.5, "{a:?}");
    assert!(a.uv_area_freed > 0.0, "{a:?}");
    assert!(a.curve_edges > 0, "{a:?}");
    // two different charts meet along the whole intersection curve: every curve edge is a seam
    assert_eq!(a.new_seam_edges, a.curve_edges, "{a:?}");
    assert_eq!(a.open_components_kept, 0);
    assert!(a.skin_corners_interpolated > 0, "{a:?}");
}

#[test]
fn a14_no_output_face_inside_the_other_box() {
    // interior classification: a union keeps no surface inside the other solid
    let (m, w, _) = two_boxes(false);
    let o = outer_skin_attrs(&m, &w, &SkinParams::default()).unwrap();
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let c = [0, 1, 2].map(|k| t.iter().map(|&v| o.mesh.positions[v as usize][k]).sum::<f64>() / 3.0);
        let src = o.faces[f].src as usize;
        let inside_other = if src < 12 { inside_b(c, 1e-9) } else { inside_a(c, 1e-9) };
        assert!(!inside_other, "face {f} (source {src}) centre {c:?} lies inside the other box");
    }
}

#[test]
fn a14_texture_leak_proof_uv_equals_input_surface_uv() {
    // step 2: every output face centre maps to the same texel as the INPUT surface at that point; max UV error
    // within float (f32 storage)
    let (m, w, _) = two_boxes(false);
    let o = outer_skin_attrs(&m, &w, &SkinParams::default()).unwrap();
    let mut max_err = 0.0f64;
    let mut texel_mismatch = 0usize;
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let c = [0, 1, 2].map(|k| t.iter().map(|&v| o.mesh.positions[v as usize][k]).sum::<f64>() / 3.0);
        // the input surface under the point, found by distance only (not by the carried source id): every input
        // triangle within rounding of the centre (a sliver along the diagonal of a box side lies on BOTH coplanar
        // triangles of that side, which carry different charts; the point is then on a seam of the input itself)
        let cands: Vec<(usize, [f64; 3])> = m
            .triangles
            .iter()
            .enumerate()
            .filter_map(|(g, s)| {
                let (d, l) = closest(c, m.positions[s[0] as usize], m.positions[s[1] as usize], m.positions[s[2] as usize]);
                (d < 1e-20).then_some((g, l))
            })
            .collect();
        assert!(!cands.is_empty(), "output face {f} centre is off the input surface");
        // the error of the face against one candidate: centre and every corner (a centre average would hide permuted
        // corners), UV0 and colour; material must match
        let err_of = |bf: usize, bl: [f64; 3]| -> (f64, bool, bool) {
            let uin = [0, 1].map(|k| (0..3).map(|i| bl[i] * w.uv0[3 * bf + i][k] as f64).sum::<f64>());
            let uout = centroid_uv(&o.attrs.uv0, f);
            let mut e = (uin[0] - uout[0]).abs().max((uin[1] - uout[1]).abs());
            let s = m.triangles[bf];
            for c in 0..3 {
                let q = o.mesh.positions[t[c] as usize];
                let (d, l) = closest(q, m.positions[s[0] as usize], m.positions[s[1] as usize], m.positions[s[2] as usize]);
                if d >= 1e-20 {
                    return (f64::MAX, false, false);
                }
                let ui = [0, 1].map(|k| (0..3).map(|i| l[i] * w.uv0[3 * bf + i][k] as f64).sum::<f64>());
                let uo = o.attrs.uv0[3 * f + c];
                e = e.max((ui[0] - uo[0] as f64).abs().max((ui[1] - uo[1] as f64).abs()));
            }
            let cin = [0, 1].map(|k| (0..3).map(|i| bl[i] * w.color0[3 * bf + i][k] as f64).sum::<f64>());
            let cout = [0, 1].map(|k| (0..3).map(|i| o.attrs.color0[3 * f + i][k] as f64).sum::<f64>() / 3.0);
            e = e.max((cin[0] - cout[0]).abs().max((cin[1] - cout[1]).abs()));
            (e, texel(uin) == texel(uout), o.attrs.material[f] == w.material[bf])
        };
        let best = cands.iter().map(|&(g, l)| err_of(g, l)).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        max_err = max_err.max(best.0);
        if !best.1 {
            texel_mismatch += 1;
        }
        assert!(best.2, "face {f}: material differs from the input face under it");
    }
    assert!(max_err < 1e-6, "max UV error {max_err}");
    assert_eq!(texel_mismatch, 0);
}

#[test]
fn a14_skin_weights_interpolated_and_renormalised() {
    // weights are linear in position: an interpolated corner equals the function at its point; nearest-corner copy
    // (gltfpack's collapse rule, used by the zipper) does not
    let (m, w, _) = two_boxes(false);
    let o = outer_skin_attrs(&m, &w, &SkinParams::default()).unwrap();
    let mut checked = 0;
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        for c in 0..3 {
            let s = o.attrs.skin[3 * f + c];
            let sum: f32 = s.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "{s:?}");
            assert!(s.weights.windows(2).all(|x| x[0] >= x[1]), "sorted, largest first: {s:?}");
            let want = w0(o.mesh.positions[t[c] as usize]);
            let got: f32 = (0..8).filter(|&i| s.joints[i] == 0).map(|i| s.weights[i]).sum();
            assert!((got as f64 - want).abs() < 1e-5, "corner {f}/{c}: joint 0 weight {got} vs {want}");
            checked += 1;
        }
    }
    assert!(checked > 36);
}

#[test]
fn a14_open_sheet_kept_as_it_is_and_reported() {
    let (m, w, n_closed) = two_boxes(true);
    let o = outer_skin_attrs(&m, &w, &SkinParams::default()).unwrap();
    let n_open = m.n_faces() - n_closed;
    let kept: Vec<usize> = (0..o.faces.len()).filter(|&f| o.faces[f].src as usize >= n_closed).collect();
    assert_eq!(kept.len(), n_open, "every open-sheet face is kept");
    for &f in &kept {
        assert_eq!(o.faces[f].bary, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    let a = &o.attrs_report;
    assert_eq!(a.open_components_kept, 1, "{a:?}");
    assert_eq!(a.open_component_faces, n_open, "{a:?}");
    // the sheet crosses box A: its middle lies inside the union
    assert_eq!(a.open_components_inside_union, 1, "{a:?}");
    // watertight rule: no new open edge (the sheet's own border stays, nothing added)
    let t_in = topo(&m.triangles, m.n_verts());
    let t_out = topo(&o.mesh.triangles, o.mesh.n_verts());
    assert_eq!(t_out.boundary_edges, t_in.boundary_edges, "{t_in:?} {t_out:?}");
}

/// two boxes glued at a shared edge (same positions) with DISTINCT vertex ids (what clean.t210 cut_sheets leaves):
/// box B = box A moved so that its edge (y = -0.5, z = -0.5) lies on A's edge (y = 0.5, z = 0.5), then turned by
/// 135 degrees about that line, so it crosses A (their quarter wedges overlap by 45 degrees)
fn glued_boxes() -> TriMesh {
    let a = cube();
    let mut pos = a.positions.clone();
    let mut tris = a.triangles.clone();
    let o = pos.len() as u32;
    let (s, c) = (135f64.to_radians()).sin_cos();
    for p in &a.positions {
        let (y, z) = (p[1] + 0.5, p[2] + 0.5); // relative to the line (y = 0.5, z = 0.5)
        pos.push([p[0], 0.5 + c * y - s * z, 0.5 + s * y + c * z]);
    }
    tris.extend(a.triangles.iter().map(|t| [t[0] + o, t[1] + o, t[2] + o]));
    // the shared edge's two corners must be bit-identical positions
    let m = TriMesh::new(pos, tris);
    let shared = (8..16).filter(|&v| (0..8).any(|u| m.positions[u] == m.positions[v])).count();
    assert_eq!(shared, 2, "fixture: B shares exactly one edge with A");
    m
}

#[test]
fn a14_keep_vertex_ids_keeps_cut_sheets_apart() {
    // default: the exact position weld joins the boxes at the shared edge -> one non-manifold component, not a solid
    let m = glued_boxes();
    let (_, _, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_eq!((rep.components_in, rep.closed_components), (1, 0), "{rep:?}");
    // keep_vertex_ids: two closed solids, unioned (the shared edge is a degenerate contact: perturbation retry)
    let p = SkinParams { keep_vertex_ids: true, ..Default::default() };
    let (out, _, rep) = outer_skin(&m, &p).unwrap();
    assert_eq!((rep.components_in, rep.closed_components), (2, 2), "{rep:?}");
    assert_eq!(rep.merged, 1, "{rep:?}");
    assert!(rep.watertight_out, "{rep:?}");
    // the perturbation survives f32 output: written positions (f32) welded again give a closed manifold, not the
    // moved copies back on the shared edge (the 1e-9 diag move of the position-only schedule is below f32 resolution)
    let f32_pos: Vec<[f64; 3]> = out.positions.iter().map(|p| p.map(|x| x as f32 as f64)).collect();
    let back = TriMesh::new(f32_pos, out.triangles.clone());
    let t = fymesher_core::watertight::topo_summary(&back);
    assert!(t.watertight, "{t:?}");
    assert!(rep.max_perturb_rel >= 1e-7, "{rep:?}");
}

#[test]
fn a14_keep_vertex_ids_default_off_not_serialized() {
    // position-only outputs (module defaults, reports) keep their bytes
    let v = serde_json::to_value(SkinParams::default()).unwrap();
    assert!(v.get("keep_vertex_ids").is_none(), "{v}");
    let p: SkinParams = serde_json::from_value(serde_json::json!({"keep_vertex_ids": true})).unwrap();
    assert!(p.keep_vertex_ids);
}
