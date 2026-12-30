//! FYM-A12: the multi-part chain carries the per-corner tables (`attrs::multipart`, `multipart::*_mask`,
//! `multipart::decimate_multipart_attrs`).

use fymesher_core::attrs::decimate::AttrDecimateParams;
use fymesher_core::attrs::multipart::{concat, filter_faces, proxy_attrs, subset_faces};
use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::multipart::{
    cull_hidden_components, cull_hidden_mask, decimate_multipart, decimate_multipart_attrs, drop_crumbs, drop_crumbs_mask,
    CullHiddenParams, DropCrumbsParams, PartFallback, QemMultipartParams,
};
use fymesher_core::primitives::icosphere;
use fymesher_core::visibility::Visibility;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;

/// `n` spheres of radius `r(k)` on a line (none touching), each with one planar UV chart per half in its own cell,
/// material id = k % 3. Visibility: `score(k)` for every face of sphere k.
fn pieces(n: usize, r: impl Fn(usize) -> f64, score: impl Fn(usize) -> f32) -> (TriMesh, WedgeAttrs, Visibility) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut uv0 = Vec::new();
    let mut material = Vec::new();
    let mut sc = Vec::new();
    let mut normal = Vec::new();
    let mut color0 = Vec::new();
    for k in 0..n {
        let sp = icosphere(1.0, if k == 0 { 3 } else { 2 });
        let rk = r(k);
        let off = pos.len() as u32;
        let cx = 3.0 * k as f64;
        pos.extend(sp.positions.iter().map(|p| [cx + rk * p[0], rk * p[1], rk * p[2]]));
        for t in &sp.triangles {
            tris.push([t[0] + off, t[1] + off, t[2] + off]);
            let zc: f64 = t.iter().map(|&v| sp.positions[v as usize][2]).sum();
            for &v in t {
                let p = sp.positions[v as usize];
                let (u, w) = if zc >= 0.0 { (0.25 + 0.2 * p[0], 0.5 + 0.4 * p[1]) } else { (0.75 - 0.2 * p[0], 0.5 + 0.4 * p[1]) };
                uv0.push([((k as f64 + u) / n as f64) as f32, w as f32]);
                normal.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                color0.push([k as f32 / n as f32, 0.5, 0.25, 1.0]);
            }
            material.push((k % 3) as u32);
            sc.push(score(k));
        }
    }
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs {
        uv0,
        normal,
        color0,
        material,
        materials: (0..3).map(|i| fymesher_core::attrs::MatRef { name: Some(format!("m{i}")), base_color: None }).collect(),
        ..Default::default()
    };
    let vis = Visibility { score: sc, directions: 64, ..Default::default() };
    (m, w, vis)
}

#[test]
fn a12_subset_and_concat_keep_every_corner() {
    let (m, w, _) = pieces(3, |_| 1.0, |_| 1.0);
    let nf = m.n_faces();
    let a: Vec<usize> = (0..nf).filter(|f| f % 2 == 0).collect();
    let b: Vec<usize> = (0..nf).filter(|f| f % 2 == 1).collect();
    let (wa, wb) = (subset_faces(&w, &a), subset_faces(&w, &b));
    wa.validate(a.len()).unwrap();
    wb.validate(b.len()).unwrap();
    let all: Vec<usize> = a.iter().chain(&b).copied().collect();
    let joined = concat(&w, &[&wa, &wb]);
    let direct = subset_faces(&w, &all);
    assert_eq!(joined.uv0, direct.uv0);
    assert_eq!(joined.normal, direct.normal);
    assert_eq!(joined.color0, direct.color0);
    assert_eq!(joined.material, direct.material);
    let ident = subset_faces(&w, &(0..nf).collect::<Vec<_>>());
    assert_eq!((ident.uv0, ident.material), (w.uv0.clone(), w.material.clone()));
    let keep: Vec<bool> = (0..nf).map(|f| f % 2 == 0).collect();
    assert_eq!(filter_faces(&w, &keep).unwrap().uv0, wa.uv0);
    // a mask of another mesh is refused, never applied
    assert!(filter_faces(&w, &keep[1..]).is_err());
}

#[test]
fn a12_masks_decide_as_the_position_only_culls() {
    // sphere 1 is hidden (score 0), sphere 2 is a crumb (tiny)
    let (m, _, vis) = pieces(4, |k| if k == 2 { 0.01 } else { 1.0 }, |k| if k == 1 { 0.0 } else { 1.0 });
    let cp = CullHiddenParams { face_vis_threshold: 0.0, min_vis_area_share: 1e-9, ..Default::default() };
    let (keep, rep) = cull_hidden_mask(&m, &vis, &cp).unwrap();
    let (cm, cv, rep2) = cull_hidden_components(&m, &vis, &cp).unwrap();
    assert_eq!(rep.dropped_components, 1);
    assert_eq!(rep2.dropped_tris, rep.dropped_tris);
    assert_eq!(keep.iter().filter(|&&k| k).count(), cm.n_faces());
    let dp = DropCrumbsParams { target_faces: 300, ..Default::default() };
    let (keep2, crep) = drop_crumbs_mask(&cm, Some(&cv), &dp).unwrap();
    let (dm, _, crep2) = drop_crumbs(&cm, Some(&cv), &dp).unwrap();
    assert_eq!(crep.dropped_components, crep2.dropped_components);
    assert!(crep.dropped_components >= 1, "{crep:?}");
    assert_eq!(keep2.iter().filter(|&&k| k).count(), dm.n_faces());
}

#[test]
fn a12_proxy_tables_sit_inside_the_parts_own_chart() {
    let (m, w, _) = pieces(2, |_| 1.0, |_| 1.0);
    let faces: Vec<usize> = (1280..m.n_faces()).collect(); // sphere 1 (subdiv 2)
    let pts: Vec<[f64; 3]> = m.positions[642..].to_vec();
    let px = fymesher_core::part_proxy::oriented_box(&pts).unwrap();
    let pw = proxy_attrs(&m, &w, &faces, &px);
    pw.validate(px.n_faces()).unwrap();
    assert_eq!(pw.uv0.len(), 3 * px.n_faces());
    // the part's UVs live in u in [0.5, 1.0) (its own cell); the proxy's must stay inside one of its two charts' boxes
    let (lo, hi) = faces.iter().flat_map(|&f| (0..3).map(move |c| 3 * f + c)).fold(([f32::MAX; 2], [f32::MIN; 2]), |(lo, hi), c| {
        let u = w.uv0[c];
        ([lo[0].min(u[0]), lo[1].min(u[1])], [hi[0].max(u[0]), hi[1].max(u[1])])
    });
    for u in &pw.uv0 {
        assert!(u[0] >= lo[0] && u[0] <= hi[0] && u[1] >= lo[1] && u[1] <= hi[1], "{u:?} outside [{lo:?}, {hi:?}]");
    }
    assert!(pw.material.iter().all(|&x| x == 1), "material of sphere 1");
    assert!(pw.normal.iter().all(|n| ((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) - 1.0).abs() < 1e-4));
    assert!(pw.color0.iter().all(|c| (c[0] - 0.5).abs() < 1e-6), "mean colour of sphere 1");
}

fn mp(target: usize) -> QemMultipartParams {
    QemMultipartParams { target_faces: target, stall_recovery: false, ..Default::default() }
}

#[test]
fn a12_without_tables_the_attribute_multipart_is_the_position_only_multipart() {
    let (m, _, vis) = pieces(6, |k| 1.0 / (1.0 + k as f64), |_| 1.0);
    let p = mp(400);
    let (a, _) = decimate_multipart(m.clone(), &vis, None, &p).unwrap();
    let (b, bw, _, _) = decimate_multipart_attrs(m, &WedgeAttrs::default(), &vis, &p, &AttrDecimateParams::default()).unwrap();
    assert!(bw.is_empty());
    assert_eq!(a.triangles, b.triangles);
    assert_eq!(a.positions, b.positions);
}

#[test]
fn a12_tables_follow_drops_proxies_and_per_part_qem() {
    // 1 big + 30 small spheres; budget below the sum of 30 per-part floors
    let (m, w, vis) = pieces(31, |k| if k == 0 { 1.0 } else { 0.05 + 0.01 * (k % 5) as f64 }, |_| 1.0);
    // the recipe's seam mode (free: seams welded, charts may vanish)
    let ap = fymesher_core::attrs::decimate::attr_params_from_json("t", &serde_json::json!({"seam_mode": "free"})).unwrap();
    for fallback in [PartFallback::None, PartFallback::Hull] {
        let p = QemMultipartParams { part_fallback: fallback, proxy_budget_share: 0.3, ..mp(150) };
        let (out, ow, rep, arep) = decimate_multipart_attrs(m.clone(), &w, &vis, &p, &ap).unwrap();
        ow.validate(out.n_faces()).unwrap();
        assert_eq!(ow.uv0.len(), 3 * out.n_faces());
        assert_eq!(ow.material.len(), out.n_faces());
        // stage (d): the report says whether the budget was reached, and says it right
        assert_eq!(arep.budget_reached, out.n_faces() <= 150, "{arep:?}");
        assert_eq!(arep.faces_out, out.n_faces());
        if fallback == PartFallback::Hull {
            // small parts leave the floor allocation: hull / box stand-ins within 30 % of the budget, the rest dropped
            assert!(out.n_faces() <= 150, "{fallback:?}: {} faces {rep:?}", out.n_faces());
        }
        assert_eq!(arep.uv_flips_out, 0, "{arep:?}");
        assert!(arep.parts_dropped.components_dropped > 0, "{arep:?}");
        assert!(arep.parts_dropped.uv_area_freed > 0.0, "{arep:?}");
        let mut wm = out.clone();
        wm.weld(0.0);
        assert_eq!(topo_summary(&wm).boundary_edges, 0, "{fallback:?}: closed pieces stay closed");
        if fallback == PartFallback::Hull {
            assert!(arep.proxies > 0, "{arep:?}");
            assert_eq!(arep.proxy_uv, Some("approximate"));
        } else {
            assert_eq!(arep.proxies, 0);
            assert_eq!(arep.proxy_uv, None);
        }
    }
}

#[test]
fn a12_an_unreachable_budget_is_reported_as_missed() {
    // stage (d): one sphere with locked seams (two charts) cannot reach 4 faces: the report says so
    let (m, w, vis) = pieces(1, |_| 1.0, |_| 1.0);
    let (out, ow, _, arep) = decimate_multipart_attrs(m, &w, &vis, &mp(4), &AttrDecimateParams::default()).unwrap();
    ow.validate(out.n_faces()).unwrap();
    assert!(out.n_faces() > 4, "{}", out.n_faces());
    assert!(!arep.budget_reached, "{arep:?}");
    assert_eq!(arep.components_budget_missed, 1, "{arep:?}");
    assert_eq!(arep.faces_over_share, out.n_faces() - 4, "{arep:?}");
}

#[test]
fn a12_module_defaults_run_with_attributes() {
    // the module's own default turns staged stall recovery ON; the attribute engine refuses it, so the attribute
    // variant must switch it off itself
    let (m, w, vis) = pieces(4, |k| 1.0 / (1.0 + k as f64), |_| 1.0);
    let p = QemMultipartParams { target_faces: 300, ..Default::default() };
    assert!(p.stall_recovery);
    let (out, ow, _, _) = decimate_multipart_attrs(m, &w, &vis, &p, &AttrDecimateParams::default()).unwrap();
    ow.validate(out.n_faces()).unwrap();
}
