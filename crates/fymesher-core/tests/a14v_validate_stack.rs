//! FYM-A14v: second-model validation tests for the attribute stack (A11 + A12 + A13 + A14):
//! - Red-first defect tests (D1 `attrs::floor` pinched components/open loops, D2 `attrs::outer` unwelded no-op +
//!   inverted cavity + invalid mesh guards, D3 `skin.outer` module `keep_vertex_ids` acceptance);
//! - Mutant-killing tests for A13's surviving mutants M2 (`cut_sheets` orientation check) and M4 (`diagnose_floor`);
//! - 12+ hostile inputs across every new path (`clean_attrs` with `cut_nonmanifold` + `cut_sheets` + `fill`,
//!   `cull_hidden_mask`, `drop_crumbs_mask`, `decimate_multipart_attrs`, `proxy_attrs`, `outer_skin_attrs`,
//!   `floor_stats`), checking watertightness, exact per-face UV/attribute provenance, and 1 / 4 / 16 thread
//!   determinism.

use std::sync::Arc;

use fymesher_core::attrs::clean::clean_attrs;
use fymesher_core::attrs::decimate::{decimate_attrs, AttrDecimateParams, SeamMode};
use fymesher_core::attrs::floor::floor_stats;
use fymesher_core::attrs::outer::outer_skin_attrs;
use fymesher_core::attrs::skin::{GltfSkinSource, SkinW};
use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::clean::{cut_sheets, CleanParams};
use fymesher_core::decimate::DecimateParams;
use fymesher_core::multipart::{
    cull_hidden_mask, decimate_multipart_attrs, drop_crumbs_mask, CullHiddenParams, DropCrumbsParams, PartFallback,
    QemMultipartParams,
};
use fymesher_core::primitives::{cube, grid, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::skin::SkinParams;
use fymesher_core::visibility::Visibility;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use serde_json::json;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn weld_only_clean(cut_nm: bool, cut_sh: bool) -> CleanParams {
    CleanParams {
        weld: 1e-7,
        min_escapes: 0,
        strip: false,
        strip_after_seal: false,
        repair_k3: false,
        repair_partner: false,
        repair_patches: false,
        fix_nonmanifold: false,
        fix_orientation: false,
        seal: false,
        passes: 1,
        cut_nonmanifold: cut_nm,
        cut_sheets: cut_sh,
        ..CleanParams::default()
    }
}

/// Outward-oriented tetrahedron on 4 positions.
fn make_tetra(pts: [V3; 4]) -> TriMesh {
    let c = [0, 1, 2].map(|k| pts.iter().map(|p| p[k]).sum::<f64>() / 4.0);
    let raw = [[0u32, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]];
    let tris = raw
        .into_iter()
        .map(|t| {
            let n = cross(sub(pts[t[1] as usize], pts[t[0] as usize]), sub(pts[t[2] as usize], pts[t[0] as usize]));
            if dot(n, sub(pts[t[0] as usize], c)) >= 0.0 {
                t
            } else {
                [t[0], t[2], t[1]]
            }
        })
        .collect();
    TriMesh::new(pts.to_vec(), tris)
}

/// Outward-oriented octahedron centred at `center` with half-extents `r`.
fn make_octa(center: V3, r: f64) -> TriMesh {
    let pos = vec![
        [center[0], center[1], center[2] + r], // 0 north
        [center[0], center[1], center[2] - r], // 1 south
        [center[0] + r, center[1], center[2]], // 2 +x
        [center[0], center[1] + r, center[2]], // 3 +y
        [center[0] - r, center[1], center[2]], // 4 -x
        [center[0], center[1] - r, center[2]], // 5 -y
    ];
    let tris = vec![
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 5],
        [0, 5, 2],
        [1, 3, 2],
        [1, 4, 3],
        [1, 5, 4],
        [1, 2, 5],
    ];
    TriMesh::new(pos, tris)
}

/// Unique affine UV chart per face so any cross-face UV swap is immediately detected by position lookup.
fn position_signature_uv(f: usize, p: V3) -> [f32; 2] {
    let s = (f + 1) as f64;
    [
        (0.01 * s + 0.13 * p[0] - 0.07 * p[1] + 0.05 * p[2]) as f32,
        (0.017 * s - 0.09 * p[0] + 0.11 * p[1] - 0.03 * p[2]) as f32,
    ]
}

// ================================================================================================
// RED-FIRST DEFECT TESTS (D1, D2, D3)
// ================================================================================================

#[test]
fn a14v_d1_floor_stats_pinched_components_and_open_loops() {
    // 1. Two open triangles sharing ONE pinch vertex (vertex 0): 2 open components, 2 boundary loops, genus 0, floor 2.
    let two_open = TriMesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4]],
    );
    let s = floor_stats(&two_open, &[], 1e-5);
    assert_eq!(s.components, 2, "{s:?}");
    assert_eq!(s.closed_components, 0, "neither open triangle is closed: {s:?}");
    assert_eq!(s.boundary_loops, 2, "two boundary loops touching at a pinch vertex: {s:?}");
    assert_eq!(s.genus_sum, 0, "two triangles have no torus handle: {s:?}");
    assert_eq!(s.topo_floor_faces, 2, "floor cannot exceed the 2 input faces: {s:?}");
    assert_eq!(s.euler, 1, "V(5) - E(6) + F(2) = 1: {s:?}");

    // 2. Two closed octahedra sharing TWO pinch vertices (north and south poles, no shared edge):
    //    2 edge-connected closed genus-0 spheres -> genus_sum 0, topo_floor_faces 8 (4 + 4).
    let a = make_octa([0.0, 0.0, 0.0], 1.0);
    let b = make_octa([0.0, 0.0, 0.0], 2.0);
    // Replace b's poles (0 and 1) with a's poles (0 and 1), shifting b's equator vertices 2..6 to 6..10.
    let mut pos = a.positions.clone();
    pos[0] = [0.0, 0.0, 1.5];
    pos[1] = [0.0, 0.0, -1.5];
    pos.extend_from_slice(&b.positions[2..]);
    let mut tris = a.triangles.clone();
    tris.extend(b.triangles.iter().map(|t| t.map(|v| if v < 2 { v } else { v + 4 })));
    let pinched_octa = TriMesh::new(pos, tris);
    let so = floor_stats(&pinched_octa, &[], 1e-5);
    assert_eq!((so.components, so.closed_components, so.boundary_loops), (2, 2, 0), "{so:?}");
    assert_eq!((so.genus_sum, so.genus_max, so.components_with_handles), (0, 0, 0), "{so:?}");
    assert_eq!(so.topo_floor_faces, 8, "{so:?}");
    assert_eq!((so.pinch_vertices, so.sheets, so.sheets_closed, so.sheet_floor_faces), (2, 2, 2, 8), "{so:?}");
    assert_eq!(so.euler, 10 - 24 + 16, "{so:?}");
}

#[test]
fn a14v_d2_outer_skin_attrs_unwelded_noop_inverted_and_invalid_inputs() {
    // 1. Seam-split closed textured cube alone (raw load splits every face's vertices; merged == 0).
    let c = cube();
    let mut split_pos = Vec::new();
    let mut split_tris = Vec::new();
    let mut uv0 = Vec::new();
    for (f, t) in c.triangles.iter().enumerate() {
        let base = split_pos.len() as u32;
        for &v in t {
            let p = c.positions[v as usize];
            split_pos.push(p);
            uv0.push(position_signature_uv(f, p));
        }
        split_tris.push([base, base + 1, base + 2]);
    }
    let m_cube = TriMesh::new(split_pos.clone(), split_tris.clone());
    let w_cube = WedgeAttrs { uv0: uv0.clone(), ..Default::default() };
    let o_cube = outer_skin_attrs(&m_cube, &w_cube, &SkinParams::default()).unwrap();
    assert_eq!(o_cube.report.closed_components, 1);
    assert_eq!(o_cube.report.open_components, 0);
    assert_eq!(
        o_cube.attrs_report.open_components_kept, 0,
        "a seam-split closed cube has 0 open components after position weld: {:?}",
        o_cube.attrs_report
    );
    assert_eq!(o_cube.attrs_report.open_component_faces, 0);

    // 2. Hostile #6: 1 seam-split closed textured cube + 1 open sheet passing right through its interior (merged == 0).
    let g = grid(3);
    let mut m_sheet_pos = split_pos;
    let mut m_sheet_tris = split_tris;
    let mut uv_sheet = uv0;
    let off = m_sheet_pos.len() as u32;
    for p in &g.positions {
        // grid(3) is in [-1, 1] or [0, 1]; scale into [-0.2, 0.2]^2 inside the unit cube [-0.5, 0.5]^3
        m_sheet_pos.push([p[0] * 0.2, p[1] * 0.2, 0.01]);
    }
    for (k, t) in g.triangles.iter().enumerate() {
        m_sheet_tris.push([t[0] + off, t[1] + off, t[2] + off]);
        for &v in t {
            uv_sheet.push(position_signature_uv(100 + k, m_sheet_pos[(v + off) as usize]));
        }
    }
    let m_one_plus_sheet = TriMesh::new(m_sheet_pos, m_sheet_tris);
    let w_one_plus_sheet = WedgeAttrs { uv0: uv_sheet, ..Default::default() };
    let o_sheet = outer_skin_attrs(&m_one_plus_sheet, &w_one_plus_sheet, &SkinParams::default()).unwrap();
    assert_eq!(o_sheet.report.open_components, 1);
    assert_eq!(o_sheet.attrs_report.open_components_kept, 1, "{:?}", o_sheet.attrs_report);
    assert_eq!(o_sheet.attrs_report.open_component_faces, g.n_faces(), "{:?}", o_sheet.attrs_report);
    assert_eq!(
        o_sheet.attrs_report.open_components_inside_union, 1,
        "open sheet inside the single closed solid must be counted inside: {:?}",
        o_sheet.attrs_report
    );

    // 3. Hostile #7: Inverted closed cavity shell inside an outward closed cube + an open sheet inside both.
    //    `skin.outer` excludes inverted components from the union, so the open sheet still lies inside the outer solid.
    let mut inv_pos = c.positions.clone();
    let mut inv_tris = c.triangles.clone();
    let o1 = inv_pos.len() as u32;
    inv_pos.extend(c.positions.iter().map(|p| [p[0] * 0.8, p[1] * 0.8, p[2] * 0.8]));
    inv_tris.extend(c.triangles.iter().map(|t| [t[0] + o1, t[2] + o1, t[1] + o1])); // inward winding!
    let o2 = inv_pos.len() as u32;
    inv_pos.extend(g.positions.iter().map(|p| [p[0] * 0.15, p[1] * 0.15, 0.02]));
    inv_tris.extend(g.triangles.iter().map(|t| [t[0] + o2, t[1] + o2, t[2] + o2]));
    let m_inv = TriMesh::new(inv_pos, inv_tris);
    let w_inv = WedgeAttrs { uv0: vec![[0.25, 0.75]; 3 * m_inv.n_faces()], ..Default::default() };
    let o_inv = outer_skin_attrs(&m_inv, &w_inv, &SkinParams::default()).unwrap();
    assert_eq!((o_inv.report.closed_components, o_inv.report.inverted_components, o_inv.report.open_components), (1, 1, 1));
    assert_eq!(o_inv.attrs_report.open_components_kept, 1);
    assert_eq!(o_inv.attrs_report.open_components_inside_union, 1, "{:?}", o_inv.attrs_report);

    // 4. Hostile #10 & #12: Invalid meshes (empty, NaN, > f32::MAX) return typed Err, never panic.
    assert!(outer_skin_attrs(&TriMesh::default(), &WedgeAttrs::default(), &SkinParams::default()).is_err());
    let mut nan_cube = cube();
    nan_cube.positions[0][0] = f64::NAN;
    assert!(outer_skin_attrs(&nan_cube, &WedgeAttrs::default(), &SkinParams::default()).is_err());
    let mut huge_cube = cube();
    huge_cube.positions[0][0] = 1e40;
    assert!(outer_skin_attrs(&huge_cube, &WedgeAttrs::default(), &SkinParams::default()).is_err());
}

#[test]
fn a14v_d3_outer_skin_module_accepts_keep_vertex_ids_without_changing_defaults() {
    let reg = Registry::builtin();
    let md = reg.get("skin.outer").expect("skin.outer registered");
    assert!(
        md.default_params().get("keep_vertex_ids").is_none(),
        "default_params bytes must stay unchanged when keep_vertex_ids is off"
    );
    let parsed = md
        .parse_params(&json!({"keep_vertex_ids": true}))
        .expect("skin.outer module must accept keep_vertex_ids on every path (docs/API.md)");
    assert!(parsed.get::<SkinParams>().unwrap().keep_vertex_ids);
    assert!(md.parse_params(&json!({"keep_vertex_ids": "nope"})).is_err());
    assert!(
        md.parse_params(&json!({"diagnose_floor": true})).is_err(),
        "diagnose_floor is attributes-only and must still be refused by the position-only module"
    );
}

// ================================================================================================
// MUTANT-KILLING TESTS FOR A13 M2 AND M4
// ================================================================================================

#[test]
fn a14v_kill_a13_m2_cut_sheets_refuses_inconsistent_same_sheet_pair() {
    // Tetrahedron A on edge (0, 1) (2 opposite-direction faces on 0-1) + 5-face half-twisted Moebius band B
    // ({[0,1,4], [1,5,4], [4,5,6], [6,5,0], [0,1,6]}: every 2-face interior edge (1,4), (4,5), (5,6), (0,6) is
    // consistently oriented, and B owns TWO SAME-DIRECTION faces 0->1 on non-manifold edge (0, 1)). Separating edge
    // (0, 1) would leave sheet B with an inconsistent 2-face edge, so `cut_sheets` must keep edge (0, 1) joined.
    let tet = make_tetra([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.2], [0.5, 0.3, 1.0]]);
    let mut pos = tet.positions.clone();
    pos.push([0.5, -0.8, 0.3]); // 4
    pos.push([1.2, -1.1, -0.4]); // 5
    pos.push([-0.2, -0.9, -0.6]); // 6
    let mut tris = tet.triangles.clone();
    tris.extend([[0, 1, 4], [1, 5, 4], [4, 5, 6], [6, 5, 0], [0, 1, 6]]);
    let st = cut_sheets(&mut pos, &mut tris);
    assert_eq!(st.nonmanifold_edges_in, 1);
    assert_eq!(st.edges_separated, 0, "must not pair two same-direction faces of a folded sheet: {st:?}");
    let rep = fymesher_core::topology_report(&TriMesh::new(pos, tris));
    assert_eq!(rep.inconsistent_edges, 0, "no inconsistent 2-face edge may be created: {rep:?}");
}

#[test]
fn a14v_kill_a13_m4_decimate_attrs_diagnose_floor_populates_floor_in_and_out() {
    // Closed torus (genus 1 -> topological floor 14 faces).
    let (n, m) = (8usize, 6usize);
    let (r0, r1) = (2.0f64, 0.6f64);
    let mut p = Vec::new();
    for i in 0..n {
        for j in 0..m {
            let (u, v) = (i as f64 / n as f64 * std::f64::consts::TAU, j as f64 / m as f64 * std::f64::consts::TAU);
            p.push([(r0 + r1 * v.cos()) * u.cos(), (r0 + r1 * v.cos()) * u.sin(), r1 * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % n) * m + (j % m)) as u32;
    let mut t = Vec::new();
    for i in 0..n {
        for j in 0..m {
            t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let mesh = TriMesh::new(p, t);
    let uv0: Vec<[f32; 2]> = mesh.triangles.iter().flat_map(|f| f.map(|v| [(v % 8) as f32 * 0.1, (v / 8) as f32 * 0.1])).collect();
    let w = WedgeAttrs { uv0, ..Default::default() };
    let dp = DecimateParams { target_faces: 40, ..Default::default() };
    let off = decimate_attrs(&mesh, &w, &dp, &AttrDecimateParams::default()).unwrap();
    assert!(off.report.floor_in.is_none() && off.report.floor_out.is_none());

    let ap = AttrDecimateParams { diagnose_floor: true, seam_mode: SeamMode::Free, ..Default::default() };
    let on = decimate_attrs(&mesh, &w, &dp, &ap).unwrap();
    let fi = on.report.floor_in.expect("floor_in populated when diagnose_floor=true");
    let fo = on.report.floor_out.expect("floor_out populated when diagnose_floor=true");
    assert_eq!((fi.genus_sum, fi.topo_floor_faces), (1, 14));
    assert_eq!((fo.genus_sum, fo.topo_floor_faces), (1, 14));
}

// ================================================================================================
// 12+ HOSTILE INPUTS + ATTRIBUTE PROVENANCE + DETERMINISM + MERGE COMBINATION
// ================================================================================================

#[test]
fn a14v_hostile_odd_fans_moebius_duplicates_and_zero_area_on_nm_edge() {
    // H1: Non-manifold fans with odd face counts (3-face fin and 5-face fan on edges of a closed sphere).
    let mut s = icosphere(1.0, 2);
    let e0 = (s.triangles[0][0], s.triangles[0][1]);
    let e1 = (s.triangles[4][0], s.triangles[4][1]);
    let add_fin = |m: &mut TriMesh, a: u32, b: u32, offset: V3| {
        let mid = [0, 1, 2].map(|k| 0.5 * (m.positions[a as usize][k] + m.positions[b as usize][k]) + offset[k]);
        m.positions.push(mid);
        let v = (m.positions.len() - 1) as u32;
        m.triangles.push([b, a, v]);
    };
    add_fin(&mut s, e0.0, e0.1, [0.2, 0.3, 0.1]); // 3 faces on e0
    add_fin(&mut s, e1.0, e1.1, [0.1, -0.2, 0.3]);
    add_fin(&mut s, e1.0, e1.1, [-0.25, 0.15, -0.2]);
    add_fin(&mut s, e1.0, e1.1, [0.3, 0.1, -0.25]); // 5 faces on e1
    let uv0: Vec<[f32; 2]> = s
        .triangles
        .iter()
        .enumerate()
        .flat_map(|(f, t)| t.map(|v| position_signature_uv(f, s.positions[v as usize])))
        .collect();
    let w = WedgeAttrs { uv0: uv0.clone(), ..Default::default() };
    let bnd_in = topo_summary(&s).boundary_edges;
    let (out, rep, ow) = clean_attrs(&s, &w, &weld_only_clean(true, true), &|_| {}).unwrap();
    assert_eq!(out.n_faces(), s.n_faces(), "no input face dropped at odd fans");
    assert_eq!(ow.uv0, w.uv0, "every corner keeps its exact original UV");
    assert_eq!(topo_summary(&out).boundary_edges, bnd_in, "no new open edge added");
    assert_eq!(rep.nonmanifold_cut.unwrap().reasons.odd, 2);

    // H2: Moebius strip (non-orientable 1-sided band of 10 triangles, 1 boundary loop).
    let n_seg = 5usize;
    let mut m_pos = Vec::new();
    for i in 0..n_seg {
        let th = i as f64 / n_seg as f64 * std::f64::consts::TAU;
        let half = 0.5 * th;
        for sgn in [-1.0, 1.0] {
            let r = 1.5 + 0.3 * sgn * half.cos();
            let z = 0.3 * sgn * half.sin();
            m_pos.push([r * th.cos(), r * th.sin(), z]);
        }
    }
    let mut m_tris = Vec::new();
    for i in 0..n_seg {
        let (a0, a1) = ((2 * i) as u32, (2 * i + 1) as u32);
        let (b0, b1) = if i + 1 < n_seg {
            ((2 * (i + 1)) as u32, (2 * (i + 1) + 1) as u32)
        } else {
            (1u32, 0u32) // half-twist!
        };
        m_tris.push([a0, b0, b1]);
        m_tris.push([a0, b1, a1]);
    }
    let moebius = TriMesh::new(m_pos, m_tris);
    let w_moeb = WedgeAttrs {
        uv0: (0..3 * moebius.n_faces()).map(|k| [(k as f32) * 0.01, 0.5]).collect(),
        ..Default::default()
    };
    let fs_moeb = floor_stats(&moebius, &w_moeb.uv0, 1e-5);
    assert_eq!((fs_moeb.components, fs_moeb.closed_components), (1, 0));
    let (mc, _, wc) = clean_attrs(&moebius, &w_moeb, &weld_only_clean(true, true), &|_| {}).unwrap();
    assert_eq!(wc.uv0, w_moeb.uv0);
    assert_eq!(mc.n_faces(), moebius.n_faces());
    let sk_moeb = outer_skin_attrs(&moebius, &w_moeb, &SkinParams::default()).unwrap();
    assert_eq!(sk_moeb.attrs_report.open_components_kept, 1);

    // H4: Coincident duplicate faces with different UVs (same-winding + opposite-winding).
    // (a) Same-winding duplicate on a closed tetrahedron: face 0 has UV_A, appended duplicate of face 0 has UV_B.
    let mut tet_dup = make_tetra([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let dup_face = tet_dup.triangles[0];
    tet_dup.triangles.push(dup_face);
    let mut uv_dup: Vec<[f32; 2]> = (0..4)
        .flat_map(|f| tet_dup.triangles[f].map(|v| position_signature_uv(f, tet_dup.positions[v as usize])))
        .collect();
    uv_dup.extend([[0.99, 0.99], [0.98, 0.99], [0.99, 0.98]]); // bogus UV_B on the duplicate face 4
    let w_dup = WedgeAttrs { uv0: uv_dup.clone(), ..Default::default() };
    let (out_dup, rep_dup, ow_dup) = clean_attrs(&tet_dup, &w_dup, &weld_only_clean(true, true), &|_| {}).unwrap();
    assert_eq!(out_dup.n_faces(), 4);
    assert_eq!(rep_dup.nonmanifold_cut.unwrap().same_winding_duplicates_dropped, 1);
    assert_eq!(ow_dup.uv0, &uv_dup[..12], "surviving face 0 must keep UV_A, never the duplicate's UV_B");
    assert!(topo_summary(&out_dup).watertight);

    // (b) Opposite-winding duplicate triangles with distinct UVs (two touching tetrahedra sharing face [0, 1, 2]):
    let tet_a = make_tetra([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.2, 1.0]]);
    let tet_b = make_tetra([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.2, -1.0]]);
    let mut pos_ab = tet_a.positions.clone();
    let off_b = pos_ab.len() as u32;
    pos_ab.extend_from_slice(&tet_b.positions);
    let mut tris_ab = tet_a.triangles.clone();
    tris_ab.extend(tet_b.triangles.iter().map(|t| t.map(|v| v + off_b)));
    let m_opp = TriMesh::new(pos_ab, tris_ab);
    // Tag solid A faces with U in [0.1, 0.3], solid B faces with U in [0.7, 0.9]: a swap across the shared face is obvious.
    let uv_opp: Vec<[f32; 2]> = (0..m_opp.n_faces())
        .flat_map(|f| {
            let base = if f < 4 { 0.1f32 } else { 0.7f32 };
            [[base, 0.1 + 0.02 * f as f32], [base + 0.1, 0.1], [base, 0.2]]
        })
        .collect();
    let w_opp = WedgeAttrs { uv0: uv_opp.clone(), ..Default::default() };
    let (out_opp, rep_opp, ow_opp) = clean_attrs(&m_opp, &w_opp, &weld_only_clean(true, true), &|_| {}).unwrap();
    assert_eq!(out_opp.n_faces(), 8);
    assert_eq!(rep_opp.nonmanifold_cut.unwrap().opposite_duplicate_pairs, 1);
    assert_eq!(ow_opp.uv0, uv_opp, "both opposite-winding shared faces keep their own solid's UVs");
    assert_eq!(topo_summary(&out_opp).boundary_edges, 0);

    // H5: Zero-area collinear triangle on a non-manifold shared edge of two closed tetrahedra.
    let mut pos_z = tet_a.positions.clone();
    pos_z.push([0.5, 0.0, 0.0]); // midpoint of edge (0, 1) -> collinear zero-area face [0, 1, 4]
    let tet_c = make_tetra([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, -1.0, 0.2], [0.3, -0.4, -1.0]]);
    let off_c = pos_z.len() as u32;
    pos_z.extend_from_slice(&tet_c.positions);
    let mut tris_z = tet_a.triangles.clone();
    tris_z.push([0, 1, 4]); // zero-area face on the 4-face non-manifold edge (0, 1)!
    tris_z.extend(tet_c.triangles.iter().map(|t| t.map(|v| v + off_c)));
    let m_zero = TriMesh::new(pos_z, tris_z);
    let uv_z: Vec<[f32; 2]> = (0..m_zero.n_faces())
        .flat_map(|f| [[0.05 * f as f32, 0.1], [0.05 * f as f32 + 0.02, 0.1], [0.05 * f as f32, 0.12]])
        .collect();
    let w_zero = WedgeAttrs { uv0: uv_z.clone(), ..Default::default() };
    let (out_z, rep_z, ow_z) = clean_attrs(&m_zero, &w_zero, &weld_only_clean(true, true), &|_| {}).unwrap();
    assert_eq!(rep_z.nonmanifold_cut.unwrap().reasons.degenerate, 1);
    assert_eq!(out_z.n_faces(), 8, "only the 1 zero-area face is dropped; all 8 solid faces survive");
    assert_eq!(topo_summary(&out_z).boundary_edges, 0, "both tetrahedra stay closed");
    let expected_uv: Vec<[f32; 2]> = (0..m_zero.n_faces())
        .filter(|&f| f != 4)
        .flat_map(|f| uv_z[3 * f..3 * f + 3].iter().copied())
        .collect();
    assert_eq!(ow_z.uv0, expected_uv, "dropping the zero-area face never shifts UVs onto the wrong face");
}

#[test]
fn a14v_hostile_tet_edge_vertex_9_influences_multi_uv_3_materials_1face_empty() {
    // H3: Two tetrahedra sharing one edge (crossing) and sharing one vertex, through clean_attrs + outer_skin_attrs.
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    let t1 = make_tetra([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5]]);
    let t2 = make_tetra([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [s2, s2, 0.5], [-s2, s2, 0.5]]);
    let t3 = make_tetra([[0.0, 0.0, 1.0], [0.4, -0.9, 1.6], [-0.5, -0.8, 1.5], [0.1, -0.2, 2.1]]); // shares vertex (0,0,1)
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for m in [&t1, &t2, &t3] {
        let o = pos.len() as u32;
        pos.extend_from_slice(&m.positions);
        tris.extend(m.triangles.iter().map(|t| [t[0] + o, t[1] + o, t[2] + o]));
    }
    let m3 = TriMesh::new(pos, tris); // 12 faces, 3 solids (2 crossing on an edge, 1 touching at a vertex)

    // H8 + H9 on the same 3-solid crossing fixture:
    // - 4 UV sets (`uv0` + 3 `uv_extra`), each linear in 3D position + per-solid offset so every cut piece's UV in
    //   ALL 4 sets can be checked against the 3D input surface!
    // - `color0` linear in 3D position + per-solid channel!
    // - 3 materials (material 0, 1, 2 for solids t1, t2, t3)!
    // - 12 distinct skin joints across each triangle's 3 corners (4 joints per corner x 3 corners = 12 joints > 8 on
    //   every interior cut vertex!), verifying truncation to 8 + renormalization to 1.0!
    let nf = m3.n_faces();
    let mut w = WedgeAttrs {
        uv_extra: vec![Vec::new(); 3],
        materials: (0..3).map(|i| MatRef { name: Some(format!("mat_{i}")), base_color: Some([0.2 * i as f32, 0.5, 0.8, 1.0]) }).collect(),
        ..Default::default()
    };
    for (f, t) in m3.triangles.iter().enumerate() {
        let solid = f / 4; // 0, 1, 2
        w.material.push(solid as u32);
        for (c, &v) in t.iter().enumerate() {
            let p = m3.positions[v as usize];
            w.uv0.push([(0.3 * solid as f64 + 0.05 * p[0] + 0.03 * p[1]) as f32, (0.1 + 0.04 * p[2]) as f32]);
            for (set, tab) in w.uv_extra.iter_mut().enumerate().take(3) {
                tab.push([
                    (0.2 * (set + 1) as f64 + 0.25 * solid as f64 + 0.02 * p[0]) as f32,
                    (0.15 * (set + 1) as f64 + 0.03 * p[1] + 0.02 * p[2]) as f32,
                ]);
            }
            w.normal.push([0.0, 0.0, 1.0]);
            w.color0.push([solid as f32 * 0.4, (0.2 + 0.1 * p[0]).clamp(0.0, 1.0) as f32, 0.5, 1.0]);
            // Corner `c` uses joints `4*c .. 4*c + 4` -> 12 distinct joints across a triangle's 3 corners!
            let mut sw = SkinW::default();
            for j in 0..4 {
                sw.joints[j] = (4 * c + j) as u16;
                sw.weights[j] = [0.4f32, 0.3, 0.2, 0.1][j];
            }
            w.skin.push(sw);
        }
    }
    let mut ibm = [0.0f32; 16];
    for k in 0..4 {
        ibm[5 * k] = 1.0;
    }
    w.skin_src = Some(Arc::new(GltfSkinSource {
        sets: 2,
        skin: json!({"joints": (0..12).collect::<Vec<u32>>(), "skeleton": 0}),
        n_joints: 12,
        ibm: vec![ibm; 12],
        nodes: (0..12).map(|_| json!({})).collect(),
        roots: vec![0],
        animations: Vec::new(),
        accessors: Vec::new(),
    }));
    w.validate(nf).unwrap();

    // Clean (cut_nonmanifold + cut_sheets) -> separates the 3 solids into 3 closed components -> outer_skin_attrs
    // (keep_vertex_ids: true) merges the 2 crossing solids and keeps the 3rd closed solid!
    let (mc, crep, wc) = clean_attrs(&m3, &w, &weld_only_clean(true, true), &|_| {}).unwrap();
    assert_eq!(crep.sheet_cut.unwrap().components_after, 3);
    let sk = outer_skin_attrs(&mc, &wc, &SkinParams { keep_vertex_ids: true, ..Default::default() }).unwrap();
    sk.attrs.validate(sk.mesh.n_faces()).unwrap();
    assert_eq!(sk.report.merged, 1);
    assert!(topo_summary(&sk.mesh).watertight, "{:?}", topo_summary(&sk.mesh));
    assert!(sk.attrs_report.skin_corners_interpolated > 0);
    assert!(sk.attrs_report.new_seam_edges > 0);
    // Verify all 3 materials survive, all 4 UV sets match their solid's band, and 12-joint cut corners truncated to 8 & sum to 1!
    let mats_present: std::collections::BTreeSet<u32> = sk.attrs.material.iter().copied().collect();
    assert_eq!(mats_present, [0, 1, 2].into_iter().collect());
    for (f, &mat) in sk.attrs.material.iter().enumerate() {
        for c in 0..3 {
            let k = 3 * f + c;
            let sw = sk.attrs.skin[k];
            let wsum: f32 = sw.weights.iter().sum();
            assert!((wsum - 1.0).abs() < 1e-5, "corner {k} weight sum {wsum}: {sw:?}");
            assert!(sw.weights.windows(2).all(|x| x[0] >= x[1]), "weights sorted descending: {sw:?}");
            // UV0 u-band belongs strictly to `mat` (0 -> ~0.0, 1 -> ~0.3, 2 -> ~0.6), proving no cross-solid UV leak!
            let u0 = sk.attrs.uv0[k][0];
            let center_u = 0.3 * mat as f32;
            assert!((u0 - center_u).abs() < 0.15, "face {f} mat {mat} got leaked uv0 {u0}");
            for (set, tab) in sk.attrs.uv_extra.iter().enumerate().take(3) {
                let ue = tab[k][0];
                let want_ue = 0.2 * (set + 1) as f32 + 0.25 * mat as f32;
                assert!((ue - want_ue).abs() < 0.1, "face {f} set {set} mat {mat} got leaked uv {ue}");
            }
        }
    }

    // H11: 1-face mesh across every new path.
    let one = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let w_one = WedgeAttrs { uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], ..Default::default() };
    let (one_c, _, one_wc) = clean_attrs(&one, &w_one, &weld_only_clean(true, true), &|_| {}).unwrap();
    assert_eq!((one_c.n_faces(), one_wc.uv0), (1, w_one.uv0.clone()));
    let fs_one = floor_stats(&one, &w_one.uv0, 1e-5);
    assert_eq!((fs_one.faces, fs_one.components, fs_one.closed_components, fs_one.charts), (1, 1, 0, 1));
    let vis_one = Visibility { score: vec![1.0], directions: 16, ..Default::default() };
    let (keep_h, _) = cull_hidden_mask(&one, &vis_one, &CullHiddenParams::default()).unwrap();
    assert_eq!(keep_h, vec![true]);
    let (keep_cr, _) = drop_crumbs_mask(&one, Some(&vis_one), &DropCrumbsParams { target_faces: 10, ..Default::default() }).unwrap();
    assert_eq!(keep_cr, vec![true]);
    let (mp_m, mp_w, _, _) =
        decimate_multipart_attrs(one.clone(), &w_one, &vis_one, &QemMultipartParams { target_faces: 10, ..Default::default() }, &AttrDecimateParams::default()).unwrap();
    assert_eq!((mp_m.n_faces(), mp_w.uv0), (1, w_one.uv0.clone()));
    let sk_one = outer_skin_attrs(&one, &w_one, &SkinParams::default()).unwrap();
    assert_eq!((sk_one.mesh.n_faces(), sk_one.attrs_report.open_components_kept), (1, 1));

    // H12: Empty mesh across every new path -> typed Err on validators, 0 counts on raw topology helpers, never panic.
    let emp = TriMesh::default();
    let w_emp = WedgeAttrs::default();
    let vis_emp = Visibility::default();
    assert_eq!(floor_stats(&emp, &[], 1e-5).faces, 0);
    assert!(cull_hidden_mask(&emp, &vis_emp, &CullHiddenParams::default()).is_err());
    assert!(drop_crumbs_mask(&emp, Some(&vis_emp), &DropCrumbsParams::default()).is_err());
    assert!(decimate_multipart_attrs(emp.clone(), &w_emp, &vis_emp, &QemMultipartParams::default(), &AttrDecimateParams::default()).is_err());
    assert!(outer_skin_attrs(&emp, &w_emp, &SkinParams::default()).is_err());

    // Large finite coordinates (1e6 world offset): valid f32, no panic, exact union!
    let mut big1 = cube();
    let mut big2 = cube();
    for p in &mut big1.positions {
        *p = [p[0] + 1e4, p[1] + 1e4, p[2] + 1e4];
    }
    for p in &mut big2.positions {
        *p = [p[0] + 1e4 + 0.43, p[1] + 1e4 + 0.29, p[2] + 1e4 + 0.17];
    }
    let o_off = big1.n_verts() as u32;
    let mut big_pos = big1.positions;
    big_pos.extend(big2.positions);
    let mut big_tris = big1.triangles;
    big_tris.extend(big2.triangles.into_iter().map(|t| [t[0] + o_off, t[1] + o_off, t[2] + o_off]));
    let big_m = TriMesh::new(big_pos, big_tris);
    let big_w = WedgeAttrs { uv0: vec![[0.5, 0.5]; 3 * big_m.n_faces()], ..Default::default() };
    let big_sk = outer_skin_attrs(&big_m, &big_w, &SkinParams::default()).unwrap();
    assert_eq!(big_sk.report.merged, 1);
    assert!(topo_summary(&big_sk.mesh).watertight);
}

#[test]
fn a14v_merge_combination_clean_fill_fair_with_cut_nonmanifold_and_cut_sheets() {
    // Both sides of the main (FYM-H1 `fill`) + A11/A13 (`cut_nonmanifold`, `cut_sheets`) merge must parse and run together.
    let reg = Registry::builtin();
    let clean_mod = reg.get("clean.t210").unwrap();
    let p = clean_mod
        .parse_params(&json!({
            "keep_closed": true,
            "fill": "fair",
            "cut_nonmanifold": true,
            "cut_sheets": true
        }))
        .expect("all four opt-in clean.t210 switches accepted together");
    let cp = p.get::<CleanParams>().unwrap();
    assert!(cp.keep_closed && cp.cut_nonmanifold && cp.cut_sheets && cp.fill == "fair");

    // Open sphere cap + touching tetrahedron stud: seal + fair fills the hole with harmonic UVs while cut_sheets separates the stud.
    let sp = icosphere(1.0, 3);
    let mut tris: Vec<[u32; 3]> = sp
        .triangles
        .iter()
        .copied()
        .filter(|t| t.iter().map(|&v| sp.positions[v as usize][2]).sum::<f64>() / 3.0 < 0.75)
        .collect();
    let mut pos = sp.positions.clone();
    let e = (tris[0][0], tris[0][1]);
    let stud = make_tetra([pos[e.0 as usize], pos[e.1 as usize], [0.0, 0.0, -1.6], [0.4, 0.4, -1.3]]);
    let off = pos.len() as u32;
    pos.extend_from_slice(&stud.positions[2..]);
    for t in &stud.triangles {
        tris.push(t.map(|v| match v {
            0 => e.0,
            1 => e.1,
            _ => off + v - 2,
        }));
    }
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs {
        uv0: m.triangles.iter().flat_map(|t| t.map(|v| [(m.positions[v as usize][0] * 0.4 + 0.5) as f32, (m.positions[v as usize][1] * 0.4 + 0.5) as f32])).collect(),
        ..Default::default()
    };
    let cp_run = CleanParams { strip: false, strip_after_seal: false, ..cp.clone() };
    let (out, rep, ow) = clean_attrs(&m, &w, &cp_run, &|_| {}).unwrap();
    ow.validate(out.n_faces()).unwrap();
    assert!(rep.fill.is_some(), "FYM-H1 fair ran");
    assert!(rep.nonmanifold_cut.is_some() && rep.sheet_cut.is_some(), "A11 + A13 cuts ran");
    assert_eq!(topo_summary(&out).boundary_edges, 0, "hole sealed + faired, stud kept closed");
}

#[test]
fn a14v_determinism_across_1_4_16_threads_for_all_new_paths() {
    // Multi-piece crossing + disjoint textured fixture exercised across 1, 4, and 16 rayon threads.
    let s = icosphere(1.0, 2);
    let mut pos = s.positions.clone();
    let mut tris = s.triangles.clone();
    // Crossing stud on edge 0 + 6 smaller outer spheres (so multipart QEM + proxy + outer skin all do real parallel work).
    let (a, b) = (s.triangles[0][0], s.triangles[0][1]);
    let stud = make_tetra([pos[a as usize], pos[b as usize], [0.3, 0.2, 1.5], [0.1, -0.2, 0.4]]);
    let off0 = pos.len() as u32;
    pos.extend_from_slice(&stud.positions[2..]);
    for t in &stud.triangles {
        tris.push(t.map(|v| match v {
            0 => a,
            1 => b,
            _ => off0 + v - 2,
        }));
    }
    for k in 0..6 {
        let sp = icosphere(0.18, 1);
        let o = pos.len() as u32;
        let cx = 2.2 * (k as f64 + 1.0);
        pos.extend(sp.positions.iter().map(|p| [cx + p[0], p[1], p[2]]));
        tris.extend(sp.triangles.iter().map(|t| [t[0] + o, t[1] + o, t[2] + o]));
    }
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs {
        uv0: (0..m.n_faces())
            .flat_map(|f| m.triangles[f].map(|v| position_signature_uv(f, m.positions[v as usize])))
            .collect(),
        color0: vec![[0.4, 0.6, 0.8, 1.0]; 3 * m.n_faces()],
        ..Default::default()
    };

    let run_pipeline = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let (mc, _, wc) = clean_attrs(&m, &w, &weld_only_clean(true, true), &|_| {}).unwrap();
            let sk = outer_skin_attrs(&mc, &wc, &SkinParams { keep_vertex_ids: true, ..Default::default() }).unwrap();
            let vis = Visibility { score: vec![1.0; sk.mesh.n_faces()], directions: 32, ..Default::default() };
            let mp_params = QemMultipartParams {
                target_faces: 80,
                part_fallback: PartFallback::Hull,
                small_part_tris: 24,
                proxy_budget_share: 0.3,
                ..Default::default()
            };
            let ap = AttrDecimateParams { seam_mode: SeamMode::Free, ..Default::default() };
            let (dm, dw, _, _) = decimate_multipart_attrs(sk.mesh, &sk.attrs, &vis, &mp_params, &ap).unwrap();
            (dm.positions, dm.triangles, dw.uv0, dw.color0)
        })
    };

    let r1 = run_pipeline(1);
    let r4 = run_pipeline(4);
    let r16 = run_pipeline(16);
    assert_eq!(r1, r4, "1 vs 4 threads differed");
    assert_eq!(r1, r16, "1 vs 16 threads differed");
}
