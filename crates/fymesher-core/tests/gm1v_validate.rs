//! FYM-GM1v validation & mutant-killing tests for generated-mesh consolidation (`weld.components`, `skin.outer`,
//! `clean.t210` `keep_closed`, and `router::exec` multi-save `quad_lod_dir` watertight checking).

use std::collections::HashMap;

use fymesher_core::asset::{Asset, Provenance};
use fymesher_core::attrs::outer::outer_skin_attrs;
use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::clean::{clean, clean_owned, CleanParams};
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::router::exec::{execute, ExecOpts};
use fymesher_core::router::plan_recipe;
use fymesher_core::router::recipe::Recipe;
use fymesher_core::skin::{outer_skin, SkinParams};
use fymesher_core::watertight::topo_summary;
use fymesher_core::zip::{topo, zip_components, ZipParams};
use fymesher_core::TriMesh;

fn signed_vol(m: &TriMesh) -> f64 {
    let Some(f0) = m.triangles.first() else { return 0.0 };
    let o = m.positions[f0[0] as usize];
    m.triangles
        .iter()
        .map(|t| {
            let a = [m.positions[t[0] as usize][0] - o[0], m.positions[t[0] as usize][1] - o[1], m.positions[t[0] as usize][2] - o[2]];
            let b = [m.positions[t[1] as usize][0] - o[0], m.positions[t[1] as usize][1] - o[1], m.positions[t[1] as usize][2] - o[2]];
            let c = [m.positions[t[2] as usize][0] - o[0], m.positions[t[2] as usize][1] - o[1], m.positions[t[2] as usize][2] - o[2]];
            (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0
        })
        .sum()
}

fn make_box(lo: [f64; 3], hi: [f64; 3], flip: bool) -> TriMesh {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let pos = vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x0, y1, z0],
        [x1, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x0, y1, z1],
        [x1, y1, z1],
    ];
    let mut tris = vec![
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    if flip {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    TriMesh::new(pos, tris)
}

fn concat_meshes(parts: &[TriMesh]) -> TriMesh {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for m in parts {
        let off = pos.len() as u32;
        pos.extend_from_slice(&m.positions);
        tris.extend(m.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    TriMesh::new(pos, tris)
}

fn moved(m: &TriMesh, off: [f64; 3], scale: f64, flip: bool) -> TriMesh {
    let pos = m
        .positions
        .iter()
        .map(|p| [p[0] * scale + off[0], p[1] * scale + off[1], p[2] * scale + off[2]])
        .collect();
    let mut tris = m.triangles.clone();
    if flip {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    TriMesh::new(pos, tris)
}

fn rot_xyz(pos: &[[f64; 3]], ax: f64, ay: f64, az: f64, pivot: [f64; 3]) -> Vec<[f64; 3]> {
    let (sa, ca) = ax.sin_cos();
    let (sb, cb) = ay.sin_cos();
    let (sc, cc) = az.sin_cos();
    pos.iter()
        .map(|p| {
            let (mut x, mut y, mut z) = (p[0] - pivot[0], p[1] - pivot[1], p[2] - pivot[2]);
            (y, z) = (ca * y - sa * z, sa * y + ca * z);
            (x, z) = (cb * x + sb * z, -sb * x + cb * z);
            (x, y) = (cc * x - sc * y, sc * x + cc * y);
            [x + pivot[0], y + pivot[1], z + pivot[2]]
        })
        .collect()
}

/// Build a closed box `[0,1]^3` split into Patch A (bottom + 4 side walls subdivided `n` times along the top rim) and
/// Patch B (coarse `1x1` top cap shifted by `+gap_rel * sqrt(3)` in z), then rotated generically in 3D so all 4 coarse
/// boundary edges span X, Y and Z.
fn split_tilted_tj_box(n: usize, gap_rel: f64) -> TriMesh {
    let mut pa_v = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let mut pa_f = vec![[0, 2, 1], [0, 3, 2]];
    let base_r = pa_v.len();
    for s in 0..n {
        pa_v.push([s as f64 / n as f64, 0.0, 1.0]);
    }
    for s in 0..n {
        pa_v.push([1.0, s as f64 / n as f64, 1.0]);
    }
    for s in 0..n {
        pa_v.push([1.0 - s as f64 / n as f64, 1.0, 1.0]);
    }
    for s in 0..n {
        pa_v.push([0.0, 1.0 - s as f64 / n as f64, 1.0]);
    }
    let nr = 4 * n;
    let corners_bot = [0u32, 1, 2, 3];
    for side in 0..4 {
        let b0 = corners_bot[side];
        let b1 = corners_bot[(side + 1) % 4];
        for k in 0..n {
            let t0 = (base_r + side * n + k) as u32;
            let t1 = (base_r + ((side * n + k + 1) % nr)) as u32;
            pa_f.push([b0, t1, t0]);
        }
        pa_f.push([b0, b1, (base_r + (((side + 1) * n) % nr)) as u32]);
    }
    let dz = gap_rel * 3.0_f64.sqrt();
    let pb_v = vec![[0.0, 0.0, 1.0 + dz], [1.0, 0.0, 1.0 + dz], [1.0, 1.0, 1.0 + dz], [0.0, 1.0, 1.0 + dz]];
    let pb_f = vec![[0, 1, 2], [0, 2, 3]];

    let pa_rot = rot_xyz(&pa_v, 0.61, 0.47, 0.39, [0.0; 3]);
    let pb_rot = rot_xyz(&pb_v, 0.61, 0.47, 0.39, [0.0; 3]);
    concat_meshes(&[TriMesh::new(pa_rot, pa_f), TriMesh::new(pb_rot, pb_f)])
}

// ================================================================================================
// RED-FIRST DEFECT TESTS (D1 .. D5)
// ================================================================================================

/// D1: Multi-save recipe saving `Surface` (`consolidated.glb`) and then `artefact:quad_lod_dir` (`writer: "quad.lod_dir"`)
/// must run `watertight_check` on `quad_lod_dir` as well (`meshes_checked >= 2`), and mark `opened == true,
/// watertight == false` when the saved quad artefact is open on a watertight input.
#[test]
fn gm1v_d1_exec_multi_save_checks_quad_lod_dir_after_surface_save() {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("fym_gm1v_d1_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let reg = Registry::builtin();

    // 1. Multi-save `Surface` + `quad.route_a` (`quad_lod_dir`) with 2 LODs checks all 3 written meshes (1 + 2 = 3).
    let rec_two: Recipe = serde_json::from_str(
        r#"{
            "recipe": 1,
            "id": "gm1v-d1-two",
            "load": {"weld": {"mode": "raw"}},
            "steps": [
                {"do": "save", "id": "s_cons", "path": "consolidated.glb"},
                {"do": "run", "id": "quad", "module": "quad.route_a", "params": {
                    "budgets": [120, 80],
                    "refit": {"samples": 2000},
                    "scale_ladder": [1.0]
                }},
                {"do": "save", "id": "s_quad", "path": "quad", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]
        }"#,
    )
    .unwrap();
    let plan_two = plan_recipe(&rec_two, &reg).unwrap();
    let mut asset_two = Asset::from_mesh(icosphere(1.0, 2), Provenance::Synthetic);
    let out1 = dir.join("o1");
    let sum_two = execute(
        &plan_two,
        &mut asset_two,
        &reg,
        ExecOpts { out_dir: Some(&out1), write_run_json: false, candidate: None, design: None, explain: false },
    )
    .unwrap();
    let wt_two = sum_two.watertight_check.expect("watertight_check present");
    assert_eq!(wt_two.meshes_checked, 3, "must check consolidated.glb + both quad LODs: {wt_two:?}");

    // 2. When a closed input saves a closed `Surface` first (`consolidated.glb`) and a subsequent step opens the mesh
    //    before `quad.route_a` (`close.mode = "off"`) saves an open `quad.lod_dir` bundle, `watertight_check` must
    //    report `meshes_checked == 2`, `opened == true`, `watertight == false`.
    let rec_open_quad: Recipe = serde_json::from_str(
        r#"{
            "recipe": 1,
            "id": "gm1v-d1-open-quad",
            "load": {"weld": {"mode": "exact"}},
            "steps": [
                {"do": "save", "id": "s_cons", "path": "consolidated.glb"},
                {"do": "run", "id": "vis", "module": "analysis.visibility"},
                {"do": "run", "id": "drop", "module": "topo.drop_hidden", "inputs": {"vis": "vis"}},
                {"do": "run", "id": "quad", "module": "quad.route_a", "params": {
                    "budgets": [120],
                    "close": {"mode": "off"},
                    "refit": {"samples": 2000},
                    "scale_ladder": [1.0]
                }},
                {"do": "save", "id": "s_quad", "path": "quad", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]
        }"#,
    )
    .unwrap();
    let plan_open = plan_recipe(&rec_open_quad, &reg).unwrap();
    // FYM-Q7b: sphere radius 1.0 (was 0.6). The opening drop_hidden leaves (the cap's rim on the box face) must be
    // larger than the quad spacing to survive a 120-triangle quad: with radius 0.6 the output had 12-15 triangles
    // and whether the sub-spacing rim stayed open was a tie (main: 13 triangles, 3 boundary edges; FYM-Q7's
    // orientation-aware projection: 12 triangles, closed). Radius 1.0 / 1.5 and budget 1000 give identical open
    // outputs with and without FYM-Q7 (CLI `run` on an exact f64 PLY replica of this fixture: docs/status/FYM-Q7b.md).
    let sunk = concat_meshes(&[
        make_box([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0], false),
        moved(&icosphere(1.0, 2), [2.0, 0.0, 0.0], 1.0, false),
    ]);
    assert!(topo_summary(&sunk).watertight);
    let mut asset_open = Asset::from_mesh(sunk, Provenance::Synthetic);
    let out2 = dir.join("o2");
    let sum_open = execute(
        &plan_open,
        &mut asset_open,
        &reg,
        ExecOpts { out_dir: Some(&out2), write_run_json: false, candidate: None, design: None, explain: false },
    )
    .unwrap();
    let wt_open = sum_open.watertight_check.expect("watertight_check present");
    assert_eq!(wt_open.meshes_checked, 2, "{wt_open:?}");
    assert!(wt_open.input_watertight, "{wt_open:?}");
    assert!(wt_open.opened && !wt_open.watertight, "open quad_lod_dir after closed Surface must fail watertight rule: {wt_open:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// D2a: A closed watertight thin plate whose thickness (`4e-7`) is smaller than `clean.t210`'s default `weld = 1e-6`
/// must NOT be collapsed to zero volume / open faces when `keep_closed: true`.
#[test]
fn gm1v_d2a_keep_closed_preserves_sub_weld_closed_thin_plate() {
    let plate = make_box([0.0, 0.0, 0.0], [1.0, 1.0, 4e-7], false);
    assert!(topo_summary(&plate).watertight);
    let p = CleanParams { keep_closed: true, ..Default::default() };
    let (out, rep) = clean(&plate, &p, &|_| {});
    assert!(topo_summary(&out).watertight, "sub-weld thin plate must stay watertight: {rep:?}");
    assert_eq!(out.n_faces(), 12, "{rep:?}");
    assert_eq!(rep.boundary_edges_final, 0, "{rep:?}");
    assert!((signed_vol(&out) - 4e-7).abs() < 1e-12, "volume={}", signed_vol(&out));

    let (out_owned, rep_owned) = clean_owned(plate, &p, &|_| {});
    assert!(topo_summary(&out_owned).watertight, "{rep_owned:?}");
    assert_eq!(out_owned.n_faces(), 12);
}

/// D2b: Two opposite-facing sides of an open thin plate closer than `weld.components`'s zipper tolerance (`0.002 < 0.01*diag`)
/// must NOT have faces eaten by `clip_overlap` or opposite rims welded together into non-manifold edges.
#[test]
fn gm1v_d2b_zip_components_preserves_opposite_facing_thin_plate() {
    let top = moved(&grid(10), [0.0, 0.0, 0.002], 1.0, false); // normal +z, 200 faces
    let bot = moved(&grid(10), [0.0, 0.0, 0.0], 1.0, true); // normal -z, 200 faces
    let plate = concat_meshes(&[top, bot]);
    assert_eq!(plate.n_faces(), 400);
    let (out, _, rep) = zip_components(&plate, &ZipParams::default()).unwrap();
    assert_eq!(rep.clipped_faces, 0, "opposite-facing back wall is not redundant overlap: {rep:?}");
    assert_eq!(rep.vertex_pairs, 0, "opposite-facing plate rims must not snap across thickness: {rep:?}");
    assert_eq!(rep.t_splits, 0, "{rep:?}");
    assert_eq!(rep.after.nonmanifold_edges, 0, "{rep:?}");
    assert_eq!(out.n_faces(), 400);
}

/// D3: `weld.components` T-junction splitting must index tilted 3D coarse boundary edges (even when their 3D AABB spans
/// > 4096 grid cells) and split T-junctions near the ends of long coarse edges (`t < 0.02` when `n = 60`).
#[test]
fn gm1v_d3_zip_components_splits_all_t_junctions_on_tilted_coarse_edges() {
    for (n, gap_rel) in [(24usize, 0.004), (60usize, 0.002)] {
        let m = split_tilted_tj_box(n, gap_rel);
        let (out, _, rep) = zip_components(&m, &ZipParams::default()).unwrap();
        assert_eq!(rep.after.components, 1, "n={n}: {rep:?}");
        assert_eq!(rep.after.boundary_edges, 0, "n={n}: all T-junctions on tilted coarse edges must close: {rep:?}");
        assert_eq!(rep.after.nonmanifold_edges, 0, "n={n}: {rep:?}");
        assert_eq!(rep.t_splits, 4 * (n - 1), "n={n}: {rep:?}");
        assert!(topo_summary(&out).watertight, "n={n}: zipped box must be watertight");
    }
}

/// D4: At `1e4`..`2e4` world coordinate offsets, `skin.outer` must not lose small-scale component volumes to uncentered
/// `dot(a, cross(b, c))` cancellation, and `clean.t210` must not self-occlude visible outer faces due to `f32` ray-origin rounding.
#[test]
fn gm1v_d4_large_world_offset_outer_skin_and_clean_do_not_cancel_or_self_occlude() {
    // 1. Small f32-watertight spheres (`r = 0.02` and `0.017`, sub=1) at `(2e4, -2e4, 2e4)`.
    let s1 = moved(&icosphere(0.02, 1), [2e4, -2e4, 2e4], 1.0, false);
    let s2 = moved(&icosphere(0.017, 1), [2e4 + 0.019, -2e4 + 0.002, 2e4 - 0.001], 1.0, false);
    let small_off = concat_meshes(&[s1, s2]);
    assert!(topo_summary(&small_off).watertight);
    let (out_small, _, rep_small) = outer_skin(&small_off, &SkinParams::default()).unwrap();
    assert_eq!(rep_small.closed_components, 2, "centered signed_volume must keep both spheres positive: {rep_small:?}");
    assert_eq!(rep_small.merged, 1, "{rep_small:?}");
    assert_eq!(rep_small.components_out, 1, "{rep_small:?}");
    assert!(rep_small.watertight_out, "{rep_small:?}");
    assert!(topo_summary(&out_small).watertight);

    // 2. Unit sphere `r = 1.0` (`sub = 3`, 1280 faces) at `(1e4, 1e4, 1e4)` through `clean.t210` (`keep_closed: true`).
    let unit_off = moved(&icosphere(1.0, 3), [1e4, 1e4, 1e4], 1.0, false);
    let (cleaned, crep) = clean(&unit_off, &CleanParams { keep_closed: true, ..Default::default() }, &|_| {});
    assert_eq!(
        crep.boundary_edges_after_drop, 0,
        "outer sphere at 1e4 offset must not self-occlude in f32 BVH rays: {crep:?}"
    );
    assert_eq!(cleaned.n_faces(), 1280);
    assert!(topo_summary(&cleaned).watertight);
}

/// D5a: Two closed 2-manifold solids sharing ONLY a single pinch vertex and crossing each other must be separated into
/// 2 closed solids and unioned by `skin.outer` (instead of being lumped into 1 vertex-component and left uncut).
#[test]
fn gm1v_d5a_outer_skin_unions_crossing_solids_sharing_a_pinch_vertex() {
    let a = make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], false);
    let b_raw = make_box([0.0, 0.0, 0.0], [1.4, 1.4, 1.4], false);
    let mut b_pos = rot_xyz(&b_raw.positions, 0.23, -0.19, 0.31, [0.0, 0.0, 0.0]);
    b_pos[0] = [0.0, 0.0, 0.0]; // exact bit-identical shared corner with `a`
    let b = TriMesh::new(b_pos, b_raw.triangles);
    let pinched = concat_meshes(&[a, b]);
    let (out, _, rep) = outer_skin(&pinched, &SkinParams::default()).unwrap();
    assert_eq!(rep.closed_components, 2, "pinched closed solids must be recognized as 2 closed solids: {rep:?}");
    assert_eq!(rep.merged, 1, "{rep:?}");
    assert_eq!(rep.components_out, 1, "{rep:?}");
    assert!(rep.watertight_out, "{rep:?}");
    let ts = topo_summary(&out);
    assert!(ts.watertight && ts.components == 1, "{ts:?}");
    assert!(signed_vol(&out) > 8.5, "union volume must include protruding part of second cube: {}", signed_vol(&out));
}

/// D5b: An inside-out closed solid (`vol < 0`) that transversally crosses an outward closed solid (`vol > 0`) cannot be
/// an enclosed cavity; `skin.outer` flips it outward and unions it into one self-intersection-free outer skin (while
/// leaving non-crossing enclosed cavities untouched).
#[test]
fn gm1v_d5b_outer_skin_flips_and_unions_crossing_inside_out_solid() {
    let a = icosphere(1.0, 3);
    let b_inv = moved(&icosphere(0.85, 3), [0.95, 0.07, -0.05], 1.0, true); // negative volume, crosses `a`
    let m = concat_meshes(&[a.clone(), b_inv]);
    let mut uv0 = Vec::with_capacity(3 * m.n_faces());
    let mut material = Vec::with_capacity(m.n_faces());
    for f in 0..m.n_faces() {
        let is_b = f >= a.n_faces();
        material.push(u32::from(is_b));
        for &vid in &m.triangles[f] {
            let p = m.positions[vid as usize];
            uv0.push([p[0] as f32 * 0.25 + 0.5, p[1] as f32 * 0.25 + 0.5]);
        }
    }
    let materials = vec![
        MatRef { name: Some("m0".to_string()), base_color: None },
        MatRef { name: Some("m1".to_string()), base_color: None },
    ];
    let w = WedgeAttrs { uv0, material, materials, ..Default::default() };
    let res = outer_skin_attrs(&m, &w, &SkinParams::default()).unwrap();
    assert_eq!(res.report.merged, 1, "{:?}", res.report);
    assert_eq!(res.report.inverted_components, 0, "{:?}", res.report);
    assert_eq!(res.report.components_out, 1, "{:?}", res.report);
    assert!(res.report.watertight_out, "{:?}", res.report);
    let vol = signed_vol(&res.mesh);
    assert!((vol - 5.67).abs() < 0.15, "expected union volume ~5.67, got {vol}");
    // Verify carried UVs match 3D vertex positions on every corner (including flipped & cut faces of `b_inv`).
    for (f, t) in res.mesh.triangles.iter().enumerate() {
        for c in 0..3 {
            let p = res.mesh.positions[t[c] as usize];
            let got = res.attrs.uv0[3 * f + c];
            let want = [p[0] as f32 * 0.25 + 0.5, p[1] as f32 * 0.25 + 0.5];
            assert!((got[0] - want[0]).abs() < 1e-5 && (got[1] - want[1]).abs() < 1e-5, "f={f} c={c}: {got:?} vs {want:?}");
        }
    }
}

// ================================================================================================
// NAMED MUTANT-KILLING TESTS (M1 .. M4)
// ================================================================================================

/// Kills Mutant M1 (winding-number threshold inverted in `skin.rs`): overlapping spheres union to outer volume (~5.67)
/// and a buried sphere inside is dropped (`buried_dropped == 1`).
#[test]
fn gm1v_m1_winding_threshold_keeps_outer_patches_and_drops_buried() {
    let a = icosphere(1.0, 3);
    let b = moved(&icosphere(0.85, 3), [0.95, 0.07, -0.05], 1.0, false);
    let buried = moved(&icosphere(0.3, 2), [0.05, 0.02, 0.01], 1.0, false);
    let m = concat_meshes(&[a, b, buried]);
    let (out, _, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_eq!(rep.merged, 1, "{rep:?}");
    assert_eq!(rep.buried_dropped, 1, "{rep:?}");
    assert_eq!(rep.components_out, 1, "{rep:?}");
    assert!(rep.watertight_out, "{rep:?}");
    let v = signed_vol(&out);
    assert!((v - 5.67).abs() < 0.15, "outer union volume must be ~5.67 (not intersection lens), got {v}");
}

/// Kills Mutant M2 (zipper tolerance x10 in `zip.rs`): two patches separated by `0.02 * diag` (`> max_gap_rel * diag =
/// 0.01 * diag`, `< 0.10 * diag`) must NOT be zipped together.
#[test]
fn gm1v_m2_zipper_tolerance_cap_not_inflated_10x() {
    let m = split_tilted_tj_box(24, 0.02);
    let (_, _, rep) = zip_components(&m, &ZipParams::default()).unwrap();
    assert_eq!(rep.vertex_pairs, 0, "gap 0.02*diag exceeds 0.01*diag cap and must not snap: {rep:?}");
    assert_eq!(rep.gaps_bridged, 0, "{rep:?}");
    assert_eq!(rep.t_splits, 0, "{rep:?}");
    assert_eq!(rep.after.components, 2, "{rep:?}");
}

/// Kills Mutant M3 (`keep_closed` restore skipped in `clean.rs`): on a closed watertight surface with a blind occluded
/// L-shaped tunnel where `clean_pass` drops the dead-end faces (with `seal: false` and pre-seal patch repairs disabled so
/// hole-fill cannot mask a skipped restore), `keep_closed: true` must restore the dropped closing regions back to 0
/// boundary edges and `watertight == true`.
#[test]
fn gm1v_m3_keep_closed_restores_dropped_closing_wall() {
    let idx = |x: usize, y: usize, z: usize| (x * 11 + y) * 11 + z;
    let mut vox = [false; 11 * 11 * 11];
    for x in 1..10 {
        for y in 1..10 {
            for z in 1..10 {
                vox[idx(x, y, z)] = true;
            }
        }
    }
    // Carve an L-shaped blind tunnel from the top (`z=9`) down to `(5,5,3)` and sideways to `(5,8,3)` so the deep dead-end
    // faces at `(5,8,3)` cannot see the sky along any straight ray.
    for z in 3..10 {
        vox[idx(5, 5, z)] = false;
    }
    for y in 5..9 {
        vox[idx(5, y, 3)] = false;
    }
    let mut vid: HashMap<[usize; 3], u32> = HashMap::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut get_v = |p: [usize; 3]| -> u32 {
        *vid.entry(p).or_insert_with(|| {
            pos.push([p[0] as f64 * 0.1, p[1] as f64 * 0.1, p[2] as f64 * 0.1]);
            (pos.len() - 1) as u32
        })
    };
    let normals: [[isize; 3]; 6] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    let quads: [[[usize; 3]; 4]; 6] = [
        [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
        [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
        [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
    ];
    for x in 0..11 {
        for y in 0..11 {
            for z in 0..11 {
                if !vox[idx(x, y, z)] {
                    continue;
                }
                for (d, q) in normals.iter().zip(&quads) {
                    let (nx, ny, nz) = (x as isize + d[0], y as isize + d[1], z as isize + d[2]);
                    if (0..11).contains(&nx)
                        && (0..11).contains(&ny)
                        && (0..11).contains(&nz)
                        && vox[idx(nx as usize, ny as usize, nz as usize)]
                    {
                        continue;
                    }
                    let c = q.map(|o| get_v([x + o[0], y + o[1], z + o[2]]));
                    tris.push([c[0], c[1], c[2]]);
                    tris.push([c[0], c[2], c[3]]);
                }
            }
        }
    }
    let m = TriMesh::new(pos, tris);
    assert!(topo_summary(&m).watertight);

    let p = CleanParams {
        keep_closed: true,
        seal: false,
        repair_k3: false,
        repair_partner: false,
        repair_patches: false,
        ..Default::default()
    };
    let (out, rep) = clean(&m, &p, &|_| {});
    let kc = rep.keep_closed.as_ref().expect("keep_closed report present");
    assert!(kc.boundary_edges_before > 0, "blind L-tunnel dead-end must be dropped by visibility first: {kc:?}");
    assert!(kc.restored_regions >= 1 && kc.restored_faces >= 1, "keep_closed must restore dropped tunnel wall: {kc:?}");
    assert_eq!(rep.boundary_edges_final, 0, "{kc:?}");
    assert!(topo_summary(&out).watertight, "{kc:?}");
}

fn orient_tet(v: [[f64; 3]; 4]) -> TriMesh {
    let det = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| -> f64 {
        let (ax, ay, az) = (a[0] - d[0], a[1] - d[1], a[2] - d[2]);
        let (bx, by, bz) = (b[0] - d[0], b[1] - d[1], b[2] - d[2]);
        let (cx, cy, cz) = (c[0] - d[0], c[1] - d[1], c[2] - d[2]);
        ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
    };
    let raw = [(0usize, 1usize, 2usize, 3usize), (0, 3, 1, 2), (0, 2, 3, 1), (1, 3, 2, 0)];
    let tris = raw
        .into_iter()
        .map(|(i, j, k, opp)| {
            if det(v[i], v[j], v[k], v[opp]) > 0.0 {
                [i as u32, j as u32, k as u32]
            } else {
                [i as u32, k as u32, j as u32]
            }
        })
        .collect();
    TriMesh::new(v.to_vec(), tris)
}

/// Kills Mutant M4 (exact `robust::orient3d` replaced by a naive `f64` determinant in `skin.rs` cut):
/// Edge `(p1, q)` of Tetrahedron B crosses face `(a, b, c)` of Tetrahedron A strictly inside `(a, b, c)`, ~1 `f64` ULP
/// inside edge `(a, b)`, where exact `orient3d(p1, q, a, b) < 0` (matching the other two edges) while naive `f64`
/// `dot(p1 - b, cross(q - b, a - b))` flips sign to `> 0` and misses the edge-face intersection.
#[test]
fn gm1v_m4_exact_orient3d_predicate_catches_near_degenerate_cut() {
    let a = [0.6, 0.7, 1.2];
    let b = [0.87, 1.99, 0.73];
    let c = [1.81, 0.93, 0.67];
    let da = [0.0, 0.0, 0.0];
    let tet_a = orient_tet([a, b, c, da]);

    // Shallow transversal crossing (`~1e-11` inside Tet A): under float `o3`, Attempt 0 misses `(p1, q)` and fails,
    // and Attempt 1's `+1e-9 * diag` perturbation pulls Tet B completely outside Tet A (`merged == 0, components_out == 2`).
    // Under exact `robust::orient3d`, Attempt 0 cuts cleanly (`merged == 1, components_out == 1, perturbed_pairs == 0`).
    let p1_s = [0.47 * a[0] + 0.53 * b[0] + 0.41, 0.47 * a[1] + 0.53 * b[1] + 0.53, 0.47 * a[2] + 0.53 * b[2] + 0.67];
    let q_s = [0.7430999999959015, 1.3836999999947044, 0.9508999999933];
    let p2_s = [p1_s[0] + 0.6, p1_s[1] - 0.2, p1_s[2] + 0.1];
    let p3_s = [p1_s[0] + 0.2, p1_s[1] + 0.4, p1_s[2] - 0.1];
    let tet_b_shallow = orient_tet([q_s, p1_s, p2_s, p3_s]);
    let m_shallow = concat_meshes(&[tet_a, tet_b_shallow]);
    let (out_s, _, rep_s) = outer_skin(&m_shallow, &SkinParams::default()).unwrap();
    assert_eq!(rep_s.merged, 1, "exact orient3d must cut shallow near-edge crossing: {rep_s:?}");
    assert_eq!(rep_s.components_out, 1, "{rep_s:?}");
    assert_eq!(rep_s.perturbed_pairs, 0, "{rep_s:?}");
    assert_eq!((rep_s.boundary_edges_out, rep_s.nonmanifold_edges_out), (0, 0), "{rep_s:?}");
    assert_eq!(topo(&out_s.triangles, out_s.n_verts()).components, 1);
}
