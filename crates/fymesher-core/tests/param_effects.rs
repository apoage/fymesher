//! FYM-T36 + FYM-T36v: accept-side effect tests for module/core params the GLM-F1 sweep found tested only on the
//! reject side (or only by a golden). Each test runs the feature ON and OFF (or at two values) and asserts a
//! difference the docs promise, so any param silently becoming a no-op fails here. Synthetic meshes, no wall-clock
//! asserts.

use fymesher_core::asset::{Asset, Provenance};
use fymesher_core::clean::{clean, CleanParams, CleanReport};
use fymesher_core::decimate::{working_copy, CreaseMode, WorkParams};
use fymesher_core::features::{detect_features_voting, suppress_parallel_chains, FeatureSet, VotingParams};
use fymesher_core::field::{cross_field, FieldParams};
use fymesher_core::guides::{Guides, Pole, Stroke, StrokeKind};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::quad::{self, QuadMode, QuadParams};
use fymesher_core::registry::Registry;
use fymesher_core::router::{execute, parse_recipe_str, plan_recipe, ExecOpts};
use fymesher_core::voxel::{voxel_remesh, Resolution, VoxelParams};
use fymesher_core::{detect_features, topology_report, TriMesh};
use serde_json::{json, Value};

fn append(a: &mut TriMesh, b: &TriMesh) {
    let off = a.n_verts() as u32;
    a.positions.extend_from_slice(&b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

fn scaled(m: &TriMesh, s: f64, off: [f64; 3]) -> TriMesh {
    TriMesh::new(
        m.positions.iter().map(|p| [p[0] * s + off[0], p[1] * s + off[1], p[2] * s + off[2]]).collect(),
        m.triangles.clone(),
    )
}

fn scaled_xyz(m: &TriMesh, s: [f64; 3], off: [f64; 3]) -> TriMesh {
    TriMesh::new(
        m.positions.iter().map(|p| [p[0] * s[0] + off[0], p[1] * s[1] + off[1], p[2] * s[2] + off[2]]).collect(),
        m.triangles.clone(),
    )
}

fn flipped(m: &TriMesh) -> TriMesh {
    TriMesh::new(m.positions.clone(), m.triangles.iter().map(|t| [t[0], t[2], t[1]]).collect())
}

/// Run `steps` (router recipe steps) on `mesh`; returns the resulting asset mesh and the step reports.
fn run_steps(mesh: TriMesh, steps: Value) -> Result<(TriMesh, Vec<Value>), String> {
    let recipe = json!({"recipe": 1, "id": "t36", "steps": steps});
    let reg = Registry::builtin();
    let rec = parse_recipe_str(&recipe.to_string()).map_err(|e| e.to_string())?;
    let plan = plan_recipe(&rec, &reg).map_err(|e| e.to_string())?;
    let mut asset = Asset::from_mesh(mesh, Provenance::Synthetic);
    let summary = execute(&plan, &mut asset, &reg, ExecOpts::default()).map_err(|e| e.to_string())?;
    let reports = summary.steps.iter().map(|s| serde_json::to_value(s.report.as_ref().unwrap()).unwrap()).collect();
    Ok((asset.tri().unwrap().clone(), reports))
}

fn clean_rep(m: &TriMesh, f: impl FnOnce(&mut CleanParams)) -> (TriMesh, CleanReport) {
    let mut p = CleanParams::default();
    f(&mut p);
    clean(m, &p, &|_| {})
}

fn clean_with(m: &TriMesh, f: impl FnOnce(&mut CleanParams)) -> TriMesh {
    clean_rep(m, f).0
}

fn tet_crumb() -> TriMesh {
    TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    )
}

fn ball_and_crumb(crumb: &TriMesh) -> TriMesh {
    let mut m = icosphere(1.0, 2);
    append(&mut m, &scaled(crumb, 1.0, [5.0, 0.0, 0.0]));
    m
}

/// Closed N-sided cylinder with radial profile `radii = &[(z, r), ...]`.
fn profiled_cylinder(n: usize, radii: &[(f64, f64)]) -> TriMesh {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let nr = radii.len();
    for &(z, r) in radii {
        for i in 0..n {
            let a = std::f64::consts::TAU * (i as f64) / (n as f64);
            pos.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let bot_c = pos.len() as u32;
    pos.push([0.0, 0.0, radii[0].0]);
    let top_c = pos.len() as u32;
    pos.push([0.0, 0.0, radii[nr - 1].0]);
    for r in 0..nr - 1 {
        let base0 = (r * n) as u32;
        let base1 = ((r + 1) * n) as u32;
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, b, c, d) = (base0 + i as u32, base0 + j as u32, base1 + j as u32, base1 + i as u32);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    let top_base = ((nr - 1) * n) as u32;
    for i in 0..n {
        let j = (i + 1) % n;
        tris.push([bot_c, j as u32, i as u32]);
        tris.push([top_c, top_base + i as u32, top_base + j as u32]);
    }
    TriMesh::new(pos, tris)
}

/// Closed unit box [0,1]^3 with each face subdivided into `k x k` quads.
fn subdivided_box(k: usize) -> TriMesh {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut map = std::collections::HashMap::<(i32, i32, i32), u32>::new();
    let mut vid = |x: i32, y: i32, z: i32| -> u32 {
        *map.entry((x, y, z)).or_insert_with(|| {
            let id = pos.len() as u32;
            pos.push([x as f64 / k as f64, y as f64 / k as f64, z as f64 / k as f64]);
            id
        })
    };
    let ki = k as i32;
    let mut add_face = |f: &dyn Fn(i32, i32) -> (i32, i32, i32)| {
        for j in 0..ki {
            for i in 0..ki {
                let p00 = f(i, j);
                let p10 = f(i + 1, j);
                let p11 = f(i + 1, j + 1);
                let p01 = f(i, j + 1);
                let (a, b, c, d) = (
                    vid(p00.0, p00.1, p00.2),
                    vid(p10.0, p10.1, p10.2),
                    vid(p11.0, p11.1, p11.2),
                    vid(p01.0, p01.1, p01.2),
                );
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
    };
    add_face(&|i, j| (i, j, ki)); // +z
    add_face(&|i, j| (i, ki - j, 0)); // -z
    add_face(&|i, j| (ki, i, j)); // +x
    add_face(&|i, j| (0, ki - i, j)); // -x
    add_face(&|i, j| (ki - i, ki, j)); // +y
    add_face(&|i, j| (i, 0, j)); // -y
    TriMesh::new(pos, tris)
}

/// Open-top outer box [0,10]^3 with a closed inner cube [4,6]^2 x [0.5,2.5].
fn open_box_with_inner_cube() -> TriMesh {
    let make = |o: [f64; 3], sz: f64, top: bool| {
        let (x, y, z) = (o[0], o[1], o[2]);
        let v = vec![
            [x, y, z], [x + sz, y, z], [x + sz, y + sz, z], [x, y + sz, z],
            [x, y, z + sz], [x + sz, y, z + sz], [x + sz, y + sz, z + sz], [x, y + sz, z + sz],
        ];
        let mut f: Vec<[u32; 3]> = vec![
            [0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ];
        if top {
            f.extend([[4, 5, 6], [4, 6, 7]]);
        }
        TriMesh::new(v, f)
    };
    let mut m = make([0.0, 0.0, 0.0], 10.0, false);
    append(&mut m, &make([4.0, 4.0, 0.5], 2.0, true));
    m
}

// ------------------------------------------------------------------------------------------------ A1 remesh.tri

#[test]
fn a1_remesh_tri_guarded_and_repair_input_have_their_documented_effect() {
    let m = icosphere(1.0, 2);
    let steps = |guarded: bool| json!([{"do": "run", "id": "rm", "module": "remesh.tri", "params": {"target_faces": 200, "guarded": guarded}}]);
    let (legacy, _) = run_steps(m.clone(), steps(false)).unwrap();
    let (guarded, _) = run_steps(m.clone(), steps(true)).unwrap();
    assert!(topology_report(&guarded).closed_manifold);
    assert_ne!((&legacy.positions, &legacy.triangles), (&guarded.positions, &guarded.triangles), "guarded=true is a different algorithm");

    // repair_input: a non-manifold fin is refused without it and repaired with it
    let mut fin = icosphere(1.0, 2);
    let n = fin.n_verts() as u32;
    fin.positions.push([3.0, 0.0, 0.0]);
    let (a, b) = (fin.triangles[0][0], fin.triangles[0][1]);
    fin.triangles.push([a, b, n]);
    fin.triangles.push([b, a, n]);
    let steps = |repair: bool| json!([{"do": "run", "id": "rm", "module": "remesh.tri", "params": {"target_faces": 200, "guarded": true, "repair_input": repair}}]);
    let refused = run_steps(fin.clone(), steps(false));
    let repaired = run_steps(fin, steps(true));
    assert!(refused.is_err(), "guarded remesh must refuse the non-manifold input");
    assert!(repaired.is_ok(), "repair_input=true must accept it: {:?}", repaired.err());
}

#[test]
fn a1_remesh_tri_qem_trim_trims_over_budget_output() {
    // 1280-face sphere with 1 guarded iteration and 0 budget retries stays well above 1.05 * 200 = 210 faces,
    // so qem_trim=true fires the final guarded QEM trim and brings faces_out down toward 200.
    let m = icosphere(1.0, 3);
    let steps = |qem_trim: bool| {
        json!([{
            "do": "run", "id": "rm", "module": "remesh.tri",
            "params": {"target_faces": 200, "guarded": true, "iterations": 1, "budget_iterations": 0, "qem_trim": qem_trim}
        }])
    };
    let (off_m, off_r) = run_steps(m.clone(), steps(false)).unwrap();
    let (on_m, on_r) = run_steps(m, steps(true)).unwrap();
    assert_eq!(off_r[0]["detail"]["qem_trimmed"], json!(false));
    assert_eq!(on_r[0]["detail"]["qem_trimmed"], json!(true));
    assert!(off_m.n_faces() > 210, "expected over-budget before qem_trim, got {}", off_m.n_faces());
    assert!(on_m.n_faces() < off_m.n_faces(), "qem_trim must trim faces: {} vs {}", on_m.n_faces(), off_m.n_faces());
    assert!(topology_report(&on_m).closed_manifold);
}

// ------------------------------------------------------------------------------------------------ A2-A6 quad params

#[test]
fn a2_quad_refit_enabled_false_skips_the_refit() {
    use fymesher_core::{remesh_isotropic, IsotropicParams};
    let (m, _) = remesh_isotropic(&cube(), &IsotropicParams { target_edge: 0.03, iterations: 8, ..Default::default() }, None).unwrap();
    let run = |refit: bool| {
        let qp = QuadParams {
            refit_enabled: refit,
            refit: quad::refit::RefitParams { samples: 20_000, ..Default::default() },
            ..Default::default()
        };
        let o = fymesher_core::drivers::quad::run_route_a(&m, Some(m.clone()), &[192], &qp, &quad::RouteA).unwrap();
        (o.lods.iter().map(|l| l.positions.clone()).collect::<Vec<_>>(), o.report.lods[0].refit.is_some())
    };
    let ((on, has_on), (off, has_off)) = (run(true), run(false));
    assert!(has_on, "refit_enabled=true must record refit stats");
    assert!(!has_off, "refit_enabled=false must omit refit stats");
    assert_eq!(on.len(), off.len());
    assert_ne!(on, off, "refit_enabled=false must leave the LOD vertices where the extraction put them");
    assert_eq!(run(false).0, off, "and be deterministic");
}

#[test]
fn a3_quad_flow_rounds_and_max_pops_control_offset_repair() {
    let m = icosphere(1.0, 3);
    let run = |rounds: usize, max_pops: usize| {
        let qp = QuadParams {
            flow_rounds: rounds,
            flow_max_pops: max_pops,
            scale_ladder: vec![1.0],
            refit_enabled: false,
            ..Default::default()
        };
        quad::quad_remesh_work(&m, Some(m.clone()), &[192], &qp, &quad::RouteA).unwrap().1.extraction.offsets
    };
    let r0 = run(0, 20_000);
    let r4 = run(4, 20_000);
    let p0 = run(4, 0);
    assert!(r0.charged_faces_before > 0, "sphere must have charged faces before repair");
    assert_eq!(r0.flow_paths, 0, "flow_rounds=0 runs no repair paths");
    assert_eq!(r0.charged_faces_after, r0.charged_faces_before);
    assert!(r4.flow_paths > 0 && r4.charged_faces_after < r4.charged_faces_before, "flow_rounds=4 repairs charges: {r4:?}");
    assert_eq!(p0.flow_paths, 0, "flow_max_pops=0 halts every Dijkstra before finding a path");
    assert!(p0.flow_failed > 0, "flow_max_pops=0 must record failed flow searches: {p0:?}");
}

#[test]
fn a4_quad_ridge_angle_and_min_extent_control_ridge_loops() {
    // Closed 24-sided cylinder with a gentle flared middle ring (~22 deg bend: below feature_angle=35, above ridge_angle=15).
    let m = profiled_cylinder(24, &[(0.0, 1.0), (1.0, 1.0), (2.0, 1.4), (3.0, 1.4)]);
    let run = |ridge_angle: f64, ridge_min_extent_rel: f64| {
        let qp = QuadParams {
            feature_angle: 35.0,
            ridge_angle,
            ridge_min_extent_rel,
            scale_ladder: vec![1.0],
            refit_enabled: false,
            ..Default::default()
        };
        quad::quad_remesh_work(&m, Some(m.clone()), &[200], &qp, &quad::RouteA).unwrap().1
    };
    let off = run(0.0, 0.1);
    let on = run(15.0, 0.1);
    let big_min = run(15.0, 100.0);
    assert_eq!(off.ridge_loops, 0, "ridge_angle=0 disables ridge loops");
    assert_eq!(off.ridge_edges, 0);
    assert!(on.ridge_loops >= 1 && on.ridge_edges > 0, "ridge_angle=15 must pick up the 22-deg flared loop: {on:?}");
    assert_eq!(big_min.ridge_loops, 0, "huge ridge_min_extent_rel must filter out the ridge loop");
}

#[test]
fn a4_quad_lod_doublets_dissolves_doublets_when_enabled() {
    // Multi-LOD reduction on a sharp-cornered box / icosphere creates valence-2 quad doublets that lod_doublets dissolves.
    let m = icosphere(1.0, 3);
    let run = |lod_doublets: bool| {
        let qp = QuadParams {
            mode: QuadMode::Quad,
            lod_doublets,
            scale_ladder: vec![1.0],
            refit_enabled: false,
            ..Default::default()
        };
        let (lods, rep, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[320, 128, 48, 16], &qp, &quad::RouteA).unwrap();
        let dbl: usize = rep.lods.iter().map(|l| l.doublets).sum();
        let faces: Vec<usize> = lods.iter().map(|l| l.faces.len()).collect();
        (dbl, faces)
    };
    let (dbl_on, faces_on) = run(true);
    let (dbl_off, faces_off) = run(false);
    assert_eq!(dbl_off, 0, "lod_doublets=false must report 0 dissolved doublets");
    assert!(dbl_on > 0, "lod_doublets=true must dissolve at least one doublet across the LOD chain");
    assert_ne!(faces_on, faces_off, "dissolving doublets must change the LOD face counts");
}

#[test]
fn a5_quad_feature_min_extent_and_parallel_snap_filter_features() {
    // Closed grooved cylinder: two close parallel 90-deg circular feature rings separated by 0.2 units.
    let m = profiled_cylinder(
        24,
        &[(0.0, 1.0), (0.6, 1.0), (0.6, 1.2), (0.8, 1.2), (0.8, 1.0), (1.4, 1.0)],
    );
    let run = |min_ext: f64, par_snap: f64| {
        let qp = QuadParams {
            feature_angle: 35.0,
            thin_rounds: 0,
            ridge_angle: 0.0,
            feature_min_extent_rel: min_ext,
            parallel_snap_rel: par_snap,
            scale_ladder: vec![1.0],
            refit_enabled: false,
            ..Default::default()
        };
        quad::quad_remesh_work(&m, Some(m.clone()), &[200], &qp, &quad::RouteA).unwrap().1
    };
    let keep_all = run(0.0, 0.0);
    let drop_small = run(100.0, 0.0);
    let drop_par = run(0.0, 10.0);
    assert_eq!(keep_all.feature_edges_small_dropped, 0);
    assert!(keep_all.feature_edges > 0);
    assert!(drop_small.feature_edges_small_dropped > 0 && drop_small.feature_edges == 0, "huge feature_min_extent_rel drops all features");
    assert_eq!(keep_all.snaps_parallel_dropped, 0, "parallel_snap_rel=0 drops no snaps");
    assert!(drop_par.snaps_parallel_dropped > 0, "large parallel_snap_rel drops parallel snaps: {drop_par:?}");
}

#[test]
fn a5_quad_clamp_offsets_walk_len_dominant_and_weld_guard() {
    // 1. clamp_offsets: coarse working mesh (320 tris) at fine budget (1200 tris) produces multi-cell offsets.
    let coarse = icosphere(1.0, 2);
    let run_clamp = |clamp: bool| {
        let qp = QuadParams {
            clamp_offsets: clamp,
            flow_rounds: 0,
            scale_ladder: vec![1.0],
            refit_enabled: false,
            ..Default::default()
        };
        quad::quad_remesh_work(&coarse, Some(coarse.clone()), &[1200], &qp, &quad::RouteA).unwrap().1.extraction.offsets
    };
    let unclamped = run_clamp(false);
    let clamped = run_clamp(true);
    assert!(unclamped.long_before_clamp > 0, "need edges spanning > 1 cell");
    assert!(unclamped.long_edges > 0, "clamp_offsets=false must keep long edges: {unclamped:?}");
    assert_eq!(clamped.long_edges, 0, "clamp_offsets=true must clamp all offsets to +-1: {clamped:?}");

    // 2. walk_len_dominant + weld_guard on icosphere(1, 3)
    let m = icosphere(1.0, 3);
    let run_q = |walk_len: usize, weld_guard: f64| {
        let qp = QuadParams {
            mode: QuadMode::QuadDominant,
            walk_len_dominant: walk_len,
            weld_guard: Some(weld_guard),
            scale_ladder: vec![1.0],
            refit_enabled: false,
            ..Default::default()
        };
        quad::quad_remesh_work(&m, Some(m.clone()), &[192], &qp, &quad::RouteA).unwrap().1.lods[0].clone()
    };
    let w0 = run_q(0, 3e-5);
    let w16 = run_q(16, 3e-5);
    let wg_big = run_q(0, 0.45);
    assert!(w0.walk_pairs_by_guard.is_empty() && w0.walk_pairs == 0, "walk_len_dominant=0 skips strip walk");
    assert!(!w16.walk_pairs_by_guard.is_empty(), "walk_len_dominant=16 runs strip walk");
    assert!(w16.walk_pairs > 0 || w16.tri_faces < w0.tri_faces, "strip walk must pair triangles: w0={w0:?} w16={w16:?}");
    assert_eq!(w0.short_edges_merged, 0, "tiny weld_guard merges no LOD edges");
    assert!(
        wg_big.short_edges_merged > 0 || wg_big.coincident_separated > 0,
        "large weld_guard must collapse short edges or separate close vertices: {wg_big:?}"
    );
}

#[test]
fn a5_quad_untangle_high_iters_fixes_inverted_lod_faces() {
    // Clean HIGH sphere vs a working mesh with a local folded crease so the extracted LOD has faces facing against
    // HIGH: untangle_high_iters=0 leaves them untouched, while untangle_high_iters=20 untangles them.
    let high = icosphere(1.0, 3);
    let mut work = high.clone();
    // Push a small cap of vertices around +z inward past their neighbours to create a folded dent.
    for p in &mut work.positions {
        if p[2] > 0.85 {
            p[2] = 0.55 - (p[2] - 0.85);
        }
    }
    let run = |iters: usize| {
        let qp = QuadParams {
            untangle_high_iters: iters,
            scale_ladder: vec![1.0],
            refit_enabled: false,
            ..Default::default()
        };
        let (lods, rep, _) = quad::quad_remesh_work(&high, Some(work.clone()), &[192], &qp, &quad::RouteA).unwrap();
        (rep.lods[0].inverted_before_untangle, rep.lods[0].inverted_after_untangle, lods[0].positions.clone())
    };
    let (b0, a0, pos0) = run(0);
    let (b20, a20, pos20) = run(20);
    assert!(b0 > 0, "dented work mesh must produce inverted LOD faces vs clean HIGH");
    assert_eq!(b0, b20);
    assert_eq!(a0, b0, "untangle_high_iters=0 must not reduce inverted faces");
    assert!(a20 < b20, "untangle_high_iters=20 must reduce inverted faces: {b20} -> {a20}");
    assert_ne!(pos0, pos20);
}

#[test]
fn a6_quad_work_faces_min_and_per_budget_size_the_working_copy() {
    let high = icosphere(1.0, 4); // 5120 faces
    let make = |min_f: usize, per_b: f64| {
        let qp = QuadParams {
            work_mode: "qem".into(),
            work_faces_min: min_f,
            work_faces_per_budget: per_b,
            ..Default::default()
        };
        quad::make_work(&high, 100, &qp).0.n_faces()
    };
    let min_lo = make(300, 1.0);
    let min_hi = make(1000, 1.0);
    assert!(min_lo <= 320 && min_hi >= 900, "work_faces_min must govern floor: lo={min_lo}, hi={min_hi}");

    let per_lo = make(100, 3.0);
    let per_hi = make(100, 12.0);
    assert!(per_lo <= 320 && per_hi >= 1100, "work_faces_per_budget must scale with budget: lo={per_lo}, hi={per_hi}");
}

// ------------------------------------------------------------------------------------------------ A7-A9 field params

#[test]
fn a7_field_poles_false_skips_prescribed_poles() {
    let m = icosphere(1.0, 3);
    let fs = FeatureSet::default();
    let g = Guides {
        version: 1,
        poles: vec![
            Pole { position: [0.0, 0.0, 1.0], valence: 3, source: Default::default() },
            Pole { position: [0.0, 0.0, -1.0], valence: 5, source: Default::default() },
        ],
        ..Default::default()
    };
    let (cf_on, rep_on) = cross_field(&m, &fs, Some(&g), &FieldParams { poles: true, ..Default::default() }).unwrap();
    let (cf_off, rep_off) = cross_field(&m, &fs, Some(&g), &FieldParams { poles: false, ..Default::default() }).unwrap();
    assert_eq!(rep_on.poles_applied, 2, "poles=true must apply both prescribed poles");
    assert_eq!(rep_off.poles_applied, 0, "poles=false must apply zero poles");
    assert_ne!(cf_on.directions(), cf_off.directions(), "poles=false must change the solved field");
}

#[test]
fn a8_field_w_cluster_w_stroke_and_stroke_hard_weight() {
    // 1. w_cluster: on a cube every corner is a degree-3 junction 1 hop from another junction -> all 12 edges cluster.
    let b = cube();
    let bfs = detect_features(&b, 35.0);
    let (_, rep_cl0) = cross_field(&b, &bfs, None, &FieldParams { w_cluster: 0.0, ..Default::default() }).unwrap();
    let (_, rep_cl10) = cross_field(&b, &bfs, None, &FieldParams { w_cluster: 10.0, ..Default::default() }).unwrap();
    assert_eq!(rep_cl0.cluster_edges, 0, "w_cluster=0 disables cluster classification");
    assert_eq!(rep_cl0.cluster_faces, 0);
    assert!(rep_cl10.cluster_edges > 0 && rep_cl10.cluster_faces > 0, "w_cluster=10 classifies dense junctions: {rep_cl10:?}");

    // 2. w_stroke and stroke_hard_weight: two competing flow strokes on an icosphere
    let s = icosphere(1.0, 2);
    let empty = FeatureSet::default();
    let g = Guides {
        version: 1,
        strokes: vec![
            // Strong anchor stroke along meridian (weight 50 -> always hard)
            Stroke {
                id: "anchor".into(),
                kind: StrokeKind::Flow,
                points: vec![[1.0, 0.0, 0.0], [0.707, 0.0, 0.707], [0.0, 0.0, 1.0]],
                closed: false,
                weight: 50.0,
                source: Default::default(),
            },
            // Test stroke at a 22.5-deg tilt (weight 2 -> soft when stroke_hard_weight=10, hard when stroke_hard_weight=1)
            Stroke {
                id: "tilt".into(),
                kind: StrokeKind::Flow,
                points: vec![[-1.0, 0.0, 0.0], [-0.707, 0.5, 0.5], [0.0, 0.707, 0.707]],
                closed: false,
                weight: 2.0,
                source: Default::default(),
            },
        ],
        ..Default::default()
    };
    let (cf_ws0, _) = cross_field(&s, &empty, Some(&g), &FieldParams { w_curv: 0.0, w_stroke: 0.0, stroke_hard_weight: 10.0, ..Default::default() }).unwrap();
    let (cf_ws20, rep_soft) = cross_field(&s, &empty, Some(&g), &FieldParams { w_curv: 0.0, w_stroke: 20.0, stroke_hard_weight: 10.0, ..Default::default() }).unwrap();
    let (cf_hard, rep_hard) = cross_field(&s, &empty, Some(&g), &FieldParams { w_curv: 0.0, w_stroke: 20.0, stroke_hard_weight: 1.0, ..Default::default() }).unwrap();
    assert_ne!(cf_ws0.directions(), cf_ws20.directions(), "w_stroke=0 vs 20 must change soft stroke alignment");
    assert!(
        rep_hard.solve.free_faces < rep_soft.solve.free_faces,
        "lowering stroke_hard_weight below stroke weight must promote stroke faces to hard constraints: soft={} hard={}",
        rep_soft.solve.free_faces,
        rep_hard.solve.free_faces
    );
    assert_ne!(cf_ws20.directions(), cf_hard.directions());
}

#[test]
fn a9_field_tangent_hops_conflict_min_curv_and_proxy_smooth() {
    // 1. w_curv & curv_smooth on a bumpy ellipsoid
    let mut ell = scaled_xyz(&icosphere(1.0, 2), [2.0, 1.0, 0.7], [0.0; 3]);
    ell.positions[0][0] *= 1.35; // local curvature perturbation
    let empty = FeatureSet::default();
    let (cf_c0, rep_c0) = cross_field(&ell, &empty, None, &FieldParams { w_curv: 0.0, ..Default::default() }).unwrap();
    let (cf_c5_s0, rep_c5) = cross_field(&ell, &empty, None, &FieldParams { w_curv: 5.0, curv_smooth: 0, ..Default::default() }).unwrap();
    let (cf_c5_s8, _) = cross_field(&ell, &empty, None, &FieldParams { w_curv: 5.0, curv_smooth: 8, ..Default::default() }).unwrap();
    assert_eq!(rep_c0.soft_curv_faces, 0);
    assert!(rep_c5.soft_curv_faces > 0);
    assert_ne!(cf_c0.directions(), cf_c5_s0.directions(), "w_curv=0 vs 5 must change field");
    assert_ne!(cf_c5_s0.directions(), cf_c5_s8.directions(), "curv_smooth=0 vs 8 must change field");

    // 2. proxy_smooth on the bumpy ellipsoid
    let (cf_p0, _) = cross_field(&ell, &empty, None, &FieldParams { w_curv: 5.0, proxy_smooth: 0, ..Default::default() }).unwrap();
    let (cf_p10, _) = cross_field(&ell, &empty, None, &FieldParams { w_curv: 5.0, proxy_smooth: 10, ..Default::default() }).unwrap();
    assert_ne!(cf_p0.directions(), cf_p10.directions(), "proxy_smooth=0 vs 10 must change field");

    // 3. tangent_hops on a cylinder whose rim zigzags slightly in z (0 hops follows zigzag, 3 hops smooths along rim)
    let mut cyl = profiled_cylinder(24, &[(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)]);
    for i in 0..24 {
        if i % 2 == 0 {
            cyl.positions[48 + i][2] += 0.08;
        }
    }
    let cfs = detect_features(&cyl, 35.0);
    let (cf_h0, _) = cross_field(&cyl, &cfs, None, &FieldParams { tangent_hops: 0, w_cluster: 0.0, ..Default::default() }).unwrap();
    let (cf_h3, _) = cross_field(&cyl, &cfs, None, &FieldParams { tangent_hops: 3, w_cluster: 0.0, ..Default::default() }).unwrap();
    assert_ne!(cf_h0.directions(), cf_h3.directions(), "tangent_hops=0 vs 3 must change chord tangents on a zigzag rim");

    // 4. conflict_min: a flat triangle with two feature edges meeting at 30 deg has |1 + exp(4i * 30 deg)| / 2 = 0.5.
    // conflict_min=0.2 fixes it as hard (conflict_faces=0); conflict_min=0.8 marks it conflicted (conflict_faces=1).
    let a30 = 30.0f64.to_radians();
    let wedge = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [a30.cos(), a30.sin(), 0.0], [0.5, 0.25, -0.5]],
        vec![[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]],
    );
    let mut edges = std::collections::HashSet::new();
    edges.insert((0u32, 1u32));
    edges.insert((0u32, 2u32));
    let mut wfs = FeatureSet { edges, kinds: Vec::new() };
    wfs.classify(wedge.n_verts());
    let (_, rep_lo) = cross_field(&wedge, &wfs, None, &FieldParams { conflict_min: 0.2, tangent_hops: 0, w_cluster: 0.0, ..Default::default() }).unwrap();
    let (_, rep_hi) = cross_field(&wedge, &wfs, None, &FieldParams { conflict_min: 0.8, tangent_hops: 0, w_cluster: 0.0, ..Default::default() }).unwrap();
    assert_eq!(rep_lo.conflict_faces, 0, "at conflict_min=0.2, 30-deg pair (coherence 0.5) is accepted as hard");
    assert!(rep_hi.conflict_faces > 0, "at conflict_min=0.8, 30-deg pair (coherence 0.5) is rejected as conflicted");
}

// ------------------------------------------------------------------------------------------------ A10 voting params

/// A plate with two parallel straight crease chains (vertex lines i = 9 and i = 12).
fn plate_with_two_chains() -> (TriMesh, FeatureSet) {
    let n = 24usize;
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let z = if i < 9 { 0.0 } else if i < 12 { 3.0 } else { 6.0 };
            pos.push([i as f64, j as f64, z]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let m = TriMesh::new(pos, tris);
    let mut edges = std::collections::HashSet::new();
    for i in [9usize, 12] {
        for j in 2..n - 2 {
            let (a, b) = (id(i, j), id(i, j + 1));
            edges.insert((a.min(b), a.max(b)));
        }
    }
    let kinds = vec![fymesher_core::features::VertexKind::Smooth; m.n_verts()];
    (m, FeatureSet { edges, kinds })
}

#[test]
fn a10_voting_min_chain_edges_drops_short_chains() {
    let b = cube();
    let off = VotingParams { min_chain_edges: 0, ..Default::default() };
    let on = VotingParams { min_chain_edges: 1000, ..Default::default() };
    let n_off = detect_features_voting(&b, &off, None).edges.len();
    let n_on = detect_features_voting(&b, &on, None).edges.len();
    assert!(n_off > 0, "the cube has features");
    assert_eq!(n_on, 0, "every chain is shorter than 1000 edges and is dropped");
}

#[test]
fn a10_voting_multiscale_changes_the_strength_on_a_rounded_crease() {
    let (m, _) = plate_with_two_chains();
    let single = VotingParams { multiscale: false, ..Default::default() };
    let multi = VotingParams { multiscale: true, ..Default::default() };
    let a = detect_features_voting(&m, &single, None).edges;
    let b = detect_features_voting(&m, &multi, None).edges;
    assert!(!a.is_empty() || !b.is_empty());
    assert_ne!(a, b, "multiscale on/off must not give the identical feature set on a stepped plate");

    // Also test scale-0 (single-edge dihedral) vs 1-ring voting on cube():
    // at rings=1, scale-0 dihedral (90 deg on the 12 box edges) lets NMS keep only the 12 box edges (e_ms == 12),
    // whereas multiscale=false (1-ring only, no scale-0) leaves all 18 edges (e_no == 18).
    let c = cube();
    let p_ms = VotingParams { rings: 1, angle_hi: 85.0, angle_lo: 85.0, min_chain_edges: 0, multiscale: true, ..Default::default() };
    let p_no = VotingParams { multiscale: false, ..p_ms.clone() };
    let e_ms = detect_features_voting(&c, &p_ms, None).edges.len();
    let e_no = detect_features_voting(&c, &p_no, None).edges.len();
    assert_eq!((e_ms, e_no), (12, 18), "multiscale scale-0 must separate the 12 box edges from 1-ring voting");
}

// ------------------------------------------------------------------------------------------------ A11 decimate WorkParams

#[test]
fn a11_work_confetti_faces_and_fair_input() {
    // 1. confetti_faces: 4-face tetrahedron crumb next to an icosphere
    let m = ball_and_crumb(&tet_crumb());
    let (keep, st_keep) = working_copy(&m, &WorkParams { target_faces: 1000, fair: false, fold_flips: false, confetti_faces: 0, ..Default::default() });
    let (drop, st_drop) = working_copy(&m, &WorkParams { target_faces: 1000, fair: false, fold_flips: false, confetti_faces: 4, ..Default::default() });
    assert_eq!(st_keep.confetti_faces_dropped, 0);
    assert_eq!(keep.n_faces(), m.n_faces());
    assert_eq!(st_drop.confetti_faces_dropped, 4);
    assert_eq!(drop.n_faces(), m.n_faces() - 4);

    // 2. fair_input: spiky cone vertex on an icosphere
    let mut spiky = icosphere(1.0, 2);
    for c in &mut spiky.positions[0] {
        *c *= 2.5;
    }
    let (off, st_off) = working_copy(&spiky, &WorkParams { target_faces: 1000, fair: false, fold_flips: false, fair_input: false, ..Default::default() });
    let (on, st_on) = working_copy(&spiky, &WorkParams { target_faces: 1000, fair: false, fold_flips: false, fair_input: true, ..Default::default() });
    assert!(st_off.fair_input.is_none());
    assert!(st_on.fair_input.is_some());
    assert_ne!(off.positions, on.positions, "fair_input=true must fair the spiky cone before QEM");
}

#[test]
fn a11_work_fold_flips_and_max_shift_rel() {
    // 1. fold_flips: two triangles folded > 150 deg across shared edge (0,1) whose flipped diagonal (2,3) opens flat.
    let butterfly = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.4, 0.1], [0.5, 0.4, -0.1]],
        vec![[0, 1, 2], [1, 0, 3]],
    );
    let (off_m, st_off) = working_copy(
        &butterfly,
        &WorkParams { target_faces: 100, fair: false, confetti_faces: 0, min_angle_deg: 0.0, fold_flips: false, ..Default::default() },
    );
    let (on_m, st_on) = working_copy(
        &butterfly,
        &WorkParams { target_faces: 100, fair: false, confetti_faces: 0, min_angle_deg: 0.0, fold_flips: true, ..Default::default() },
    );
    assert_eq!(st_off.fold_flips, 0);
    assert!(st_on.fold_flips >= 1, "fold_flips=true must flip the >150-deg folded edge: {st_on:?}");
    assert_ne!(off_m.triangles, on_m.triangles);

    // 2. max_shift_rel: bounds vertex movement during defect fairing on a spiky sphere
    let mut spiky = icosphere(1.0, 2);
    for c in &mut spiky.positions[0] {
        *c *= 2.5;
    }
    let p0 = spiky.positions[0];
    let (tight, _) = working_copy(
        &spiky,
        &WorkParams { target_faces: 1000, fair: true, fold_flips: false, creases: CreaseMode::None, max_shift_rel: 0.005, ..Default::default() },
    );
    let (loose, _) = working_copy(
        &spiky,
        &WorkParams { target_faces: 1000, fair: true, fold_flips: false, creases: CreaseMode::None, max_shift_rel: 2.0, ..Default::default() },
    );
    let shift = |a: [f64; 3], b: [f64; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    let d_tight = shift(p0, tight.positions[0]);
    let d_loose = shift(p0, loose.positions[0]);
    assert!(d_loose > d_tight + 1e-3, "tight max_shift_rel must limit fairing shift: tight={d_tight} loose={d_loose}");
}

#[test]
fn a11_work_crevice_zone_rings_fold_deg_and_cone_deg() {
    // 1. Cone spike on icosphere(1,3) decimated to 400 faces: exercises zone_rings (-1 / 0 / 2) and zone_cone_deg.
    // On icosphere(1,3) edge length is ~0.13, so a 1.08x radial pull gives a cone angle defect of ~80 deg (between 20 and 175).
    let mut spiky = icosphere(1.0, 3);
    for c in &mut spiky.positions[0] {
        *c *= 1.08;
    }
    let run_cone = |rings: i64, cone_deg: f64| {
        working_copy(
            &spiky,
            &WorkParams {
                target_faces: 400,
                fair: false,
                fold_flips: false,
                min_edge_rel: 0.5,
                zone_rings: rings,
                zone_fold_deg: 179.0,
                zone_cone_deg: cone_deg,
                ..Default::default()
            },
        )
        .1
        .zone_vertices
    };
    let z_off = run_cone(-1, 20.0);
    let z_r0 = run_cone(0, 20.0);
    let z_r2 = run_cone(2, 20.0);
    let z_hi_cone = run_cone(0, 175.0);
    assert_eq!(z_off, 0, "zone_rings=-1 disables the zone restriction");
    assert!(z_r0 > 0, "zone_rings=0 detects the cone defect vertex");
    assert!(z_r2 > z_r0, "zone_rings=2 dilates the zone: r0={z_r0} r2={z_r2}");
    assert_eq!(z_hi_cone, 0, "raising zone_cone_deg above the spike's angle defect empties the zone");

    // 2. zone_fold_deg: mesh with a ~152-deg fold edge (butterfly appended to sphere) and high zone_cone_deg
    let mut folded = icosphere(1.0, 3);
    append(
        &mut folded,
        &TriMesh::new(
            vec![[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.5, 0.4, 0.1], [3.5, 0.4, -0.1]],
            vec![[0, 1, 2], [1, 0, 3]],
        ),
    );
    let run_fold = |fold_deg: f64| {
        working_copy(
            &folded,
            &WorkParams {
                target_faces: 400,
                fair: false,
                fold_flips: false,
                confetti_faces: 0,
                min_edge_rel: 0.5,
                zone_rings: 0,
                zone_fold_deg: fold_deg,
                zone_cone_deg: 179.0,
                ..Default::default()
            },
        )
        .1
        .zone_vertices
    };
    assert!(run_fold(120.0) > 0, "zone_fold_deg=120 must pick up the ~152-deg folded edge");
    assert_eq!(run_fold(175.0), 0, "zone_fold_deg=175 must ignore the ~152-deg folded edge");
}

// ------------------------------------------------------------------------------------------------ A12 + A13 clean switches

#[test]
fn a12_clean_seal_off_leaves_the_hole_open() {
    let mut m = cube();
    m.triangles.retain(|t| !(t[0] == 4 && (t[1] == 5 || t[1] == 6)));
    let on = clean_with(&m, |_| {});
    let off = clean_with(&m, |p| p.seal = false);
    assert!(topology_report(&on).closed_manifold);
    assert!(topology_report(&off).boundary_edges > 0, "seal=false must not close the hole");
}

#[test]
fn a13_clean_strip_and_strip_after_seal_and_strip_max_tris() {
    let m = ball_and_crumb(&tet_crumb());
    // strip=true drops the crumb in the pre-seal strip pass
    let (drop_m, drop_r) = clean_rep(&m, |p| {
        p.strip_max_tris = 10;
        p.strip = true;
        p.strip_after_seal = false;
    });
    // strip=false, strip_after_seal=true drops it in the post-seal strip pass instead
    let (post_m, post_r) = clean_rep(&m, |p| {
        p.strip_max_tris = 10;
        p.strip = false;
        p.strip_after_seal = true;
    });
    // both off: crumb survives
    let (off_m, off_r) = clean_rep(&m, |p| {
        p.strip_max_tris = 10;
        p.strip = false;
        p.strip_after_seal = false;
    });
    // strip_max_tris=3 < 4: 4-face crumb survives even with both strip passes on
    let (keep_m, _) = clean_rep(&m, |p| p.strip_max_tris = 3);

    assert_eq!(drop_r.passes[0].stripped_tris, 4);
    assert_eq!(drop_r.passes[0].post_seal_stripped_tris, 0);
    assert_eq!(drop_m.n_faces(), m.n_faces() - 4);

    assert_eq!(post_r.passes[0].stripped_tris, 0);
    assert_eq!(post_r.passes[0].post_seal_stripped_tris, 4);
    assert_eq!(post_m.n_faces(), m.n_faces() - 4);

    assert_eq!(off_r.passes[0].stripped_tris, 0);
    assert_eq!(off_r.passes[0].post_seal_stripped_tris, 0);
    assert_eq!(off_m.n_faces(), m.n_faces());
    assert_eq!(keep_m.n_faces(), m.n_faces());
}

#[test]
fn a12_clean_fix_orientation_and_fix_nonmanifold() {
    // 1. fix_orientation: open 3x3 triangulated sheet (both sides visible -> strong=false so visibility does NOT flip
    // the reversed triangle first!). One interior triangle is reversed.
    let mut pos = Vec::new();
    for j in 0..=3 {
        for i in 0..=3 {
            pos.push([i as f64, j as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * 4 + i) as u32;
    let mut tris = Vec::new();
    for j in 0..3 {
        for i in 0..3 {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    // Flip one interior triangle (middle quad, first tri)
    tris[8].swap(1, 2);
    let sheet = TriMesh::new(pos, tris);
    let (on_s, on_r) = clean_rep(&sheet, |p| {
        p.seal = false;
        p.passes = 1;
        p.fix_orientation = true;
    });
    let (off_s, off_r) = clean_rep(&sheet, |p| {
        p.seal = false;
        p.passes = 1;
        p.fix_orientation = false;
    });
    assert_eq!(on_r.passes[0].orientation_flipped_tris, 1, "fix_orientation=true must flip the 1 reversed triangle");
    assert_eq!(on_s.n_faces(), sheet.n_faces());
    assert_eq!(off_r.passes[0].orientation_flipped_tris, 0, "fix_orientation=false must not flip");
    assert!(off_s.n_faces() < sheet.n_faces(), "without fix_orientation, sanitize drops the inconsistent triangle");

    // 2. fix_nonmanifold: closed cube + a non-manifold fin sharing an edge
    let mut fin = cube();
    let nv = fin.n_verts() as u32;
    let (a, b) = (fin.triangles[0][0], fin.triangles[0][1]);
    let pa = fin.positions[a as usize];
    fin.positions.push([pa[0] + 0.3, pa[1] + 0.3, pa[2] - 0.5]);
    fin.triangles.push([a, b, nv]);
    let (_, nm_on) = clean_rep(&fin, |p| {
        p.strip = false;
        p.strip_after_seal = false;
        p.seal = false;
        p.passes = 1;
        p.fix_nonmanifold = true;
    });
    let (_, nm_off) = clean_rep(&fin, |p| {
        p.strip = false;
        p.strip_after_seal = false;
        p.seal = false;
        p.passes = 1;
        p.fix_nonmanifold = false;
    });
    assert_eq!(nm_on.passes[0].nonmanifold_edges_found, 1);
    assert_eq!(nm_on.passes[0].nonmanifold_detached_tris, 1);
    assert_eq!(nm_off.passes[0].nonmanifold_edges_found, 0);
    assert_eq!(nm_off.passes[0].nonmanifold_detached_tris, 0);
    assert!(nm_off.passes[0].seal.sanitize_dropped_kept_tris > 0, "without fix_nonmanifold, sanitize must drop the fin");
}

#[test]
fn a12_clean_repair_patches_partner_and_k3_switches() {
    // 1. Box [0,1]^3 (4x4 per face) with a thick hovering block [0.15, 0.85]^2 x [1.005, 1.15] above the center 8
    // triangles of the top face. Note cube() is [-0.5, 0.5]^3, so offset [0.5, 0.5, 1.0775] centers the block cleanly.
    // Use k2 = 1 (not 0, because DirSet::new(0) hits a divide-by-zero panic; reported as out-of-scope finding).
    let mut m = subdivided_box(4);
    let block = scaled_xyz(&cube(), [0.7, 0.7, 0.145], [0.5, 0.5, 1.0775]);
    append(&mut m, &block);

    // repair_patches + patch_max_faces
    let (_, pat_on) = clean_rep(&m, |p| {
        p.k1 = 1;
        p.k2 = 1;
        p.repair_k3 = false;
        p.repair_partner = false;
        p.repair_patches = true;
        p.patch_max_faces = 32;
        p.seal = false;
        p.strip = false;
        p.strip_after_seal = false;
        p.passes = 1;
    });
    let (_, pat_off) = clean_rep(&m, |p| {
        p.k1 = 1;
        p.k2 = 1;
        p.repair_k3 = false;
        p.repair_partner = false;
        p.repair_patches = false;
        p.seal = false;
        p.strip = false;
        p.strip_after_seal = false;
        p.passes = 1;
    });
    let (_, pat_small) = clean_rep(&m, |p| {
        p.k1 = 1;
        p.k2 = 1;
        p.repair_k3 = false;
        p.repair_partner = false;
        p.repair_patches = true;
        p.patch_max_faces = 1;
        p.seal = false;
        p.strip = false;
        p.strip_after_seal = false;
        p.passes = 1;
    });
    assert!(pat_on.passes[0].patches >= 1 && pat_on.passes[0].patch_faces >= 2, "repair_patches=true must recover enclosed patch: {:?}", pat_on.passes[0]);
    assert_eq!(pat_off.passes[0].patch_faces, 0, "repair_patches=false must recover 0 patch faces");
    assert_eq!(pat_small.passes[0].patch_faces, 0, "patch_max_faces=1 must reject the multi-face patch");

    // repair_partner + partner_rounds + slab_max on the exact same geometry!
    let partner_added = |repair_partner: bool, partner_rounds: usize, slab_max: f64| -> usize {
        let (_, r) = clean_rep(&m, |p| {
            p.k1 = 1;
            p.k2 = 1;
            p.repair_k3 = false;
            p.repair_patches = false;
            p.repair_partner = repair_partner;
            p.partner_rounds = partner_rounds;
            p.slab_max = slab_max;
            p.seal = false;
            p.strip = false;
            p.strip_after_seal = false;
            p.passes = 1;
        });
        r.passes[0].partner_added_per_round.iter().sum()
    };
    assert!(partner_added(true, 8, 0.03) > 0, "repair_partner=true within slab_max=0.03 must recover opposing gap faces");
    assert_eq!(partner_added(false, 8, 0.03), 0, "repair_partner=false recovers 0");
    assert_eq!(partner_added(true, 0, 0.03), 0, "partner_rounds=0 recovers 0");
    assert_eq!(partner_added(true, 8, 0.001), 0, "slab_max=0.001 (< 0.005 gap) recovers 0");

    // 2. repair_k3 + k3_rounds: deep open-top 1x1x10 shaft wrapped in an outer shell so only faces near the open top
    // escape with k1=1, k2=1 while deeper wall faces along the adjacency front are recovered by k3=256.
    let mut tube = subdivided_box(6);
    for p in &mut tube.positions {
        p[2] *= 10.0;
    }
    tube.triangles.retain(|t| {
        let z = (tube.positions[t[0] as usize][2] + tube.positions[t[1] as usize][2] + tube.positions[t[2] as usize][2]) / 3.0;
        z < 9.99
    });
    let mut outer_wrap = scaled_xyz(&cube(), [1.4, 1.4, 10.2], [0.5, 0.5, 4.9]);
    outer_wrap.triangles.retain(|t| !(t[0] == 4 && (t[1] == 5 || t[1] == 6)));
    append(&mut tube, &outer_wrap);

    let k3_added = |repair_k3: bool, k3_rounds: usize| -> usize {
        let (_, r) = clean_rep(&tube, |p| {
            p.k1 = 1;
            p.k2 = 1;
            p.k3 = 256;
            p.repair_k3 = repair_k3;
            p.k3_rounds = k3_rounds;
            p.repair_partner = false;
            p.repair_patches = false;
            p.seal = false;
            p.strip = false;
            p.strip_after_seal = false;
            p.passes = 1;
        });
        r.passes[0].k3_added_per_round.iter().sum()
    };
    assert!(k3_added(true, 6) > 0, "repair_k3=true with k3=256 must recover deep shaft faces missed by k1=1,k2=1");
    assert_eq!(k3_added(false, 6), 0, "repair_k3=false recovers 0");
    assert_eq!(k3_added(true, 0), 0, "k3_rounds=0 recovers 0");
}

#[test]
fn a12_clean_seal_big_seethrough_dp_max_and_passes_stop() {
    // 1. Open sphere cap (~20 boundary edges): tests seal_max_edges, seal_big, seal_big_max_edges, seal_dp_max
    let s = icosphere(1.0, 3);
    let tris: Vec<[u32; 3]> = s
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            let cz = (s.positions[t[0] as usize][2] + s.positions[t[1] as usize][2] + s.positions[t[2] as usize][2]) / 3.0;
            cz < 0.55
        })
        .collect();
    let cup = TriMesh::new(s.positions.clone(), tris);

    let (_, small_r) = clean_rep(&cup, |p| {
        p.seal_max_edges = 64;
        p.passes = 1;
    });
    let (big_m, big_r) = clean_rep(&cup, |p| {
        p.seal_max_edges = 6;
        p.seal_big = true;
        p.seal_dp_max = 160;
        p.passes = 1;
    });
    let (_, big_off_r) = clean_rep(&cup, |p| {
        p.seal_max_edges = 6;
        p.seal_big = false;
        p.passes = 1;
    });
    let (_, big_cap_r) = clean_rep(&cup, |p| {
        p.seal_max_edges = 6;
        p.seal_big = true;
        p.seal_big_max_edges = 8;
        p.passes = 1;
    });
    let (dp_small_m, _) = clean_rep(&cup, |p| {
        p.seal_max_edges = 6;
        p.seal_big = true;
        p.seal_dp_max = 6;
        p.passes = 1;
    });
    assert_eq!(small_r.passes[0].seal.sealed_small, 1);
    assert_eq!(small_r.passes[0].seal.sealed_big, 0);
    assert_eq!(big_r.passes[0].seal.sealed_big, 1, "seal_max_edges=6 routes the loop through the big path");
    assert_eq!(big_off_r.passes[0].seal.open_loops, 1, "seal_big=false refuses loops > seal_max_edges");
    assert_eq!(big_cap_r.passes[0].seal.open_loops, 1, "seal_big_max_edges=8 refuses larger loops");
    assert_ne!(big_m.triangles, dp_small_m.triangles, "seal_dp_max=6 chord-split differs from direct DP");

    // 2. seal_seethrough: open-ended square tube (cube() is [-0.5, 0.5]^3; remove both z=+-0.5 caps -> rays along +-z escape both ways)
    let mut tube = cube();
    tube.triangles.retain(|t| {
        let cz = (tube.positions[t[0] as usize][2] + tube.positions[t[1] as usize][2] + tube.positions[t[2] as usize][2]) / 3.0;
        cz.abs() < 0.49
    });
    let (st_on_m, st_on_r) = clean_rep(&tube, |p| {
        p.seal_seethrough = true;
        p.passes = 1;
    });
    let (st_off_m, st_off_r) = clean_rep(&tube, |p| {
        p.seal_seethrough = false;
        p.passes = 1;
    });
    assert!(topology_report(&st_on_m).boundary_edges > 0, "seal_seethrough=true must not plug a see-through tube");
    assert_eq!(st_on_r.passes[0].seal.open_reasons.get("see_through").copied().unwrap_or(0), 2);
    assert_eq!(topology_report(&st_off_m).boundary_edges, 0, "seal_seethrough=false seals both tube ends");
    assert_eq!(st_off_r.passes[0].seal.sealed_loops, 2);

    // 3. passes_stop: on a clean cube (0 dropped in pass 1), passes_stop=1e-4 stops after 2 passes while -1.0 runs all 4
    let (_, ps_stop) = clean_rep(&cube(), |p| {
        p.passes = 4;
        p.passes_stop = 1e-4;
    });
    let (_, ps_all) = clean_rep(&cube(), |p| {
        p.passes = 4;
        p.passes_stop = -1.0;
    });
    assert_eq!(ps_stop.passes.len(), 2, "passes_stop=1e-4 stops early once dropped share <= threshold");
    assert_eq!(ps_all.passes.len(), 4, "passes_stop=-1.0 disables early stopping");
}

#[test]
fn a12_clean_seal_free_pierce_and_fairness_switches() {
    // 1. Non-planar 6-edge L-shaped hole (cube() is [-0.5, 0.5]^3; remove +z and +x faces): exercises seal_free,
    // seal_big_mean_cos, and seal_big_min_cos.
    let mut l_hole = cube();
    l_hole.triangles.retain(|t| {
        let (a, b, c) = (l_hole.positions[t[0] as usize], l_hole.positions[t[1] as usize], l_hole.positions[t[2] as usize]);
        let cx = (a[0] + b[0] + c[0]) / 3.0;
        let cz = (a[2] + b[2] + c[2]) / 3.0;
        cx < 0.49 && cz < 0.49
    });
    // Strict mean_cos=1.01 rejects every non-free big fill (since cos <= 1.0); only seal_free=true closes it!
    let (_, free_on) = clean_rep(&l_hole, |p| {
        p.seal_max_edges = 3;
        p.seal_big_mean_cos = 1.01;
        p.seal_big_pierce = false;
        p.seal_seethrough = false;
        p.seal_free = true;
        p.passes = 1;
    });
    let (_, free_off) = clean_rep(&l_hole, |p| {
        p.seal_max_edges = 3;
        p.seal_big_mean_cos = 1.01;
        p.seal_big_pierce = false;
        p.seal_seethrough = false;
        p.seal_free = false;
        p.passes = 1;
    });
    let (_, mean_ok) = clean_rep(&l_hole, |p| {
        p.seal_max_edges = 3;
        p.seal_big_mean_cos = 0.1;
        p.seal_big_pierce = false;
        p.seal_seethrough = false;
        p.seal_free = false;
        p.passes = 1;
    });
    assert_eq!(free_on.passes[0].seal.sealed_free, 1, "seal_free=true closes the unfair L-hole via unconstrained DP");
    assert_eq!(free_off.passes[0].seal.open_loops, 1, "seal_free=false leaves the unfair L-hole open");
    assert_eq!(mean_ok.passes[0].seal.sealed_loops, 1, "lowering seal_big_mean_cos lets the non-free fill pass");
    assert_eq!(mean_ok.passes[0].seal.sealed_free, 0);

    // seal_big_min_cos on a saddle-warped open-top cube (z4=1.2, z5=0.0, z6=1.5, z7=0.5):
    // Along Newell normal, diagonal (4,6) has lower Liepa angle (111.5 vs 136.7 deg) with min_cos=0.363,
    // while diagonal (5,7) has min_cos=0.454. So min_cos=0.001 picks (4,6) and min_cos=0.40 forces (5,7).
    let mut warped = cube();
    warped.positions[4][2] = 1.2;
    warped.positions[5][2] = 0.0;
    warped.positions[6][2] = 1.5;
    warped.triangles.retain(|t| !(t[0] == 4 && (t[1] == 5 || t[1] == 6)));
    let (mc_lo, _) = clean_rep(&warped, |p| {
        p.seal_max_edges = 3;
        p.seal_big_min_cos = 0.001;
        p.seal_big_mean_cos = 0.0;
        p.seal_big_dirs = 1;
        p.seal_free = false;
        p.seal_seethrough = false;
        p.passes = 1;
    });
    let (mc_hi, _) = clean_rep(&warped, |p| {
        p.seal_max_edges = 3;
        p.seal_big_min_cos = 0.40;
        p.seal_big_mean_cos = 0.0;
        p.seal_big_dirs = 1;
        p.seal_free = false;
        p.seal_seethrough = false;
        p.passes = 1;
    });
    assert_ne!(mc_lo.triangles, mc_hi.triangles, "seal_big_min_cos=0.001 vs 0.40 must switch the chosen diagonal");

    // 2. seal_big_pierce + seal_pierce_max_share:
    // Open-top cube [-0.5, 0.5]^3 with a slender pillar centered at (0,0) piercing straight through the open top!
    let mut pierced = cube();
    pierced.triangles.retain(|t| !(t[0] == 4 && (t[1] == 5 || t[1] == 6)));
    append(&mut pierced, &scaled_xyz(&cube(), [0.1, 0.1, 1.6], [0.0, 0.0, 0.0]));
    let (_, p_off) = clean_rep(&pierced, |p| {
        p.seal_max_edges = 3;
        p.seal_seethrough = false;
        p.seal_big_pierce = false;
        p.strip = false;
        p.strip_after_seal = false;
        p.passes = 1;
    });
    let (_, p_strict) = clean_rep(&pierced, |p| {
        p.seal_max_edges = 3;
        p.seal_seethrough = false;
        p.seal_big_pierce = true;
        p.seal_pierce_max_share = 0.0;
        p.strip = false;
        p.strip_after_seal = false;
        p.passes = 1;
    });
    let (_, p_allow) = clean_rep(&pierced, |p| {
        p.seal_max_edges = 3;
        p.seal_seethrough = false;
        p.seal_big_pierce = true;
        p.seal_pierce_max_share = 1.0;
        p.strip = false;
        p.strip_after_seal = false;
        p.passes = 1;
    });
    assert_eq!(p_off.passes[0].seal.sealed_loops, 1, "seal_big_pierce=false seals through the pillar");
    assert_eq!(p_off.passes[0].seal.sealed_pierced, 0);
    assert_eq!(p_strict.passes[0].seal.open_loops, 1, "seal_big_pierce=true + max_share=0 refuses pierced fill");
    assert_eq!(p_strict.passes[0].seal.open_reasons.get("big_pierced").copied().unwrap_or(0), 1);
    assert_eq!(p_allow.passes[0].seal.sealed_pierced, 1, "seal_pierce_max_share=1.0 accepts the least-pierced fill");
    assert!(p_allow.passes[0].seal.pierced_fill_tris > 0);
}

// ------------------------------------------------------------------------------------------------ A14 / A15 / A16 voxel

fn voxel_steps(params: Value) -> Value {
    json!([{"do": "run", "id": "vox", "module": "voxel.remesh", "params": params}])
}

fn vox(m: &TriMesh, f: impl FnOnce(&mut VoxelParams)) -> (TriMesh, fymesher_core::voxel::VoxelReport) {
    let mut p = VoxelParams { resolution: Resolution::Cell(0.05), ..Default::default() };
    f(&mut p);
    voxel_remesh(m, &p).unwrap()
}

#[test]
fn a14_voxel_fill_cavities_fills_the_hollow_of_an_inverted_inner_shell() {
    let outer = icosphere(1.0, 3);
    let m = {
        let mut m = outer.clone();
        append(&mut m, &flipped(&scaled(&outer, 0.6, [0.0; 3])));
        m
    };
    let (on_mesh, on) = vox(&m, |_| {});
    let (off_mesh, off) = vox(&m, |p| p.fill_cavities = false);
    assert!(on.cavity_nodes_filled > 0, "default fills the hollow");
    assert_eq!(off.cavity_nodes_filled, 0, "fill_cavities=false fills nothing");
    assert_ne!((on_mesh.n_faces(), on_mesh.n_verts()), (off_mesh.n_faces(), off_mesh.n_verts()), "the surface differs");
}

#[test]
fn a15_voxel_visibility_and_vis_dirs_control_visible_faces() {
    let outer = icosphere(1.0, 3);
    let mut m = outer.clone();
    append(&mut m, &scaled(&outer, 0.6, [0.0; 3]));
    let (_, on) = vox(&m, |_| {});
    let (_, off) = vox(&m, |p| p.visibility = false);
    assert!(on.visible_faces_in < on.faces_in, "visibility=true leaves the hidden inner shell out: {} of {}", on.visible_faces_in, on.faces_in);
    assert_eq!(off.visible_faces_in, off.faces_in, "visibility=false uses every face");

    // vis_dirs: on an open-top box with an inner cube (only visible through the opening), 2 opposite directions vs 64
    // sphere directions see a different number of faces.
    let box_inner = open_box_with_inner_cube();
    let (_, d2) = voxel_remesh(&box_inner, &VoxelParams { resolution: Resolution::Cell(0.5), visibility: true, vis_dirs: 2, ..Default::default() }).unwrap();
    let (_, d64) = voxel_remesh(&box_inner, &VoxelParams { resolution: Resolution::Cell(0.5), visibility: true, vis_dirs: 64, ..Default::default() }).unwrap();
    assert!(
        d64.visible_faces_in > d2.visible_faces_in,
        "more vis_dirs must see more of the recessed inner cube: d2={} d64={}",
        d2.visible_faces_in,
        d64.visible_faces_in
    );
}

#[test]
fn a16_voxel_project_oversample_limits_rounds_and_band() {
    // 1. project on/off
    let m = icosphere(1.0, 2);
    let area = |project: bool| run_steps(m.clone(), voxel_steps(json!({"cell": 0.1, "project": project}))).unwrap().0.area();
    assert!((area(true) - area(false)).abs() > 1e-6, "project=false must differ from project=true");

    // 2. oversample (router voxel.remesh param)
    let (ov1, _) = run_steps(m.clone(), voxel_steps(json!({"target_faces": 400, "oversample": 1.0, "max_cell_rel": 0.5}))).unwrap();
    let (ov4, _) = run_steps(m.clone(), voxel_steps(json!({"target_faces": 400, "oversample": 4.0, "max_cell_rel": 0.5}))).unwrap();
    assert!(ov4.n_faces() > ov1.n_faces() * 2, "oversample=4 must yield much finer surface nets: {} vs {}", ov1.n_faces(), ov4.n_faces());

    // 3. project_max_cells
    let (_, pm0) = voxel_remesh(&m, &VoxelParams { resolution: Resolution::Cell(0.2), project_max_cells: 0.0, ..Default::default() }).unwrap();
    let (_, pm2) = voxel_remesh(&m, &VoxelParams { resolution: Resolution::Cell(0.2), project_max_cells: 1.5, ..Default::default() }).unwrap();
    assert_eq!(pm0.projected, 0, "project_max_cells=0 must prevent projection");
    assert!(pm2.projected > 0, "project_max_cells=1.5 must project vertices");

    // 4. project_normal_min on cube (surface-nets corner normals disagree with face normals)
    let c = cube();
    let (_, pn_hi) = voxel_remesh(&c, &VoxelParams { resolution: Resolution::Cell(0.15), project_normal_min: 0.99, ..Default::default() }).unwrap();
    let (_, pn_lo) = voxel_remesh(&c, &VoxelParams { resolution: Resolution::Cell(0.15), project_normal_min: -1.0, ..Default::default() }).unwrap();
    assert!(
        pn_hi.not_projected > pn_lo.not_projected,
        "high project_normal_min must skip misaligned corner vertices: hi={} lo={}",
        pn_hi.not_projected,
        pn_lo.not_projected
    );

    // 5. project_rounds: on a holed sphere (open rim triggers move-guard back-offs in round 1), extra rounds advance
    // backed-off vertices further.
    let s3 = icosphere(1.0, 3);
    let holed_tris: Vec<[u32; 3]> = s3
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            let cx = (s3.positions[t[0] as usize][0] + s3.positions[t[1] as usize][0] + s3.positions[t[2] as usize][0]) / 3.0;
            let cy = (s3.positions[t[0] as usize][1] + s3.positions[t[1] as usize][1] + s3.positions[t[2] as usize][1]) / 3.0;
            let cz = (s3.positions[t[0] as usize][2] + s3.positions[t[1] as usize][2] + s3.positions[t[2] as usize][2]) / 3.0;
            !(cz > 0.0 && (cx * cx + cy * cy).sqrt() < 0.35)
        })
        .collect();
    let holed = TriMesh::new(s3.positions.clone(), holed_tris);
    let (pr1_m, pr1) = voxel_remesh(&holed, &VoxelParams { resolution: Resolution::Cell(0.06), project_rounds: 1, ..Default::default() }).unwrap();
    let (pr5_m, pr5) = voxel_remesh(&holed, &VoxelParams { resolution: Resolution::Cell(0.06), project_rounds: 5, ..Default::default() }).unwrap();
    assert!(
        pr5.projected > pr1.projected || pr5_m.positions != pr1_m.positions,
        "extra project_rounds must advance backed-off projections: r1={:?} r5={:?}",
        (pr1.projected, pr1.projection_backed_off),
        (pr5.projected, pr5.projection_backed_off)
    );

    // 6. band: double shell with fill_cavities=false and visibility=true has inner-cavity surface cells whose corners
    // sit > 1 cell from the visible outer shell, so band=1.0 clamps differently from band=4.0 (project=false isolates extraction).
    let outer = icosphere(1.0, 2);
    let mut dbl = outer.clone();
    append(&mut dbl, &flipped(&scaled(&outer, 0.5, [0.0; 3])));
    let (b1, _) = voxel_remesh(
        &dbl,
        &VoxelParams { resolution: Resolution::Cell(0.12), fill_cavities: false, visibility: true, project: false, band: 1.0, ..Default::default() },
    )
    .unwrap();
    let (b4, _) = voxel_remesh(
        &dbl,
        &VoxelParams { resolution: Resolution::Cell(0.12), fill_cavities: false, visibility: true, project: false, band: 4.0, ..Default::default() },
    )
    .unwrap();
    assert_ne!(b1.positions, b4.positions, "band=1.0 vs 4.0 must change SDF distance clamping on far-from-visible nodes");
}

// ------------------------------------------------------------------------------------------------ A17 drop_hidden

#[test]
fn a17_drop_hidden_drop_inner_only_drops_faces_seen_only_from_inside() {
    let inside_out = flipped(&icosphere(1.0, 2));
    let steps = |drop_inner_only: bool| {
        json!([
            {"do": "run", "id": "vis", "module": "analysis.visibility", "params": {"dirs": 32}},
            {"do": "run", "id": "drop", "module": "topo.drop_hidden", "params": {"threshold": 0.0, "drop_inner_only": drop_inner_only}, "inputs": {"vis": "vis"}}
        ])
    };
    let keep = run_steps(inside_out.clone(), steps(false)).expect("without drop_inner_only the visible faces stay");
    assert_eq!(keep.0.n_faces(), inside_out.n_faces());
    match run_steps(inside_out.clone(), steps(true)) {
        Err(e) => assert!(e.contains("drop") || e.contains("all") || e.contains("empty"), "unexpected error: {e}"),
        Ok((m, _)) => assert!(m.n_faces() < inside_out.n_faces(), "drop_inner_only=true dropped nothing"),
    }
}

#[test]
fn a17_drop_hidden_threshold_and_min_component_faces() {
    // 1. threshold: open_box_with_inner_cube has inner faces with low positive visibility (0 < s < 0.4) and outer box
    // faces with high visibility (s > 0.5). Comparing threshold=0.0 vs threshold=0.5 proves threshold is actually used.
    let box_inner = open_box_with_inner_cube();
    let steps_thr = |threshold: f64| {
        json!([
            {"do": "run", "id": "vis", "module": "analysis.visibility", "params": {"dirs": 64}},
            {"do": "run", "id": "drop", "module": "topo.drop_hidden", "params": {"threshold": threshold}, "inputs": {"vis": "vis"}}
        ])
    };
    let (m_lo, r_lo) = run_steps(box_inner.clone(), steps_thr(0.0)).unwrap();
    let (m_hi, r_hi) = run_steps(box_inner, steps_thr(0.5)).unwrap();
    assert!(
        m_hi.n_faces() < m_lo.n_faces(),
        "raising threshold from 0.0 to 0.5 must drop partially-occluded inner faces: lo={} hi={}",
        m_lo.n_faces(),
        m_hi.n_faces()
    );
    assert!(
        r_hi[1]["counts"]["dropped_visibility"].as_i64().unwrap() > r_lo[1]["counts"]["dropped_visibility"].as_i64().unwrap()
    );

    // 2. min_component_faces: visible 4-face crumb next to a sphere survives at 0 and is dropped at 10.
    let m = ball_and_crumb(&tet_crumb());
    let steps_mc = |min_comp: usize| {
        json!([
            {"do": "run", "id": "vis", "module": "analysis.visibility", "params": {"dirs": 32}},
            {"do": "run", "id": "drop", "module": "topo.drop_hidden", "params": {"threshold": 0.0, "min_component_faces": min_comp}, "inputs": {"vis": "vis"}}
        ])
    };
    let (mc0, r0) = run_steps(m.clone(), steps_mc(0)).unwrap();
    let (mc10, r10) = run_steps(m.clone(), steps_mc(10)).unwrap();
    assert_eq!(mc0.n_faces(), m.n_faces());
    assert_eq!(r0[1]["counts"]["components_dropped"].as_i64().unwrap(), 0);
    assert_eq!(mc10.n_faces(), m.n_faces() - 4);
    assert_eq!(r10[1]["counts"]["components_dropped"].as_i64().unwrap(), 1);
}

// ------------------------------------------------------------------------------------------------ A18 parallel NMS

#[test]
fn a18_suppress_parallel_chains_drops_the_weaker_parallel_chain_within_the_radius() {
    let (m, fs) = plate_with_two_chains();
    let before = fs.edges.len();
    assert_eq!(before, 2 * 20);
    let (kept, dropped) = suppress_parallel_chains(&m, &fs, 5.0, 0.5);
    assert!(dropped > 0, "nothing dropped");
    assert_eq!(kept.edges.len() + dropped, before);
    let (kept0, dropped0) = suppress_parallel_chains(&m, &fs, 0.5, 0.5);
    assert_eq!(dropped0, 0);
    assert_eq!(kept0.edges.len(), before);
}

// ------------------------------------------------------------------------------------------------ FYM-STR7
/// `clean` at coordinates x1, x1e4 and x1e-4: same face count and topology. `weld` and `eps` are lengths in mesh
/// units, so they are scaled with the mesh. Second fixture: a closed sphere with one very thin face (|cross| 5e-14) is
/// kept whole at x1 and x1e4; the degenerate threshold must not grow with the square of a large bounding box.
/// (At x1e-4 that face IS below the size-relative threshold, so only the first fixture is checked there.)
#[test]
fn str6_m9_coordinate_scale_gives_the_same_face_count_and_topology() {
    use fymesher_core::watertight::topo_summary;
    let scaled = |m: &TriMesh, s: f64| TriMesh::new(m.positions.iter().map(|p| p.map(|x| x * s)).collect(), m.triangles.clone());
    let run = |m: &TriMesh, s: f64, seal: bool| {
        let d = CleanParams::default();
        let p = CleanParams { weld: d.weld * s, eps: d.eps * s, seal, ..d };
        let (out, _) = clean(&scaled(m, s), &p, &|_| {});
        let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("str7_scale_{}_{s:e}_{seal}.obj", m.n_faces()));
        fymesher_core::io::save(&file, &out).unwrap();
        let out = fymesher_core::io::load(&file).unwrap();
        let w = topo_summary(&out);
        (out.n_faces(), out.n_verts(), w.boundary_edges, w.nonmanifold_edges, w.components)
    };
    let ball = fymesher_core::primitives::icosphere(1.0, 3);
    let one = run(&ball, 1.0, true);
    assert_eq!(one, (ball.n_faces(), ball.n_verts(), 0, 0, 1));
    for s in [1e4, 1e-4] {
        assert_eq!(run(&ball, s, true), one, "scale {s:e}");
    }
    // the thin face: vertex m 2e-13 beside the middle of edge ab, faces (a,b,c) -> (a,b,m) (b,c,m) (c,a,m)
    let mut thin = ball.clone();
    let [a, b, c] = thin.triangles[0];
    let (pa, pb, pc) = (thin.positions[a as usize], thin.positions[b as usize], thin.positions[c as usize]);
    let mid = [0, 1, 2].map(|k| 0.5 * (pa[k] + pb[k]));
    let edge = (0..3).map(|k| (pb[k] - pa[k]).powi(2)).sum::<f64>().sqrt();
    let to_c = [0, 1, 2].map(|k| pc[k] - mid[k]);
    let d = to_c.iter().map(|x| x * x).sum::<f64>().sqrt();
    let h = 5e-14 / edge;
    thin.positions.push([0, 1, 2].map(|k| mid[k] + h * to_c[k] / d));
    let m = (thin.positions.len() - 1) as u32;
    thin.triangles[0] = [a, b, m];
    thin.triangles.push([b, c, m]);
    thin.triangles.push([c, a, m]);
    let whole = (thin.n_faces(), thin.n_verts(), 0, 0, 1);
    // no sealing: a thin face taken for degenerate would be dropped and then filled right back
    for s in [1.0, 1e4] {
        assert_eq!(run(&thin, s, false), whole, "thin face at scale {s:e}");
    }
}
