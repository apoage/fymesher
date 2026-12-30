//! FYM-X2: the `controls` module parameter of `decimate.qem`, `decimate.qem_vis` and `decimate.qem_multipart` (router
//! steps), its validation before the surface is touched, and 1 vs 16 threads determinism of the multipart path.

use std::sync::Arc;

use fymesher_core::asset::{Analysis, AnalysisKey, AnalysisKind, Asset, Provenance};
use fymesher_core::module::{run_step, Inputs};
use fymesher_core::primitives::icosphere;
use fymesher_core::registry::Registry;
use fymesher_core::{Error, TriMesh, Visibility};
use serde_json::{json, Value};

fn bits(p: [f64; 3]) -> [u64; 3] {
    p.map(f64::to_bits)
}

fn two_spheres() -> TriMesh {
    let a = icosphere(1.0, 3);
    let off = a.positions.len() as u32;
    let mut pos = a.positions.clone();
    pos.extend(a.positions.iter().map(|p| [p[0] * 0.5 + 3.0, p[1] * 0.5, p[2] * 0.5]));
    let mut tri = a.triangles.clone();
    tri.extend(a.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    TriMesh::new(pos, tri)
}

fn vis_inputs(nf: usize) -> Inputs {
    let mut inputs = Inputs::default();
    let vis = Visibility { score: vec![1.0; nf], outer: vec![1.0; nf], inner: vec![0.0; nf], ..Default::default() };
    inputs.bind("vis", AnalysisKey::base(AnalysisKind::Visibility), Analysis::Visibility(Arc::new(vis)));
    inputs
}

/// Run module `id` on `m` with `params`; the output mesh and the report detail.
fn step(id: &str, m: &TriMesh, params: Value) -> fymesher_core::Result<(TriMesh, Value)> {
    let reg = Registry::builtin();
    let md = reg.get(id).unwrap();
    let p = md.parse_params(&params)?;
    let mut asset = Asset::from_mesh(m.clone(), Provenance::Synthetic);
    let inputs = if id == "decimate.qem" { Inputs::default() } else { vis_inputs(m.n_faces()) };
    let out = run_step(md, &mut asset, &reg, &inputs, "dec", &p, None)?;
    Ok((asset.tri()?.clone(), out.report.detail))
}

const MODULES: [&str; 3] = ["decimate.qem", "decimate.qem_vis", "decimate.qem_multipart"];

/// Each module takes `controls`: the locked vertices survive at their exact positions (both components for the
/// multipart module), the detail carries the controls report, and the canonical params keep the controls (`"inf"`
/// round-trips).
#[test]
fn modules_apply_the_controls_parameter() {
    let m = two_spheres();
    let locked = [5u32, 400, 642 + 9, 642 + 300];
    let (a, b) = (m.triangles[0][0], m.triangles[0][1]);
    let ctl = json!({"version": 1, "locked_vertices": locked, "edge_cost": [[a, b, "inf"]]});
    for id in MODULES {
        let (o, detail) = step(id, &m, json!({"target_faces": 120, "controls": ctl})).unwrap_or_else(|e| panic!("{id}: {e}"));
        for &v in &locked {
            assert!(o.positions.iter().any(|q| bits(*q) == bits(m.positions[v as usize])), "{id}: locked vertex {v} lost");
        }
        let rep = if id == "decimate.qem_multipart" { &detail["report"]["controls"] } else { &detail["controls"] };
        assert_eq!(rep["locked_vertices"], json!(4), "{id}: {detail}");
        assert_eq!(rep["inf_edges_out"], json!(1), "{id}: {detail}");
        assert_eq!(rep["budget_reached"], json!(true), "{id}: {detail}");
        assert!(o.n_faces() <= 120, "{id}: {}", o.n_faces());
        let reg = Registry::builtin();
        let p = reg.get(id).unwrap().parse_params(&json!({"controls": ctl})).unwrap();
        assert_eq!(p.canonical["controls"]["edge_cost"][0][2], json!("inf"), "{id}");
        let q = reg.get(id).unwrap().parse_params(&p.canonical).unwrap();
        assert_eq!(p.canonical, q.canonical, "{id}: canonical params not a fixed point");
        // default params do not mention controls (canonical JSON / hash unchanged for every existing recipe)
        assert!(reg.get(id).unwrap().default_params().get("controls").is_none(), "{id}");
    }
}

/// Bad controls are refused: shape errors at parse time, mesh errors at run time before the surface changes.
#[test]
fn modules_reject_bad_controls_before_touching_the_asset() {
    let m = two_spheres();
    let reg = Registry::builtin();
    for id in MODULES {
        let md = reg.get(id).unwrap();
        for (bad, needle) in [
            (json!({"version": 2}), "version 2"),
            (json!({"version": 1, "edge_cost": [[0, 1, -2.0]]}), "must be finite and >= 0"),
            (json!({"version": 1, "protected_curves": [{"vertices": [0, 1]}]}), "curve_tol is required"),
            (json!({"version": 1, "bogus": 1}), "bogus"),
        ] {
            let e = md.parse_params(&json!({"controls": bad})).err().unwrap_or_else(|| panic!("{id}: accepted {bad}")).to_string();
            assert!(e.contains(needle) && e.contains(id), "{id}: '{e}' lacks '{needle}'");
        }
        let p = md.parse_params(&json!({"target_faces": 50, "controls": {"version": 1, "locked_vertices": [99999]}})).unwrap();
        let mut asset = Asset::from_mesh(m.clone(), Provenance::Synthetic);
        let (gen0, hash0) = (asset.surface_gen(), asset.surface_hash());
        let inputs = if id == "decimate.qem" { Inputs::default() } else { vis_inputs(m.n_faces()) };
        let e = run_step(md, &mut asset, &reg, &inputs, "dec", &p, None).unwrap_err();
        match &e {
            Error::Module { source, .. } => {
                assert!(matches!(**source, Error::Invalid(ref s) if s.contains("locked_vertices[0] = 99999 is out of range")), "{id}: {e}")
            }
            other => panic!("{id}: expected Module(Invalid), got {other:?}"),
        }
        assert_eq!((asset.surface_gen(), asset.surface_hash()), (gen0, hash0), "{id}: asset changed on a refused step");
    }
}

/// The multipart path with controls (two components, a protected curve on one, a lock on the other): identical at
/// 1 and 16 threads, and a component holding a lock is never retired even when its floor does not fit.
#[test]
fn multipart_controls_deterministic_and_locked_component_kept() {
    let m = two_spheres();
    // the link of vertex 0 of the first sphere, in order, as a closed curve
    let fan: Vec<[u32; 3]> = m.triangles.iter().copied().filter(|t| t.contains(&0)).collect();
    let next = |x: u32| {
        fan.iter()
            .find_map(|t| {
                let k = t.iter().position(|&v| v == 0).unwrap();
                (t[(k + 1) % 3] == x).then_some(t[(k + 2) % 3])
            })
            .unwrap()
    };
    let first = fan[0].iter().copied().find(|&v| v != 0).unwrap();
    let mut ring = vec![first];
    loop {
        let n = next(*ring.last().unwrap());
        if n == first {
            break;
        }
        ring.push(n);
    }
    let ctl = json!({"version": 1, "locked_vertices": [642 + 17], "protected_curves": [{"vertices": ring, "closed": true}], "curve_tol": 0.0});
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| step("decimate.qem_multipart", &m, json!({"target_faces": 200, "controls": ctl})).unwrap())
    };
    let (o1, d1) = run(1);
    let (o16, d16) = run(16);
    assert_eq!(o1.triangles, o16.triangles);
    assert_eq!(o1.positions.iter().map(|p| bits(*p)).collect::<Vec<_>>(), o16.positions.iter().map(|p| bits(*p)).collect::<Vec<_>>());
    assert_eq!(d1["report"], d16["report"]);
    for &v in &ring {
        assert!(o1.positions.iter().any(|q| bits(*q) == bits(m.positions[v as usize])), "curve vertex {v} lost");
    }
    // budget 4 cannot hold both spheres' floors (6 + 6): without controls the small sphere is retired, with a lock on
    // it it is kept
    let (o_plain, _) = step("decimate.qem_multipart", &m, json!({"target_faces": 8})).unwrap();
    let lk = m.positions[642 + 17];
    assert!(!o_plain.positions.iter().any(|q| q[0] > 2.0), "plain run kept the small sphere: test is vacuous");
    let (o_lk, d) = step("decimate.qem_multipart", &m, json!({"target_faces": 8, "controls": {"version": 1, "locked_vertices": [642 + 17]}})).unwrap();
    assert!(o_lk.positions.iter().any(|q| bits(*q) == bits(lk)), "locked component retired: {d}");
}

/// GLM-R1 b-10: the multipart budget-trim pass must preserve `face_weights` (from visibility), `crease_edges`, and
/// `controls` (locks / edge costs / curves) instead of re-decimating the already-decimated output unweighted.
#[test]
fn multipart_trim_pass_preserves_weights_creases_and_controls() {
    use std::collections::HashSet;
    use fymesher_core::decimate::{try_decimate_detailed, DecimateParams};
    use fymesher_core::decimate_controls::DecimateControls;
    use fymesher_core::multipart::{decimate_multipart, QemMultipartParams};

    // Component 0 (320 faces, spiky, vis=1.0): slightly larger vis_area than Component 1 -> chosen as anchor.
    // Component 1 (1280 faces, upper half vis=1.0, lower half vis=0.0): scaled so vis_area(B) ~ 0.85 * vis_area(A),
    // giving alloc[A] ~ 194, alloc[B] ~ 166 at target_faces = 360. Anchor A stalls near 300+ faces, so total_out ~ 470
    // and the trim pass must trim Component 1 by > 100 faces (from ~166 down to ~60).
    let mut comp_a = icosphere(1.2, 2); // 162 verts, 320 faces
    for (i, p) in comp_a.positions.iter_mut().enumerate() {
        let s = if i % 2 == 0 { 1.35 } else { 0.70 };
        *p = p.map(|x| x * s);
    }
    let vis_area_a = comp_a.area();
    let unit_b = icosphere(1.0, 3);
    let unit_b_upper_area: f64 = (0..unit_b.n_faces())
        .filter(|&f| {
            let t = unit_b.triangles[f];
            (unit_b.positions[t[0] as usize][2] + unit_b.positions[t[1] as usize][2] + unit_b.positions[t[2] as usize][2]) / 3.0 > 0.0
        })
        .map(|f| unit_b.face_area(f))
        .sum();
    let r_b = (0.85 * vis_area_a / unit_b_upper_area).sqrt();
    // Translate comp_b BEFORE combining so `direct_b` runs on the exact same coordinates as multipart's extracted comp_b.
    let mut comp_b = icosphere(r_b, 3); // 642 verts, 1280 faces
    for p in &mut comp_b.positions {
        p[0] += 50.0;
    }
    let off = comp_a.positions.len() as u32;
    let mut pos = comp_a.positions.clone();
    pos.extend_from_slice(&comp_b.positions);
    let mut tri = comp_a.triangles.clone();
    tri.extend(comp_b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let combined = TriMesh::new(pos, tri);

    let mut score = vec![1.0f32; comp_a.n_faces()];
    score.reserve(comp_b.n_faces());
    for t in &comp_b.triangles {
        let zc = (comp_b.positions[t[0] as usize][2] + comp_b.positions[t[1] as usize][2] + comp_b.positions[t[2] as usize][2]) / 3.0;
        score.push(if zc > 0.0 { 1.0 } else { 0.0 });
    }
    let vis = Visibility { score: score.clone(), outer: score, inner: vec![0.0; combined.n_faces()], ..Default::default() };

    // Case A (no controls, visibility face_weights + explicit crease_edges):
    let mut creases: HashSet<(u32, u32)> = HashSet::new();
    for t in &comp_b.triangles {
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            if comp_b.positions[u as usize][2].abs() < 0.25 * r_b && comp_b.positions[v as usize][2].abs() < 0.25 * r_b {
                let (a, b) = (u + off, v + off);
                creases.insert(if a < b { (a, b) } else { (b, a) });
            }
        }
    }
    let mp = QemMultipartParams {
        target_faces: 260,
        w_floor: 0.001,
        vis_low: 0.05,
        vis_high: 0.5,
        crease_weight: 500.0,
        max_normal_turn_deg: 20.0,
        stall_recovery: false,
        ..Default::default()
    };
    let (out_a, rep_a) = decimate_multipart(combined.clone(), &vis, Some(creases.clone()), &mp).unwrap();
    let comp_b_tris_out: Vec<[u32; 3]> = out_a
        .triangles
        .iter()
        .copied()
        .filter(|t| out_a.positions[t[0] as usize][0] > 25.0)
        .collect();
    let comp_a_faces_out = out_a.n_faces() - comp_b_tris_out.len();
    assert!(comp_a_faces_out > 180, "test setup: anchor comp_a should stall > 180, got {comp_a_faces_out}");
    assert!(comp_b_tris_out.len() < 80, "test setup: trim pass should reduce comp_b < 80, got {}", comp_b_tris_out.len());
    assert!(rep_a.faces_out <= 260, "trim pass should bring total to budget, got {}", rep_a.faces_out);
    // Compare comp_b output against direct visibility-weighted + creased QEM to the exact same face count:
    let b_weights: Vec<f32> = vis.score[comp_a.n_faces()..]
        .iter()
        .map(|&s| fymesher_core::modules::decimate_vis::visibility_weight(s, mp.w_floor, mp.vis_low, mp.vis_high))
        .collect();
    let b_creases: HashSet<(u32, u32)> = creases.iter().map(|&(a, b)| (a - off, b - off)).collect();
    let (direct_b, _, _) = try_decimate_detailed(
        &comp_b,
        &DecimateParams {
            target_faces: comp_b_tris_out.len(),
            crease_deg: mp.crease_deg,
            crease_weight: mp.crease_weight,
            max_normal_turn_deg: mp.max_normal_turn_deg,
            crease_edges: Some(b_creases),
            face_weights: Some(b_weights),
            stall_recovery: false,
            ..Default::default()
        },
    )
    .unwrap();
    let comp_b_pos_out: Vec<[u64; 3]> = out_a
        .positions
        .iter()
        .filter(|p| p[0] > 25.0)
        .map(|p| bits(*p))
        .collect();
    let direct_b_pos: Vec<[u64; 3]> = direct_b.positions.iter().map(|p| bits(*p)).collect();
    assert_eq!(
        comp_b_pos_out, direct_b_pos,
        "b-10: trimmed comp_b must be bit-identical to direct weighted+creased QEM at target={}",
        comp_b_tris_out.len()
    );

    // Case B (with controls on BOTH components: comp_a all locked -> stalls at 320; comp_b has 2 locked vertices):
    let mut locked_all: Vec<u32> = (0..off).collect();
    let b_lk1 = off + 10;
    let b_lk2 = off + 300;
    locked_all.push(b_lk1);
    locked_all.push(b_lk2);
    let ctl = DecimateControls {
        version: 1,
        locked_vertices: locked_all,
        edge_cost: vec![],
        protected_curves: vec![],
        curve_tol: None,
        ids: Default::default(),
    };
    let mp_ctl = QemMultipartParams {
        target_faces: 360,
        controls: Some(ctl),
        ..Default::default()
    };
    let (out_b, rep_b) = decimate_multipart(combined.clone(), &vis, None, &mp_ctl).unwrap();
    assert!(
        rep_b.faces_out <= 360,
        "b-10: controlled comp_b was skipped by trim pass: faces_out={} > 360 (controls={:?})",
        rep_b.faces_out,
        rep_b.controls
    );
    for v in [b_lk1, b_lk2] {
        assert!(
            out_b.positions.iter().any(|q| bits(*q) == bits(combined.positions[v as usize])),
            "b-10: locked vertex {v} lost during trim pass"
        );
    }
    assert!(rep_b.controls.as_ref().unwrap().budget_reached);
    assert_eq!(rep_b.controls.as_ref().unwrap().locked_vertices, (off as usize) + 2);
}

/// Kills mutant M8b (`multipart.rs` `tol_scale = dw / dc` rescaling) and checks critical-read fix C4 (untouched
/// fast-path / component reports carry real control counts).
#[test]
fn multipart_curve_tol_scales_with_whole_mesh_diagonal_and_untouched_report() {
    // Large sphere (radius 20.0) + small sphere (radius 0.5) far away so whole bbox_diag >> small sphere bbox_diag.
    let big = icosphere(20.0, 2);
    let small = icosphere(0.5, 3);
    let off = big.positions.len() as u32;
    let mut pos = big.positions.clone();
    pos.extend(small.positions.iter().map(|p| [p[0] + 100.0, p[1], p[2]]));
    let mut tri = big.triangles.clone();
    tri.extend(small.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let m = TriMesh::new(pos, tri);
    let whole_diag = m.bbox_diag();
    let small_diag = small.bbox_diag();
    assert!(whole_diag > 50.0 * small_diag);

    // Closed curve on the small sphere: link of vertex 0 of small sphere
    let fan: Vec<[u32; 3]> = small.triangles.iter().copied().filter(|t| t.contains(&0)).collect();
    let next = |x: u32| {
        fan.iter()
            .find_map(|t| {
                let k = t.iter().position(|&v| v == 0).unwrap();
                (t[(k + 1) % 3] == x).then_some(t[(k + 2) % 3])
            })
            .unwrap()
    };
    let first = fan[0].iter().copied().find(|&v| v != 0).unwrap();
    let mut ring = vec![first + off];
    loop {
        let n = next(*ring.last().unwrap() - off);
        if n == first {
            break;
        }
        ring.push(n + off);
    }
    let rel_tol = 0.002;
    let ctl = json!({
        "version": 1,
        "locked_vertices": [3],
        "protected_curves": [{"vertices": ring, "closed": true}],
        "curve_tol": rel_tol
    });
    let (_, detail) = step("decimate.qem_multipart", &m, json!({"target_faces": 100, "controls": ctl})).unwrap();
    let tol_abs = detail["report"]["controls"]["curve_tol_abs"].as_f64().unwrap();
    let want_tol_abs = rel_tol * whole_diag;
    assert!(
        (tol_abs - want_tol_abs).abs() <= 1e-6 * want_tol_abs,
        "M8b: curve_tol_abs={tol_abs} should match rel_tol * whole_diag={want_tol_abs} (small_diag*rel={})",
        rel_tol * small_diag
    );

    // Untouched fast path (`faces_in <= target_faces`): report must carry actual locked/curve counts (not zeros)
    let (_, det_fast) = step("decimate.qem_multipart", &m, json!({"target_faces": m.n_faces() + 10, "controls": ctl})).unwrap();
    let cr = &det_fast["report"]["controls"];
    assert_eq!(cr["locked_vertices"], json!(1), "{cr}");
    assert_eq!(cr["curves"], json!(1), "{cr}");
    assert_eq!(cr["curve_vertices_out"], json!(ring.len()), "{cr}");
    assert_eq!(cr["budget_reached"], json!(true), "{cr}");
}

/// FYM-T38v (Decision d): `Asset::load_with_file_vertex_map` carries the input file's vertex map from the loader so
/// `DecimateControls::resolve_for_step` never re-reads the input file (proved by deleting the file from disk before
/// calling `resolve_for_step`), including after a no-op `tri_mut()` (`gen == 1`), and refuses after a real mesh edit.
#[test]
fn resolve_for_step_uses_carried_file_vertex_map_without_rereading_file() {
    use fymesher_core::asset::{LoadOpts, Weld};
    use fymesher_core::decimate_controls::DecimateControls;
    use fymesher_core::drivers::load::load_exact_with_vertex_map;

    let d = std::env::temp_dir().join(format!("t38v_carried_vmap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let obj = d.join("rev.obj");
    let m = icosphere(1.0, 2);
    let n = m.positions.len();
    let mut body = String::new();
    for i in (0..n).rev() {
        let p = m.positions[i];
        body += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for t in &m.triangles {
        body += &format!("f {} {} {}\n", n - t[0] as usize, n - t[1] as usize, n - t[2] as usize);
    }
    std::fs::write(&obj, body).unwrap();

    let reg = Registry::builtin();
    let (m_ref, vmap_ref) = load_exact_with_vertex_map(&obj, &reg).unwrap();
    let mut asset = Asset::load_with_file_vertex_map(&obj, &LoadOpts { weld: Weld::Exact, provenance: Provenance::Unknown }, &reg).unwrap();
    // Delete the file from disk: any re-read in `resolve_for_step` fails with `not found`
    std::fs::remove_file(&obj).unwrap();

    let ctl = DecimateControls::from_json_slice("t38v", br#"{"version": 1, "locked_vertices": [0, 5, 12, 20]}"#).unwrap();
    let want = ctl.remap_and_validate("ref", &vmap_ref, &m_ref).unwrap();

    // gen == 0: matches without reading disk
    let got0 = ctl.resolve_for_step("t38v", &asset, &reg).unwrap();
    assert_eq!(got0.locked_vertices, want.locked_vertices);

    // gen == 1 after no-op tri_mut() (like topo.split_pinch with 0 splits): still matches without reading disk
    let _ = asset.tri_mut().unwrap();
    let got1 = ctl.resolve_for_step("t38v", &asset, &reg).unwrap();
    assert_eq!(got1.locked_vertices, want.locked_vertices);

    // gen == 2 after a real geometry edit: refused naming `"ids": "step"` without reading disk
    asset.tri_mut().unwrap().triangles.pop();
    let err = ctl.resolve_for_step("t38v", &asset, &reg).unwrap_err().to_string();
    assert!(err.contains("\"ids\": \"step\""), "expected ids:step refusal, got: {err}");

    let _ = std::fs::remove_dir_all(&d);
}
