//! FYM-L1b-3: tests for the 12 stage modules and the linear recipe executor (`fymesher_core::router`):
//! - N1 parameter bounds through `parse_params` / `run_step` / `evaluate` (one named test per module family);
//! - N2 zero-clone surface ownership (`pin_source_at_load == false` when unused; in-place `topo.split_pinch`);
//! - N3 visibility views validation before `Asset::load`, single file load;
//! - N4 module parameter error wording vs shared `drivers::load::weld` CLI wording;
//! - D4 P3 #2 partial surface mutation on module `Err` (immediate abort, no retry, `"asset is partly changed"`);
//! - M3 binding rules 1-5 (explicit, default latest, base, missing required, self/forward cycle, wrong kind, stale
//!   across a surface-replacing transform);
//! - M4 static liveness and immediate eviction of produced analyses, base analyses, `"source"`, and named `"ref"`s;
//! - all 21 builtin recipes (`crates/fymesher-core/recipes/*.json`) + hostile recipe limits (size, depth, path escape).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use fymesher_core::asset::{Analysis, AnalysisKind, Asset, Provenance, RefName, Surface};
use fymesher_core::module::{
    parse_typed, run_step, Connectivity, Cost, Determinism, InputSlot, Inputs, Licence, Module, ModuleInfo, ModuleKind,
    ParamDoc, Params, ProblemClass, Report, RunCtx, SlotScope,
};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::router::{
    apply_set, builtin_recipe, builtin_recipes, execute, load_recipe_file, parse_recipe_str, plan_recipe,
    run_recipe_on_files, ExecOpts, LivenessPlan, Step, MAX_JSON_DEPTH, MAX_RECIPE_BYTES,
};
use fymesher_core::{Error, FeatureSet, Result, TriMesh};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_router_linear_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn run_module_json(id: &str, mesh: TriMesh, params: Value) -> Result<Report> {
    let reg = Registry::builtin();
    let m = reg.get(id)?;
    let p = m.parse_params(&params)?;
    let mut a = Asset::from_mesh(mesh, Provenance::Synthetic);
    Ok(run_step(m, &mut a, &reg, &Inputs::default(), "s", &p, None)?.report)
}

fn eval_metric_json(id: &str, ref_mesh: TriMesh, cand_mesh: TriMesh, params: Value) -> Result<Report> {
    let reg = Registry::builtin();
    let m = reg.get(id)?;
    let p = m.parse_params(&params)?;
    let r = Asset::from_mesh(ref_mesh, Provenance::Synthetic);
    let c = Asset::from_mesh(cand_mesh, Provenance::Synthetic);
    m.evaluate(&r, &c, None, &p)
}

// ---------------------------------------------------------------------------------------------------------------------
// N1: bounds hold when modules are called directly through parse_params / run_step / evaluate
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn n1_clean_rays_and_rounds_and_dp_bounds_through_run_step() {
    for bad in [
        json!({"k1": 0}),
        json!({"k1": 4097}),
        json!({"k2": 4097}),
        json!({"k3": 4097}),
        json!({"seal_big_dirs": 4097}),
        json!({"k3_rounds": 1001}),
        json!({"partner_rounds": 1001}),
        json!({"passes": 1001}),
        json!({"seal_dp_max": 513}),
        json!({"min_escapes": 2}),
        json!({"eps": 0.0}),
        json!({"eps": -1.0}),
        json!({"seal_big_cone_deg": 200.0}),
        json!({"seal_pierce_max_share": 1.5}),
    ] {
        let e = run_module_json("clean.t210", cube(), bad.clone()).unwrap_err();
        assert!(matches!(e, Error::Invalid(_)), "clean.t210 accepted {bad}: {e}");
        assert!(e.to_string().contains("clean.t210: params"), "{bad}: {e}");
    }
    let ok = run_module_json("clean.t210", icosphere(1.0, 2), json!({"passes": 1})).unwrap();
    assert!(ok.faces_out > 0);
}

#[test]
fn n1_features_dihedral_and_voting_bounds_through_run_step() {
    for bad in [json!({"angle_deg": -0.1}), json!({"angle_deg": 180.1})] {
        let e = run_module_json("features.dihedral", cube(), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("features.dihedral: params"), "{bad}: {e}");
    }
    for bad in [
        json!({"rings": 33}),
        json!({"angle_hi": -1.0}),
        json!({"angle_lo": 181.0}),
        json!({"bridge_deg": 181.0}),
        json!({"min_chain_rel": -0.01}),
        json!({"bridge_rel": -0.01}),
        json!({"spur_rel": -0.01}),
        json!({"guides": {"version": 2}}),
    ] {
        let e = run_module_json("features.voting", cube(), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("features.voting: params"), "{bad}: {e}");
    }
}

#[test]
fn n1_decimate_qem_and_work_bounds_through_run_step() {
    for bad in [
        json!({"target_faces": 0}),
        json!({"crease_deg": -1.0}),
        json!({"crease_deg": 181.0}),
        json!({"max_normal_turn_deg": 181.0}),
        json!({"min_angle_deg": 181.0}),
        json!({"min_edge": -0.1}),
    ] {
        let e = run_module_json("decimate.qem", icosphere(1.0, 2), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("decimate.qem: params"), "{bad}: {e}");
    }
    for bad in [
        json!({"target_faces": 0}),
        json!({"crease_deg": 181.0}),
        json!({"min_edge_rel": -0.1}),
        json!({"cluster_hops": 1001}),
        json!({"thin_chains": 1001}),
        json!({"zone_rings": 1001}),
        json!({"fair_params": {"iters": 1001}}),
        json!({"fair_params": {"ring_max": 1001}}),
        json!({"fair_params": {"cap_ring_max": 1001}}),
    ] {
        let e = run_module_json("decimate.work", icosphere(1.0, 2), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("decimate.work: params"), "{bad}: {e}");
    }
}

#[test]
fn n1_visibility_dirs_and_views_bounds_through_run_step() {
    let over_views: Vec<[f64; 3]> = (0..4097).map(|i| [1.0, (i % 7) as f64 * 0.01, 0.5]).collect();
    for bad in [
        json!({"dirs": 0}),
        json!({"dirs": 7}),
        json!({"dirs": 4098}),
        json!({"eps": 0.0}),
        json!({"eps": -1e-4}),
        json!({"ground_tol": -0.1}),
        json!({"views": {"kind": "cone", "axis": [0.0, 0.0, 0.0], "half_angle_deg": 45.0}}),
        json!({"views": {"kind": "cone", "axis": [0.0, 0.0, 1.0], "half_angle_deg": 0.0}}),
        json!({"views": {"kind": "views", "dirs": []}}),
        json!({"views": {"kind": "views", "dirs": [[0.0, 0.0, 0.0]]}}),
        json!({"views": {"kind": "views", "dirs": over_views}}),
    ] {
        let e = run_module_json("analysis.visibility", cube(), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("analysis.visibility: params"), "{bad}: {e}");
    }
}

#[test]
fn n1_metrics_samples_axis_s0_and_guide_bounds() {
    for bad in [
        json!({"samples": 0}),
        json!({"samples": 50_000_001}),
        json!({"cand_frame": {"scale": 0.0, "offset": [0.0, 0.0, 0.0]}}),
    ] {
        let e = eval_metric_json("metric.dist", cube(), cube(), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("metric.dist: params"), "{bad}: {e}");
    }
    for bad in [json!({"axis": "w"}), json!({"samples": 0}), json!({"samples": 50_000_001})] {
        let e = eval_metric_json("metric.mirror_asym", cube(), cube(), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("metric.mirror_asym: params"), "{bad}: {e}");
    }
    for bad in [
        json!({"s0": 0.0}),
        json!({"s0": -1.0}),
        json!({"s0": 1e-9}), // below 1e-4 * diag on unit cube
        json!({"s0": 1e9}),  // above 1e6 * diag on unit cube
        json!({"guide_params": {"symmetry_asym_samples": 50_000_001}}),
    ] {
        let e = eval_metric_json("metric.guide_check", cube(), cube(), bad.clone()).unwrap_err();
        assert!(e.to_string().contains("metric.guide_check: params"), "{bad}: {e}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// N2: ownership (no unpinned source pin, zero mesh clone on transforms)
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn n2_transform_wrappers_move_unpinned_surface_without_clone() {
    let reg = Registry::builtin();
    for name in ["clean", "decimate", "work", "visibility"] {
        let r = builtin_recipe(name).unwrap();
        let plan = plan_recipe(&r, &reg).unwrap();
        let live = LivenessPlan::compute(&plan, false);
        assert!(!live.pin_source_at_load, "builtin:{name} must not pin 'source' at load");
    }

    // On a manifold icosphere with no pinch vertices, `topo.split_pinch` mutates in place via `tri_mut()` without
    // reallocating or cloning the positions buffer (`Arc` strong_count == 1).
    let m = icosphere(1.0, 2);
    let orig_ptr = m.positions.as_ptr();
    let mut a = Asset::from_mesh(m, Provenance::Synthetic);
    let r = parse_recipe_str(
        r#"{"recipe": 1, "id": "pinch", "steps": [{"do": "run", "id": "p", "module": "topo.split_pinch"}]}"#,
    )
    .unwrap();
    let plan = plan_recipe(&r, &reg).unwrap();
    execute(&plan, &mut a, &reg, ExecOpts::default()).unwrap();
    assert_eq!(a.tri().unwrap().positions.as_ptr(), orig_ptr, "in-place tri_mut cloned an unpinned mesh");

    // On a two-tet bowtie sharing vertex 0 (a pinch vertex), `topo.split_pinch` splits vertex 0 into 2 vertices (7 -> 8).
    let bowtie = TriMesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        vec![
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [0, 3, 2],
            [0, 4, 5],
            [0, 5, 6],
            [4, 6, 5],
            [0, 6, 4],
        ],
    );
    let mut ab = Asset::from_mesh(bowtie, Provenance::Synthetic);
    let sb = execute(&plan, &mut ab, &reg, ExecOpts::default()).unwrap();
    assert_eq!(sb.steps[0].report.as_ref().unwrap().counts["pinch_vertices_split"], 1);
    assert_eq!(ab.tri().unwrap().n_verts(), 8);
}

// ---------------------------------------------------------------------------------------------------------------------
// N3 & N4: visibility view check before load; error wording contract
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn n3_visibility_views_checked_before_load_and_loaded_once() {
    let reg = Registry::builtin();
    let d = temp_dir("n3");
    let mut r = builtin_recipe("visibility").unwrap();
    apply_set(&mut r, "vis.dirs=7").unwrap();
    // Input file does not even exist: N3 must fail on the views check BEFORE attempting to open the file.
    let missing = d.join("does_not_exist.obj");
    let err = run_recipe_on_files(&r, &missing, None, &d.join("out"), &reg, false).unwrap_err();
    assert!(err.to_string().contains("analysis.visibility: params"), "expected pre-load view error, got: {err}");
    assert!(!d.join("out").exists(), "failed pre-load validation must not create out_dir");

    // Valid run loads once, executes `vis`, and writes `run.json`.
    let mesh_path = d.join("ico.obj");
    fymesher_core::io::save_obj(&mesh_path, &icosphere(1.0, 1)).unwrap();
    let mut ok_r = builtin_recipe("visibility").unwrap();
    apply_set(&mut ok_r, "vis.dirs=16").unwrap();
    let sum = run_recipe_on_files(&ok_r, &mesh_path, None, &d.join("out_ok"), &reg, true).unwrap();
    assert_eq!(sum.faces_in, 80);
    assert_eq!(sum.steps.len(), 1);
    assert!(d.join("out_ok/run.json").is_file());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn n4_recipe_param_errors_carry_module_prefix_and_load_weld_keeps_cli_wording() {
    let reg = Registry::builtin();
    let d = temp_dir("n4");
    let mesh_path = d.join("cube.obj");
    fymesher_core::io::save_obj(&mesh_path, &cube()).unwrap();

    // Module parameter error carries `<module_id>: params: ...`
    let mut r = builtin_recipe("clean").unwrap();
    apply_set(&mut r, "clean.k1=9000").unwrap();
    let e = run_recipe_on_files(&r, &mesh_path, None, &d.join("o1"), &reg, false).unwrap_err();
    assert!(e.to_string().contains("clean.t210: params: k1 9000 is above the maximum 4096"), "{e}");

    // Shared `drivers::load::weld` keeps the CLI `--weld ... collapsed the mesh to 0 faces` message.
    let mut r2 = builtin_recipe("info").unwrap();
    apply_set(&mut r2, r#"load.weld={"mode":"tol","tol":100.0}"#).unwrap();
    let e2 = run_recipe_on_files(&r2, &mesh_path, None, &d.join("o2"), &reg, false).unwrap_err();
    assert!(e2.to_string().contains("--weld 100 collapsed the mesh to 0 faces"), "{e2}");
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------------------------------------
// D4 P3 #2: module mutating surface then returning Err aborts immediately (no retry) and reports partly-changed asset
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

const fn dummy_info(id: &'static str, kind: ModuleKind) -> ModuleInfo {
    ModuleInfo {
        id,
        version: 1,
        kind,
        classes: &[ProblemClass::Any],
        connectivity: Connectivity::Preserving,
        licence: Licence::Permissive,
        determinism: Determinism::Exact,
        cost: Cost::Light,
        timeout_s: None,
        weights: None,
        summary: "test dummy",
        catalogue: &[],
        bytes_per_tri: 0.0,
    }
}

static HALF_FAIL_CALLS: AtomicUsize = AtomicUsize::new(0);
static AFTER_FAIL_CALLS: AtomicUsize = AtomicUsize::new(0);

struct HalfMutateFail;
static HALF_MUTATE_INFO: ModuleInfo = dummy_info("test.half_mutate_fail", ModuleKind::Transform);

impl Module for HalfMutateFail {
    fn info(&self) -> &'static ModuleInfo {
        &HALF_MUTATE_INFO
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<EmptyParams>(HALF_MUTATE_INFO.id, v)
    }
    fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        HALF_FAIL_CALLS.fetch_add(1, Ordering::SeqCst);
        cx.asset.replace_surface(Surface::Tri(Arc::new(icosphere(1.0, 1))));
        Err(Error::Invalid("mid-step failure after replace_surface".into()))
    }
}

struct PureFail;
static PURE_FAIL_INFO: ModuleInfo = dummy_info("test.pure_fail", ModuleKind::Analysis);

impl Module for PureFail {
    fn info(&self) -> &'static ModuleInfo {
        &PURE_FAIL_INFO
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<EmptyParams>(PURE_FAIL_INFO.id, v)
    }
    fn run(&self, _cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        Err(Error::Invalid("clean failure before any surface mutation".into()))
    }
}

struct AfterStep;
static AFTER_INFO: ModuleInfo = dummy_info("test.after", ModuleKind::Analysis);

impl Module for AfterStep {
    fn info(&self) -> &'static ModuleInfo {
        &AFTER_INFO
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<EmptyParams>(AFTER_INFO.id, v)
    }
    fn run(&self, _cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        AFTER_FAIL_CALLS.fetch_add(1, Ordering::SeqCst);
        Ok(Report::default())
    }
}

static M_HALF_FAIL: HalfMutateFail = HalfMutateFail;
static M_PURE_FAIL: PureFail = PureFail;
static M_AFTER: AfterStep = AfterStep;

#[test]
fn d4_module_mutating_surface_then_failing_aborts_and_reports_partly_changed() {
    HALF_FAIL_CALLS.store(0, Ordering::SeqCst);
    AFTER_FAIL_CALLS.store(0, Ordering::SeqCst);
    let reg = Registry::builtin().try_with(&[&M_HALF_FAIL, &M_PURE_FAIL, &M_AFTER]).unwrap();

    let rec = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "half-fail",
            "steps": [
                {"do": "run", "id": "bad", "module": "test.half_mutate_fail"},
                {"do": "run", "id": "never", "module": "test.after"}
            ]
        }"#,
    )
    .unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(cube(), Provenance::Synthetic);
    let err = execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap_err();
    let msg = err.to_string();
    assert!(matches!(err, Error::Module { ref module, .. } if module == "test.half_mutate_fail"), "{msg}");
    assert!(msg.contains("asset is partly changed; run aborted"), "missing partly-changed report: {msg}");
    assert_eq!(HALF_FAIL_CALLS.load(Ordering::SeqCst), 1, "failed step must never be retried");
    assert_eq!(AFTER_FAIL_CALLS.load(Ordering::SeqCst), 0, "steps after failure must not run");
    assert_eq!(asset.trace.len(), 1);
    assert_eq!(asset.trace[0].decision, "failed: asset is partly changed; run aborted");

    // A failure that did NOT touch the surface aborts immediately without claiming the surface changed.
    let rec2 = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "pure-fail",
            "steps": [
                {"do": "run", "id": "bad", "module": "test.pure_fail"},
                {"do": "run", "id": "never", "module": "test.after"}
            ]
        }"#,
    )
    .unwrap();
    let plan2 = plan_recipe(&rec2, &reg).unwrap();
    let mut asset2 = Asset::from_mesh(cube(), Provenance::Synthetic);
    let err2 = execute(&plan2, &mut asset2, &reg, ExecOpts::default()).unwrap_err();
    assert!(!err2.to_string().contains("partly changed"), "{err2}");
    assert_eq!(AFTER_FAIL_CALLS.load(Ordering::SeqCst), 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// M3 bindings (rules 1-5) & M4 static liveness / immediate eviction
// ---------------------------------------------------------------------------------------------------------------------

struct NeedsFeaturesAndRefBvh;
static NEEDS_FB_INFO: ModuleInfo = dummy_info("test.needs_feat_and_ref_bvh", ModuleKind::Analysis);

static OBSERVED_EDGES: AtomicUsize = AtomicUsize::new(0);
static OBSERVED_REF_PRIMS: AtomicUsize = AtomicUsize::new(0);
static CAPTURED_WEAK_FEAT: Mutex<Option<Weak<FeatureSet>>> = Mutex::new(None);
static CAPTURED_WEAK_CLEANED: Mutex<Option<Weak<TriMesh>>> = Mutex::new(None);

impl Module for NeedsFeaturesAndRefBvh {
    fn info(&self) -> &'static ModuleInfo {
        &NEEDS_FB_INFO
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<EmptyParams>(NEEDS_FB_INFO.id, v)
    }
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![
            InputSlot { name: "feat", kind: AnalysisKind::Features, scope: SlotScope::Main, required: true },
            InputSlot { name: "clean_bvh", kind: AnalysisKind::Bvh, scope: SlotScope::Ref("cleaned"), required: true },
        ]
    }
    fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        let Analysis::Features(fs) = cx.inputs.require("feat")? else {
            return Err(Error::Recipe("expected Features".into()));
        };
        OBSERVED_EDGES.store(fs.edges.len(), Ordering::SeqCst);
        *CAPTURED_WEAK_FEAT.lock().unwrap() = Some(Arc::downgrade(fs));

        let Analysis::Bvh(bvh) = cx.inputs.require("clean_bvh")? else {
            return Err(Error::Recipe("expected Bvh".into()));
        };
        OBSERVED_REF_PRIMS.store(bvh.len(), Ordering::SeqCst);

        let Surface::Tri(clean_arc) = cx.asset.reference(&RefName("cleaned".into()))? else {
            return Err(Error::Recipe("expected Tri ref".into()));
        };
        *CAPTURED_WEAK_CLEANED.lock().unwrap() = Some(Arc::downgrade(clean_arc));
        Ok(Report::default())
    }
}

static M_NEEDS_FB: NeedsFeaturesAndRefBvh = NeedsFeaturesAndRefBvh;

#[test]
fn m3_explicit_and_default_latest_and_base_bindings_and_m4_eviction() {
    let reg = Registry::builtin().try_with(&[&M_NEEDS_FB]).unwrap();

    // Two features producers on `cleaned` -> `decimate.qem` -> new features producers `f_loose` (10 deg) and `f_tight`
    // (170 deg on a cube -> 0 edges!).
    // 1) Default binding (omitted `inputs`) must pick the LATEST producer `f_tight` (0 edges).
    let rec_latest = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "m3-latest",
            "steps": [
                {"do": "run", "id": "c", "module": "topo.split_pinch", "ref": "cleaned"},
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 12}},
                {"do": "run", "id": "f_loose", "module": "features.dihedral", "params": {"angle_deg": 30.0}},
                {"do": "run", "id": "f_tight", "module": "features.dihedral", "params": {"angle_deg": 170.0}},
                {"do": "run", "id": "use", "module": "test.needs_feat_and_ref_bvh"},
                {"do": "run", "id": "tail", "module": "metric.info"}
            ]
        }"#,
    )
    .unwrap();
    let plan_latest = plan_recipe(&rec_latest, &reg).unwrap();
    let mut asset = Asset::from_mesh(cube(), Provenance::Synthetic);
    let sum = execute(&plan_latest, &mut asset, &reg, ExecOpts { explain: true, ..Default::default() }).unwrap();
    assert_eq!(OBSERVED_EDGES.load(Ordering::SeqCst), 0, "default binding must choose latest provider f_tight");
    assert_eq!(OBSERVED_REF_PRIMS.load(Ordering::SeqCst), 12);

    // M4 verification:
    // - `f_loose` had no consumer (since `use` bound to `f_tight`), so `Features@f_loose` was evicted right after `f_loose`!
    assert!(sum.steps[2].evicted.contains(&"Features@f_loose".to_string()), "{:?}", sum.steps[2].evicted);
    // - `f_tight`, `Bvh@base:cleaned`, and `ref:cleaned` had last consumer `use` (step 4), so all three were evicted
    //   right after step 4, BEFORE `tail` (step 5) ran!
    let ev4 = &sum.steps[4].evicted;
    assert!(ev4.contains(&"Features@f_tight".to_string()), "{ev4:?}");
    assert!(ev4.contains(&"Bvh@base:cleaned".to_string()), "{ev4:?}");
    assert!(ev4.contains(&"ref:cleaned".to_string()), "{ev4:?}");
    assert_eq!(sum.steps[4].cache_heap_bytes, 0);
    assert!(
        CAPTURED_WEAK_FEAT.lock().unwrap().as_ref().unwrap().upgrade().is_none(),
        "evicted Features Arc still alive"
    );
    assert!(
        CAPTURED_WEAK_CLEANED.lock().unwrap().as_ref().unwrap().upgrade().is_none(),
        "dropped 'cleaned' ref surface Arc still alive after surface replacement"
    );

    // 2) Explicit binding `"inputs": {"feat": "f_loose"}` must override default and pick `f_loose` (12 sharp cube edges)!
    let rec_explicit = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "m3-explicit",
            "steps": [
                {"do": "run", "id": "c", "module": "topo.split_pinch", "ref": "cleaned"},
                {"do": "run", "id": "f_loose", "module": "features.dihedral", "params": {"angle_deg": 30.0}},
                {"do": "run", "id": "f_tight", "module": "features.dihedral", "params": {"angle_deg": 170.0}},
                {"do": "run", "id": "use", "module": "test.needs_feat_and_ref_bvh", "inputs": {"feat": "f_loose"}}
            ]
        }"#,
    )
    .unwrap();
    let plan_exp = plan_recipe(&rec_explicit, &reg).unwrap();
    let mut asset2 = Asset::from_mesh(cube(), Provenance::Synthetic);
    execute(&plan_exp, &mut asset2, &reg, ExecOpts::default()).unwrap();
    assert_eq!(OBSERVED_EDGES.load(Ordering::SeqCst), 12, "explicit binding must select f_loose");
}

#[test]
fn m3_rejects_unknown_step_wrong_kind_self_and_forward_cycles_and_stale_across_transform() {
    let reg = Registry::builtin().try_with(&[&M_NEEDS_FB]).unwrap();

    let check_err = |src: &str, needle: &str| {
        let r = parse_recipe_str(src).unwrap();
        let e = match plan_recipe(&r, &reg) {
            Ok(_) => panic!("expected error containing '{needle}', but plan_recipe succeeded"),
            Err(e) => e,
        };
        assert!(matches!(e, Error::Recipe(_)), "expected Error::Recipe, got: {e}");
        assert!(e.to_string().contains(needle), "expected '{needle}' in '{e}'");
    };

    // Unknown module id
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [{"do": "run", "id": "s", "module": "no.such_module"}]}"#,
        "unknown module no.such_module",
    );

    // Unknown step in explicit binding
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [{"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "ghost"}}]}"#,
        "binds to unknown step 'ghost'",
    );

    // Self-binding cycle
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [{"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "d"}}]}"#,
        "binds to itself ('d')",
    );

    // Forward / 2-step cyclic binding
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [
            {"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "f"}},
            {"do": "run", "id": "f", "module": "features.dihedral"}
        ]}"#,
        "binds to later step 'f'",
    );

    // Wrong kind (binding Features slot to analysis.visibility, which provides Visibility + Measures)
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [
            {"do": "run", "id": "v", "module": "analysis.visibility"},
            {"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "v"}}
        ]}"#,
        "wants Features, but step 'v' (analysis.visibility) provides",
    );

    // Rule 4: required slot with no producer
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [
            {"do": "run", "id": "c", "module": "topo.split_pinch", "ref": "cleaned"},
            {"do": "run", "id": "u", "module": "test.needs_feat_and_ref_bvh"}
        ]}"#,
        "step u: input 'feat' (Features) has no producer",
    );

    // Rule 5: explicit binding across a surface-replacing transform is stale (exact ROUTER_v02 1.3 wording)
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [
            {"do": "run", "id": "f", "module": "features.dihedral"},
            {"do": "run", "id": "c", "module": "clean.t210"},
            {"do": "run", "id": "d", "module": "decimate.qem", "inputs": {"creases": "f"}}
        ]}"#,
        "step d: input 'creases' from step 'f' is stale: step 'c' replaced the surface",
    );

    // Rule 5 on implicit required slot across a transform
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [
            {"do": "run", "id": "f", "module": "features.dihedral"},
            {"do": "run", "id": "c", "module": "topo.split_pinch", "ref": "cleaned"},
            {"do": "run", "id": "u", "module": "test.needs_feat_and_ref_bvh"}
        ]}"#,
        "step u: input 'feat' from step 'f' is stale: step 'c' replaced the surface",
    );

    // Unpinned reference surface
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [
            {"do": "run", "id": "f", "module": "features.dihedral"},
            {"do": "run", "id": "u", "module": "test.needs_feat_and_ref_bvh"}
        ]}"#,
        "reads reference 'cleaned', which no earlier step pins",
    );

    // Reserved ref name "source"
    check_err(
        r#"{"recipe": 1, "id": "bad", "steps": [{"do": "run", "id": "c", "module": "clean.t210", "ref": "source"}]}"#,
        "ref name 'source' is reserved",
    );
}

#[test]
fn m4_pins_and_evicts_source_ref_only_when_post_transform_metric_needs_it() {
    let reg = Registry::builtin();
    let rec = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "decimate-and-score",
            "steps": [
                {"do": "run", "id": "dec", "module": "decimate.qem", "params": {"target_faces": 20}},
                {"do": "run", "id": "sc", "module": "metric.quality"},
                {"do": "run", "id": "inf", "module": "metric.info"}
            ]
        }"#,
    )
    .unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    // Without an external candidate, `sc` (`metric.quality`) compares `source` (80 faces) vs `dec` (20 faces), and
    // `inf` (`metric.info`) also runs post-transform so `ref:source` is evicted right after `inf`.
    let live = LivenessPlan::compute(&plan, false);
    assert!(live.pin_source_at_load);
    let mut a = Asset::from_mesh(icosphere(1.0, 1), Provenance::Synthetic);
    let sum = execute(&plan, &mut a, &reg, ExecOpts::default()).unwrap();
    let sc_rep = sum.steps[1].report.as_ref().unwrap();
    assert_eq!(sc_rep.faces_in, 80, "reference must be the 80-face loaded source");
    assert_eq!(sc_rep.faces_out, 20, "candidate must be the 20-face decimated surface");
    assert!(sum.steps[2].evicted.contains(&"ref:source".to_string()), "{:?}", sum.steps[2].evicted);
    assert!(a.reference(&RefName("source".into())).is_err(), "'source' ref must be dropped after last metric");
}

// ---------------------------------------------------------------------------------------------------------------------
// All 21 builtin recipes + hostile recipe limits
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn all_builtin_recipes_parse_and_plan_against_builtin_registry() {
    let reg = Registry::builtin();
    let recipes_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
    let recipe_json_count = std::fs::read_dir(&recipes_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
        .count();
    assert!(recipe_json_count > 0, "no builtin recipe JSON files in {}", recipes_dir.display());
    assert_eq!(builtin_recipes().len(), recipe_json_count);
    for b in builtin_recipes() {
        let r = builtin_recipe(b.name).unwrap();
        assert_eq!(r.id, b.name);
        assert!(!r.doc.is_empty(), "{} missing doc", b.name);
        plan_recipe(&r, &reg).unwrap_or_else(|e| panic!("builtin:{} failed to plan: {e}", b.name));
        if let Some(alias) = b.alias {
            assert_eq!(builtin_recipe(alias).unwrap().id, b.name);
        }
    }
}

#[test]
fn recipe_rejects_oversized_deeply_nested_empty_and_traversal_saves() {
    let reg = Registry::builtin();
    let d = temp_dir("hostile_core");

    // 1. Empty recipe
    assert!(parse_recipe_str("   \n\t ").is_err());

    // 2. 10 MB recipe file rejected by metadata size check before reading
    let big = d.join("ten_mb.json");
    {
        let f = std::fs::File::create(&big).unwrap();
        f.set_len(10 * 1024 * 1024).unwrap();
    }
    let e = load_recipe_file(&big).unwrap_err();
    assert!(e.to_string().contains(&MAX_RECIPE_BYTES.to_string()), "{e}");

    // 3. Deep JSON nesting (> MAX_JSON_DEPTH) rejected before serde_json recursion
    let deep = "[".repeat(MAX_JSON_DEPTH + 5) + &"]".repeat(MAX_JSON_DEPTH + 5);
    let e = parse_recipe_str(&deep).unwrap_err();
    assert!(e.to_string().contains("nesting depth"), "{e}");

    // 4. Path traversal & absolute save paths rejected at plan time
    for bad_path in ["../escape.glb", "sub/../../escape.obj", "/abs/out.glb", ""] {
        let mut r = builtin_recipe("clean").unwrap();
        r.steps[1] = Step::Save { id: Some("out".into()), path: bad_path.into(), what: None, writer: None };
        assert!(plan_recipe(&r, &reg).is_err(), "accepted unsafe save path '{bad_path}'");
    }

    // 5. Missing budget.tris when "$budget.tris" is referenced
    let r_nobudget = parse_recipe_str(
        r#"{"recipe": 1, "id": "nb", "steps": [{"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": "$budget.tris"}}]}"#,
    )
    .unwrap();
    assert!(plan_recipe(&r_nobudget, &reg).err().unwrap().to_string().contains("has no budget.tris"));

    // 6. Lane-L9 constructs rejected cleanly with Error::Recipe
    let r_when = parse_recipe_str(
        r#"{"recipe": 1, "id": "w", "steps": [{"do": "run", "id": "c", "module": "clean.t210", "when": "tris > 10"}]}"#,
    )
    .unwrap();
    assert!(plan_recipe(&r_when, &reg).err().unwrap().to_string().contains("lane L9"));

    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------------------------------------
// FYM-L1b-4: N1 bounds, N2 ownership, N6/S2/S7 writers, and full-parameter parity for remesh.tri, field.cross, quad.route_a
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn n1_l1b4_remesh_tri_static_and_size_bounds() {
    let reg = Registry::builtin();
    let m = reg.get("remesh.tri").unwrap();

    // Every static bound fails in `parse_params` BEFORE any mesh load.
    for bad in [
        json!({"target_faces": 0}),
        json!({"target_edge": 0.0}),
        json!({"target_edge": -0.1}),
        json!({"target_rel": 0.0}),
        json!({"target_rel": -0.05}),
        json!({"target_faces": 100, "target_edge": 0.1}),
        json!({"target_faces": 100, "target_rel": 0.05}),
        json!({"target_edge": 0.1, "target_rel": 0.05}),
        json!({"iterations": 1001}),
        json!({"budget_iterations": 1001}),
        json!({"feature_angle": -1.0}),
        json!({"feature_angle": 181.0}),
        json!({"features": "nope"}),
        json!({"use_guides_slot": true, "guides": {"version": 1}}),
    ] {
        let e = m.parse_params(&bad).err().unwrap_or_else(|| panic!("remesh.tri accepted {bad}"));
        assert!(matches!(e, Error::Invalid(_)), "{bad}: {e}");
        assert!(e.to_string().contains("remesh.tri: params"), "{bad}: {e}");
    }

    // Input-dependent `check_remesh_size` fails right after load and before any remesh allocation.
    let e_faces = run_module_json("remesh.tri", cube(), json!({"target_faces": 10_000_001})).unwrap_err();
    assert!(e_faces.to_string().contains("above the maximum"), "{e_faces}");
    let e_edge = run_module_json("remesh.tri", cube(), json!({"target_edge": 1e-6})).unwrap_err();
    assert!(e_edge.to_string().contains("below the minimum"), "{e_edge}");
    let e_rel = run_module_json("remesh.tri", cube(), json!({"target_rel": 1e-7})).unwrap_err();
    assert!(e_rel.to_string().contains("below the minimum"), "{e_rel}");
}

#[test]
fn n1_l1b4_field_cross_static_bounds() {
    let reg = Registry::builtin();
    let m = reg.get("field.cross").unwrap();

    for bad in [
        json!({"features": "bogus"}),
        json!({"feature_angle": -0.1}),
        json!({"feature_angle": 180.1}),
        json!({"thin_bands": 1001}),
        json!({"parallel_nms": -0.5}),
        json!({"feature_params": {"rings": 33}}),
        json!({"feature_params": {"angle_hi": 185.0}}),
        json!({"feature_params": {"min_chain_rel": -0.1}}),
        json!({"feature_params": {"unknown_voting_key": 1}}),
        json!({"params": {"eig_iters": 1001}}),
        json!({"params": {"tangent_hops": 1001}}),
        json!({"params": {"cluster_hops": 1001}}),
        json!({"params": {"curv_smooth": 1001}}),
        json!({"params": {"proxy_smooth": 1001}}),
        json!({"params": {"eps": 0.0}}),
        json!({"params": {"eps": -1e-8}}),
        json!({"params": {"curv_r0_rel": 0.0}}),
        json!({"params": {"conflict_min": 1.5}}),
        json!({"params": {"w_curv": -0.1}}),
        json!({"params": {"unknown_field_key": 1}}),
        json!({"use_guides_slot": true, "guides": {"version": 1}}),
    ] {
        let e = m.parse_params(&bad).err().unwrap_or_else(|| panic!("field.cross accepted {bad}"));
        assert!(matches!(e, Error::Invalid(_)), "{bad}: {e}");
        assert!(e.to_string().contains("field.cross: params"), "{bad}: {e}");
    }
}

#[test]
fn n1_l1b4_quad_route_a_static_and_input_bounds() {
    let reg = Registry::builtin();
    let m = reg.get("quad.route_a").unwrap();

    let seventeen: Vec<usize> = (1..=17).map(|i| i * 100).collect();
    for bad in [
        json!({"budgets": []}),
        json!({"budgets": [0]}),
        json!({"budgets": [400, 0]}),
        json!({"budgets": seventeen}),
        json!({"work_mode": "bogus"}),
        json!({"close": {"mode": "bogus"}}),
        json!({"close": {"cell_rel": 0.0}}),
        json!({"close": {"cell_rel": -0.01}}),
        json!({"close": {"max_cells_axis": 0}}),
        json!({"close": {"max_cells_axis": 641}}),
        json!({"close": {"max_close": 17}}),
        json!({"guide": {"symmetry_mode": "quarter"}}),
        json!({"guide": {"resample_rel": 0.0}}),
        json!({"guide": {"symmetry_asym_samples": 50_000_001u64}}),
        json!({"overshoot": -1.0}),
        json!({"overshoot": -1.5}),
        json!({"ladder_window": 0.0}),
        json!({"scale_ladder": []}),
        json!({"scale_ladder": [0.0]}),
        json!({"refit": {"rounds": 301}}),
        json!({"refit": {"samples": 50_000_001u64}}),
        json!({"thin_rounds": 1001}),
        json!({"relax_iters": 1001}),
        json!({"field": {"eps": 0.0}}),
        json!({"sizing": {"curv_angle_deg": 0.0}}),
        json!({"sizing": {"min_density": 2.0, "max_density": 1.0}}),
        json!({"caps": {"inner_rel": 0.0}}),
        json!({"walk_guards": [{"min_quality": 1.5}]}),
        json!({"walk_guards": [{"unknown_guard_key": 1}]}),
        json!({"work_mesh": ""}),
        json!({"work_mesh": "/definitely/no/such/work_mesh_l1b4.glb"}),
        json!({"use_work_ref": true, "work_mesh": "x.glb"}),
    ] {
        let e = m.parse_params(&bad).err().unwrap_or_else(|| panic!("quad.route_a accepted {bad}"));
        assert!(matches!(e, Error::Invalid(_)), "{bad}: {e}");
        assert!(e.to_string().contains("quad.route_a: params"), "{bad}: {e}");
    }

    // Input-dependent `check_faces` right after load and before any quad work.
    let e_in = run_module_json("quad.route_a", cube(), json!({"budgets": [10_000_001]})).unwrap_err();
    assert!(e_in.to_string().contains("above the maximum"), "{e_in}");
}

#[test]
fn l1b4_guides_input_rejects_missing_invalid_dir_and_nonregular_before_load() {
    let d = temp_dir("guides_input");
    let reg = Registry::builtin();
    let remesh = reg.get("remesh.tri").unwrap();

    // 1. Missing file
    let missing = d.join("missing.json");
    let e = remesh
        .parse_params(&json!({"guides": missing.to_string_lossy()}))
        .err()
        .expect("missing guides must fail in parse_params");
    assert!(e.to_string().contains("not found"), "{e}");

    // 2. Directory passed as guides path
    let sub = d.join("dir_guides.json");
    std::fs::create_dir_all(&sub).unwrap();
    let e = remesh
        .parse_params(&json!({"guides": sub.to_string_lossy()}))
        .err()
        .expect("directory guides must fail in parse_params");
    assert!(e.to_string().contains("is a directory"), "{e}");

    // 3. Guides file that fails `Guides::validate()` (loop has < 3 points)
    let bad_val = d.join("invalid_loop.json");
    std::fs::write(
        &bad_val,
        r#"{"version": 1, "loops": [{"id": "l0", "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}]}"#,
    )
    .unwrap();
    let e = remesh
        .parse_params(&json!({"guides": bad_val.to_string_lossy()}))
        .err()
        .expect("invalid guides must fail in parse_params");
    assert!(e.to_string().contains("loop") || e.to_string().contains("points"), "{e}");

    // 4. Inline invalid guides (`version: 2`)
    let e = remesh
        .parse_params(&json!({"guides": {"version": 2}}))
        .err()
        .expect("inline version 2 guides must fail");
    assert!(e.to_string().contains("version"), "{e}");

    // 5. Unix FIFO as guides file -> rejected immediately via `metadata().is_file()` without opening/hanging
    #[cfg(unix)]
    {
        let fifo = d.join("fifo_guides.json");
        assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let e = remesh
            .parse_params(&json!({"guides": fifo.to_string_lossy()}))
            .err()
            .expect("FIFO guides must fail immediately");
        assert!(e.to_string().contains("not a regular file"), "{e}");
    }

    // 6. Valid guides file parses, validates, and canonical JSON is a fixed point
    let ok_path = d.join("valid_guides.json");
    std::fs::write(
        &ok_path,
        r#"{"version": 1, "symmetry": {"axis": "x", "offset": 0.0}}"#,
    )
    .unwrap();
    let p1 = remesh.parse_params(&json!({"guides": ok_path.to_string_lossy()})).unwrap();
    let p2 = remesh.parse_params(&p1.canonical).unwrap();
    assert_eq!(p1.canonical, p2.canonical);

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn l1b4_remesh_tri_honours_bound_features_slot_and_all_params() {
    let reg = Registry::builtin();

    // 1. Bound `features` slot: `features.dihedral` at `angle_deg = 179.0` detects 0 sharp edges on a cube, whereas
    //    `remesh.tri` on its own (`feature_angle = 35.0`, `features = "dihedral"`) detects all 12 sharp cube creases!
    let rec_bound = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "remesh-bound-feat",
            "steps": [
                {"do": "run", "id": "feat", "module": "features.dihedral", "params": {"angle_deg": 179.0}},
                {"do": "run", "id": "rem", "module": "remesh.tri",
                 "params": {"target_edge": 0.35, "iterations": 2, "feature_angle": 35.0, "features": "dihedral"},
                 "inputs": {"features": "feat"}}
            ]
        }"#,
    )
    .unwrap();
    let plan_bound = plan_recipe(&rec_bound, &reg).unwrap();
    let mut a_bound = Asset::from_mesh(cube(), Provenance::Synthetic);
    let sum_bound = execute(&plan_bound, &mut a_bound, &reg, ExecOpts::default()).unwrap();
    let rep_bound = sum_bound.steps[1].report.as_ref().unwrap();
    assert_eq!(
        rep_bound.counts["feature_edges_in"], 0,
        "bound 179-deg FeatureSet (0 edges) must override internal 35-deg detector"
    );

    let rep_unbound = run_module_json(
        "remesh.tri",
        cube(),
        json!({"target_edge": 0.35, "iterations": 2, "feature_angle": 35.0, "features": "dihedral"}),
    )
    .unwrap();
    assert_eq!(rep_unbound.counts["feature_edges_in"], 12);
    assert_ne!(a_bound.surface_hash(), {
        let mut a2 = Asset::from_mesh(cube(), Provenance::Synthetic);
        let m = reg.get("remesh.tri").unwrap();
        let p = m
            .parse_params(&json!({"target_edge": 0.35, "iterations": 2, "feature_angle": 35.0, "features": "dihedral"}))
            .unwrap();
        run_step(m, &mut a2, &reg, &Inputs::default(), "s", &p, None).unwrap();
        a2.surface_hash()
    });

    // 2. Non-default parameter parity vs `drivers::remesh_budgeted` + N2 zero-clone take (`pin_source_at_load == false`)
    let ico = icosphere(1.0, 3);
    let direct = fymesher_core::drivers::remesh_budgeted(
        ico.clone(),
        &fymesher_core::drivers::remesh::RemeshBudget {
            target_edge: None,
            target_faces: Some(240),
            target_rel: None,
            iterations: 3,
            feature_angle: 22.0,
            features: "dihedral".into(),
            predecimate: Some(400),
            budget_iterations: 2,
            ..Default::default()
        },
        || Ok(None),
        &|_| {},
    )
    .unwrap();

    let rec_parity = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "remesh-full-params",
            "steps": [
                {"do": "run", "id": "rem", "module": "remesh.tri",
                 "params": {
                    "target_faces": 240,
                    "iterations": 3,
                    "feature_angle": 22.0,
                    "features": "dihedral",
                    "predecimate": 400,
                    "budget_iterations": 2
                 }}
            ]
        }"#,
    )
    .unwrap();
    let plan_parity = plan_recipe(&rec_parity, &reg).unwrap();
    let live = LivenessPlan::compute(&plan_parity, false);
    assert!(!live.pin_source_at_load, "remesh.tri without post-transform metric must not pin source");
    let mut a_par = Asset::from_mesh(ico, Provenance::Synthetic);
    let weak_in = match a_par.surface() {
        Surface::Tri(arc) => Arc::downgrade(arc),
        Surface::Poly(_) => unreachable!(),
    };
    execute(&plan_parity, &mut a_par, &reg, ExecOpts::default()).unwrap();
    assert_eq!(weak_in.strong_count(), 0, "input Arc<TriMesh> must be dropped without lingering references");
    assert_eq!(a_par.tri().unwrap().positions, direct.mesh.positions);
    assert_eq!(a_par.tri().unwrap().triangles, direct.mesh.triangles);
}

#[test]
fn l1b4_field_cross_zero_clone_borrow_and_predecimate_artefacts() {
    let reg = Registry::builtin();
    let d = temp_dir("field_cross");
    let mesh = icosphere(1.0, 2);

    // 1. Plain `builtin:field`: `field.cross` is `Analysis` (`surface_gen() == 0`), streams exact LE f32 `field_dirs.f32`,
    //    compact `features.json` / `singularities.json`, pretty `field_report.json`, and evicts `CrossField@field` right
    //    after `field_dirs.f32` is saved.
    let rec = builtin_recipe("field").unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(mesh.clone(), Provenance::Synthetic);
    let out1 = d.join("plain");
    let sum = execute(
        &plan,
        &mut asset,
        &reg,
        ExecOpts { out_dir: Some(&out1), write_run_json: true, ..ExecOpts::default() },
    )
    .unwrap();
    assert_eq!(asset.surface_gen(), 0, "field.cross without predecimate must leave main surface untouched (gen 0)");
    assert!(
        sum.steps[2].evicted.contains(&"CrossField@field".to_string()),
        "CrossField must be evicted right after field_dirs save: {:?}",
        sum.steps
    );
    let dirs_bytes = std::fs::read(out1.join("field_dirs.f32")).unwrap();
    assert_eq!(dirs_bytes.len(), mesh.n_faces() * 3 * 4);
    // Verify LE f32 unit-length direction vectors (`|d| == 1.0` on non-degenerate icosphere faces)
    for chunk in dirs_bytes.as_chunks::<12>().0 {
        let x = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let y = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let z = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let len = (x * x + y * y + z * z).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "bad LE f32 direction ({x}, {y}, {z}), |d|={len}");
    }
    let feat_text = std::fs::read_to_string(out1.join("features.json")).unwrap();
    assert!(!feat_text.ends_with('\n'), "legacy field features.json has no trailing newline");
    let rep_text = std::fs::read_to_string(out1.join("field_report.json")).unwrap();
    assert!(!rep_text.ends_with('\n'), "legacy field_report.json has no trailing newline");

    // 2. `builtin:field-predec`: produces `work.glb` (`artefact:field_work`) + predecimated `field_dirs.f32`
    let mut rec_pre = builtin_recipe("field-predec").unwrap();
    apply_set(&mut rec_pre, "budget.tris=120").unwrap();
    apply_set(&mut rec_pre, "field.features=dihedral").unwrap();
    let plan_pre = plan_recipe(&rec_pre, &reg).unwrap();
    let mut asset_pre = Asset::from_mesh(icosphere(1.0, 3), Provenance::Synthetic);
    let out2 = d.join("predec");
    execute(
        &plan_pre,
        &mut asset_pre,
        &reg,
        ExecOpts { out_dir: Some(&out2), write_run_json: true, ..ExecOpts::default() },
    )
    .unwrap();
    assert!(out2.join("work.glb").is_file(), "field-predec must write work.glb");
    let work_loaded = fymesher_core::io::load_checked(&out2.join("work.glb"), &reg).unwrap();
    assert_eq!(work_loaded.n_faces(), 120);
    assert_eq!(std::fs::read(out2.join("field_dirs.f32")).unwrap().len(), 120 * 12);

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn l1b4_quad_route_a_work_mesh_and_work_ref_and_full_params() {
    let reg = Registry::builtin();
    let d = temp_dir("quad_route_a");
    let high = icosphere(1.0, 3);

    // 1. Non-default parameters parity vs direct `drivers::quad::run_route_a`
    let mut qp = fymesher_core::quad::QuadParams {
        mode: fymesher_core::quad::QuadMode::Quad,
        feature_angle: 25.0,
        relax_iters: 2,
        ..Default::default()
    };
    qp.refit.rounds = 2;
    qp.refit.samples = 5_000;
    let direct = fymesher_core::drivers::quad::run_route_a(&high, None, &[200, 100], &qp, &fymesher_core::quad::RouteA).unwrap();

    let mut rec = builtin_recipe("quad").unwrap();
    for expr in [
        "quad.budgets=[200,100]",
        "quad.mode=quad",
        "quad.feature_angle=25.0",
        "quad.relax_iters=2",
        "quad.refit.rounds=2",
        "quad.refit.samples=5000",
    ] {
        apply_set(&mut rec, expr).unwrap();
    }
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(high.clone(), Provenance::Synthetic);
    let out_dir = d.join("run1");
    execute(
        &plan,
        &mut asset,
        &reg,
        ExecOpts { out_dir: Some(&out_dir), write_run_json: true, ..ExecOpts::default() },
    )
    .unwrap();
    let Surface::Poly(lod0) = asset.surface() else { panic!("quad.route_a must leave Surface::Poly(lod0)") };
    assert_eq!(lod0.positions, direct.lods[0].positions);
    assert_eq!(lod0.faces, direct.lods[0].faces);
    assert!(out_dir.join("quad/work_v01.glb").is_file(), "default quad run must write work_v01.glb");
    assert!(out_dir.join("quad/lod0_quads_v01.obj").is_file());
    assert!(out_dir.join("quad/lod1_quads_v01.obj").is_file());
    assert!(out_dir.join("quad/quad_report.json").is_file());

    // 2. External `work_mesh` path (`quad --work` parity): uses given `work_v01.glb` and does NOT write `work_v01.glb`!
    let work_path = out_dir.join("quad/work_v01.glb");
    let mut rec_wm = builtin_recipe("quad").unwrap();
    apply_set(&mut rec_wm, "quad.budgets=[160]").unwrap();
    apply_set(&mut rec_wm, "quad.refit.rounds=1").unwrap();
    apply_set(&mut rec_wm, "quad.refit.samples=4000").unwrap();
    apply_set(&mut rec_wm, &format!("quad.work_mesh={}", work_path.to_string_lossy())).unwrap();
    let plan_wm = plan_recipe(&rec_wm, &reg).unwrap();
    let mut asset_wm = Asset::from_mesh(high.clone(), Provenance::Synthetic);
    let out_wm = d.join("run_wm");
    execute(
        &plan_wm,
        &mut asset_wm,
        &reg,
        ExecOpts { out_dir: Some(&out_wm), write_run_json: true, ..ExecOpts::default() },
    )
    .unwrap();
    assert!(
        !out_wm.join("quad/work_v01.glb").exists(),
        "quad.lod_dir must NOT write work_v01.glb when external work_mesh was supplied"
    );
    assert!(out_wm.join("quad/lod0_quads_v01.obj").is_file());

    // 3. `use_work_ref: true` with an earlier `"ref": "work"` step: consumes `ref:work`, skips `work_v01.glb`, and
    //    evicts `ref:work` right after `quad.route_a` finishes!
    let rec_ref = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "quad-work-ref",
            "steps": [
                {"do": "run", "id": "pin", "module": "topo.split_pinch", "ref": "work"},
                {"do": "run", "id": "q", "module": "quad.route_a",
                 "params": {"budgets": [160], "use_work_ref": true, "refit": {"rounds": 1, "samples": 4000}}},
                {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]
        }"#,
    )
    .unwrap();
    let plan_ref = plan_recipe(&rec_ref, &reg).unwrap();
    let mut asset_ref = Asset::from_mesh(high, Provenance::Synthetic);
    let out_ref = d.join("run_ref");
    let sum_ref = execute(
        &plan_ref,
        &mut asset_ref,
        &reg,
        ExecOpts { out_dir: Some(&out_ref), write_run_json: true, ..ExecOpts::default() },
    )
    .unwrap();
    assert!(sum_ref.steps[1].evicted.contains(&"ref:work".to_string()), "{:?}", sum_ref.steps[1].evicted);
    assert!(!out_ref.join("q/work_v01.glb").exists());
    assert!(out_ref.join("q/lod0_v01.glb").is_file());

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn l1b4_writers_glb_visibility_and_quad_lod_dir_enforce_ext_and_symlinks() {
    let reg = Registry::builtin();
    let d = temp_dir("writers_l1b4");
    let m = cube();
    let vis = fymesher_core::visibility::face_visibility(&m, &fymesher_core::visibility::VisParams::default()).unwrap();

    // 1. N6: `glb.visibility` selected by explicit id still refuses `.obj` / extensionless paths!
    let w_vis = reg
        .writer_for(
            std::path::Path::new("x.obj"),
            &fymesher_core::registry::Writable::Visibility(&m, &vis),
            Some("glb.visibility"),
        )
        .unwrap();
    let bad_ext = d.join("not_glb.obj");
    let e = w_vis
        .write(&bad_ext, &fymesher_core::registry::Writable::Visibility(&m, &vis))
        .unwrap_err();
    assert!(e.to_string().contains("requires a .glb path"), "{e}");

    let ok_glb = d.join("vis_ok.glb");
    w_vis
        .write(&ok_glb, &fymesher_core::registry::Writable::Visibility(&m, &vis))
        .unwrap();
    assert!(ok_glb.is_file());

    // S2: writing onto a directory names the target path cleanly
    let dir_glb = d.join("dir.glb");
    std::fs::create_dir_all(&dir_glb).unwrap();
    let e_dir = w_vis
        .write(&dir_glb, &fymesher_core::registry::Writable::Visibility(&m, &vis))
        .unwrap_err();
    assert!(e_dir.to_string().contains("cannot write") && e_dir.to_string().contains("dir.glb"), "{e_dir}");

    // 2. N6: `quad.lod_dir` refuses mesh/file extensions both at plan time and in `Writer::write`, and refuses an
    //    existing regular file as target directory!
    let mut rec_bad_ext = builtin_recipe("quad").unwrap();
    apply_set(&mut rec_bad_ext, "out.path=bad.obj").unwrap();
    let e_plan = plan_recipe(&rec_bad_ext, &reg).err().unwrap();
    assert!(e_plan.to_string().contains("directory"), "{e_plan}");

    let w_qlod = reg
        .writer_for(
            std::path::Path::new("q"),
            &fymesher_core::registry::Writable::Artefact(&fymesher_core::asset::Artefact::default()),
            Some("quad.lod_dir"),
        )
        .unwrap();
    let e_wext = w_qlod
        .write(
            &d.join("bad.glb"),
            &fymesher_core::registry::Writable::Artefact(&fymesher_core::asset::Artefact::default()),
        )
        .unwrap_err();
    assert!(e_wext.to_string().contains("directory"), "{e_wext}");

    let existing_file = d.join("a_regular_file");
    std::fs::write(&existing_file, b"hello").unwrap();
    let e_file = w_qlod
        .write(
            &existing_file,
            &fymesher_core::registry::Writable::Artefact(&fymesher_core::asset::Artefact::default()),
        )
        .unwrap_err();
    assert!(e_file.to_string().contains("is a file"), "{e_file}");

    // 3. S7: planted symlink inside `out_dir` is refused by `execute` and never followed to overwrite outside victim!
    #[cfg(unix)]
    {
        let victim = d.join("outside_victim.glb");
        std::fs::write(&victim, b"PROTECTED").unwrap();
        let out_sym = d.join("out_with_symlink");
        std::fs::create_dir_all(&out_sym).unwrap();
        std::os::unix::fs::symlink(&victim, out_sym.join("out.glb")).unwrap();

        let rec_clean = builtin_recipe("clean").unwrap();
        let plan_clean = plan_recipe(&rec_clean, &reg).unwrap();
        let mut a_clean = Asset::from_mesh(icosphere(1.0, 1), Provenance::Synthetic);
        let e_sym = execute(
            &plan_clean,
            &mut a_clean,
            &reg,
            ExecOpts { out_dir: Some(&out_sym), write_run_json: false, ..ExecOpts::default() },
        )
        .unwrap_err();
        assert!(e_sym.to_string().contains("symlink"), "{e_sym}");
        assert_eq!(std::fs::read(&victim).unwrap(), b"PROTECTED", "symlink target must remain untouched");
    }

    let _ = std::fs::remove_dir_all(&d);
}

/// REV-FYM-L1b4 MUST (mutant R04 survived): the input-dependent budget bound of `quad.route_a` runs right after the
/// load and BEFORE any other work, here before the external `work_mesh` file is read (the driver's own re-check comes
/// after it). A work mesh that cannot load must not be what the user sees for an out-of-range budget.
#[test]
fn rev_l1b4_quad_budget_bound_precedes_the_work_mesh_load() {
    let d = temp_dir("rev_l1b4_r04");
    let w = d.join("broken_work.obj");
    std::fs::write(&w, "this is not a mesh\n").unwrap();
    let e = run_module_json(
        "quad.route_a",
        cube(),
        json!({"budgets": [10_000_001], "work_mesh": w.to_string_lossy()}),
    )
    .unwrap_err();
    assert!(e.to_string().contains("above the maximum"), "budget bound first, work mesh not read: {e}");
    let _ = std::fs::remove_dir_all(&d);
}

/// REV-FYM-L1b4 MUST (mutant R07 survived): `quad.lod_dir` is a registry writer (callable without the executor's own
/// symlink pre-check), so it must itself refuse a target directory that is a symlink, writing nothing through it.
#[test]
fn rev_l1b4_quad_lod_dir_writer_refuses_a_symlinked_target_dir() {
    use fymesher_core::registry::Writable;
    let reg = Registry::builtin();
    let m = reg.get("quad.route_a").unwrap();
    let p = m.parse_params(&json!({"budgets": [300]})).unwrap();
    let mut a = Asset::from_mesh(icosphere(1.0, 3), Provenance::Synthetic);
    run_step(m, &mut a, &reg, &Inputs::default(), "q", &p, None).unwrap();
    let art = a.artefact("quad_lod_dir").expect("quad_lod_dir artefact");
    let d = temp_dir("rev_l1b4_r07");
    let elsewhere = d.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    let link = d.join("quad");
    std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
    let w = reg.writer_for(&link, &Writable::Artefact(art), Some("quad.lod_dir")).unwrap();
    let e = w.write(&link, &Writable::Artefact(art)).unwrap_err();
    assert!(e.to_string().contains("refusing to follow symlink"), "{e}");
    assert_eq!(std::fs::read_dir(&elsewhere).unwrap().count(), 0, "nothing written through the link");
    // the same artefact writes into a real directory
    w.write(&d.join("real"), &Writable::Artefact(art)).unwrap();
    assert!(d.join("real").join("quad_report.json").is_file());
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------------------------------------
// FYM-T32: R1 save collisions, R2 stale index-bearing artefacts, R6 static artefact / Poly / writer / control-id checks
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn t32_r1_plan_rejects_dir_writer_child_and_prefix_save_collisions() {
    let reg = Registry::builtin();

    // a19: quad.lod_dir save at `q` followed by a save at planned child `q/quad_report.json`
    // a20: save at `q/lod0_v01.glb` followed by quad.lod_dir save at `q` (reverse order)
    // plus non-child nested paths in both orders, `./` component normalisation, a21 file-prefix in both orders, and run.json/sub
    for (label, bad_rec) in [
        (
            "a19_dir_then_child",
            r#"{"recipe": 1, "id": "a19", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"},
                {"do": "save", "path": "q/quad_report.json", "what": "report:q"}
            ]}"#,
        ),
        (
            "a20_child_then_dir",
            r#"{"recipe": 1, "id": "a20", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "q/lod0_v01.glb", "what": "artefact:work"},
                {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]}"#,
        ),
        (
            "dir_then_nested_nonchild",
            r#"{"recipe": 1, "id": "d_nonchild_1", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"},
                {"do": "save", "path": "q/sub/extra.json", "what": "report:q"}
            ]}"#,
        ),
        (
            "nested_nonchild_then_dir",
            r#"{"recipe": 1, "id": "d_nonchild_2", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "q/sub/extra.json", "what": "report:q"},
                {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]}"#,
        ),
        (
            "dot_normalised_dir_child",
            r#"{"recipe": 1, "id": "d_norm", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "./q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"},
                {"do": "save", "path": "q/./quad_report.json", "what": "report:q"}
            ]}"#,
        ),
        (
            "a21_file_then_nested",
            r#"{"recipe": 1, "id": "a21_fwd", "steps": [
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "a.obj"},
                {"do": "save", "path": "a.obj/b.obj"}
            ]}"#,
        ),
        (
            "a21_nested_then_file",
            r#"{"recipe": 1, "id": "a21_rev", "steps": [
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "a.obj/b.obj"},
                {"do": "save", "path": "a.obj"}
            ]}"#,
        ),
        (
            "run_json_as_prefix_dir",
            r#"{"recipe": 1, "id": "rj_dir", "steps": [
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "run.json/out.obj"}
            ]}"#,
        ),
    ] {
        let rec = parse_recipe_str(bad_rec).unwrap();
        let err = match plan_recipe(&rec, &reg) {
            Ok(_) => panic!("{label}: plan_recipe must refuse colliding save paths"),
            Err(e) => e,
        };
        assert!(matches!(err, Error::Recipe(_)), "{label}: expected Error::Recipe, got {err}");
        assert!(!err.to_string().contains('\n'), "{label}: error must be one line: {err}");
    }

    // Sibling names that merely share a string prefix (`q` vs `q_report.json`) or share a parent folder (`sub/a.obj` vs `sub/b.obj`) stay allowed.
    for ok_rec in [
        r#"{"recipe": 1, "id": "ok_sibling_prefix", "steps": [
            {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
            {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"},
            {"do": "save", "path": "q_report.json", "what": "report:q"}
        ]}"#,
        r#"{"recipe": 1, "id": "ok_same_folder", "steps": [
            {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
            {"do": "save", "path": "sub/a.obj"},
            {"do": "save", "path": "sub/b.obj"}
        ]}"#,
    ] {
        let rec = parse_recipe_str(ok_rec).unwrap();
        assert!(plan_recipe(&rec, &reg).is_ok(), "non-colliding sibling saves must plan: {ok_rec}");
    }
}

#[test]
fn t32_r2_plan_rejects_stale_index_artefacts_and_allows_reports() {
    let reg = Registry::builtin();

    // Index-bearing artefacts (`field_features`, `field_singularities`) after an intervening surface transform are stale.
    for (art_name, transform_mod, t_id) in [
        ("field_features", r#""decimate.qem", "params": {"target_faces": 100}"#, "d"),
        ("field_singularities", r#""topo.split_pinch""#, "s"),
    ] {
        let src = format!(
            r#"{{"recipe": 1, "id": "stale_art", "steps": [
                {{"do": "run", "id": "f", "module": "field.cross"}},
                {{"do": "run", "id": "{t_id}", "module": {transform_mod}}},
                {{"do": "save", "path": "out.json", "what": "artefact:{art_name}"}}
            ]}}"#
        );
        let rec = parse_recipe_str(&src).unwrap();
        let err = match plan_recipe(&rec, &reg) {
            Ok(_) => panic!("stale artefact:{art_name} across {t_id} must be refused at plan time"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(matches!(err, Error::Recipe(_)), "expected Error::Recipe, got {err}");
        assert!(
            msg.contains(&format!("from step 'f' is stale: step '{t_id}' replaced the surface")),
            "expected features/field_dirs staleness wording family, got: {msg}"
        );
    }

    // Non-indexing artefacts (`field_report`), self-contained surfaces (`field_work`, `quad_lod_dir`), non-mutating
    // intervening steps, and re-produced index artefacts after a transform all remain allowed.
    for (label, ok_src) in [
        (
            "report_across_transform",
            r#"{"recipe": 1, "id": "ok_rep", "steps": [
                {"do": "run", "id": "f", "module": "field.cross"},
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "fr.json", "what": "artefact:field_report"}
            ]}"#,
        ),
        (
            "work_mesh_across_transform",
            r#"{"recipe": 1, "id": "ok_fw", "steps": [
                {"do": "run", "id": "f", "module": "field.cross", "params": {"predecimate": 200}},
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "fw.glb", "what": "artefact:field_work"}
            ]}"#,
        ),
        (
            "index_artefact_across_non_mutating_analysis",
            r#"{"recipe": 1, "id": "ok_vis", "steps": [
                {"do": "run", "id": "f", "module": "field.cross"},
                {"do": "run", "id": "v", "module": "analysis.visibility"},
                {"do": "save", "path": "ff.json", "what": "artefact:field_features"}
            ]}"#,
        ),
        (
            "reproduced_after_transform",
            r#"{"recipe": 1, "id": "ok_reprod", "steps": [
                {"do": "run", "id": "f1", "module": "field.cross"},
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "run", "id": "f2", "module": "field.cross"},
                {"do": "save", "path": "ff.json", "what": "artefact:field_features"}
            ]}"#,
        ),
    ] {
        let rec = parse_recipe_str(ok_src).unwrap();
        assert!(plan_recipe(&rec, &reg).is_ok(), "{label} must stay allowed");
    }
}

#[test]
fn t32_r6_plan_rejects_unknown_artefact_poly_writer_ext_mismatch_and_control_ids() {
    let reg = Registry::builtin();

    // 1. Unknown or unproduced artefact names are refused at plan time.
    for (label, src, needle) in [
        (
            "unknown_artefact_after_remesh",
            r#"{"recipe": 1, "id": "o80", "steps": [
                {"do": "run", "id": "r", "module": "remesh.tri"},
                {"do": "save", "path": "x.glb", "what": "artefact:no_such"}
            ]}"#,
            "no_such",
        ),
        (
            "field_work_without_predecimate",
            r#"{"recipe": 1, "id": "fw_nopre", "steps": [
                {"do": "run", "id": "f", "module": "field.cross"},
                {"do": "save", "path": "w.glb", "what": "artefact:field_work"}
            ]}"#,
            "field_work",
        ),
        (
            "quad_lod1_with_single_budget",
            r#"{"recipe": 1, "id": "lod1_oob", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "l1.glb", "what": "artefact:lod1"}
            ]}"#,
            "lod1",
        ),
    ] {
        let rec = parse_recipe_str(src).unwrap();
        let err = match plan_recipe(&rec, &reg) {
            Ok(_) => panic!("{label}: plan_recipe must reject unknown/unproduced artefact"),
            Err(e) => e,
        };
        assert!(err.to_string().contains(needle), "{label}: expected '{needle}' in '{err}'");
    }

    // 2. Poly surface / Poly artefact / artefact saved to incompatible writer: refused at plan time, naming compatible
    //    writers (never `(none registered)`).
    for (label, src, want_writer) in [
        (
            "a15_poly_surface_to_obj",
            r#"{"recipe": 1, "id": "a15", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "o.obj"}
            ]}"#,
            "quad.lod_dir",
        ),
        (
            "b04_poly_artefact_lod1_to_obj",
            r#"{"recipe": 1, "id": "b04_obj", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300, 100]}},
                {"do": "save", "path": "l1.obj", "what": "artefact:lod1"}
            ]}"#,
            "quad.lod_dir",
        ),
        (
            "b04_poly_artefact_lod0_to_glb",
            r#"{"recipe": 1, "id": "b04_glb", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300, 100]}},
                {"do": "save", "path": "l0.glb", "what": "artefact:lod0"}
            ]}"#,
            "quad.lod_dir",
        ),
        (
            "quad_lod_dir_artefact_to_obj_without_writer",
            r#"{"recipe": 1, "id": "qld_obj", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "q.obj", "what": "artefact:quad_lod_dir"}
            ]}"#,
            "quad.lod_dir",
        ),
        (
            "quad_lod_dir_artefact_with_obj_writer",
            r#"{"recipe": 1, "id": "qld_wobj", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "q.obj", "what": "artefact:quad_lod_dir", "writer": "obj"}
            ]}"#,
            "quad.lod_dir",
        ),
        (
            "json_artefact_to_obj",
            r#"{"recipe": 1, "id": "j_obj", "steps": [
                {"do": "run", "id": "f", "module": "field.cross"},
                {"do": "save", "path": "fr.obj", "what": "artefact:field_report"}
            ]}"#,
            ".json",
        ),
        (
            "work_tri_artefact_to_json",
            r#"{"recipe": 1, "id": "w_json", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "w.json", "what": "artefact:work"}
            ]}"#,
            ".obj",
        ),
    ] {
        let rec = parse_recipe_str(src).unwrap();
        let err = match plan_recipe(&rec, &reg) {
            Ok(_) => panic!("{label}: plan_recipe must reject incompatible writer"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(!msg.contains("none registered"), "{label}: must never say '(none registered)': {msg}");
        assert!(msg.contains(want_writer), "{label}: must name '{want_writer}' in '{msg}'");
    }

    // 3. Explicit writer / path extension mismatch (`writer: glb` on `.obj`, `writer: obj` on `.glb`, extensionless).
    for (label, src, needle) in [
        (
            "b06_writer_glb_on_obj",
            r#"{"recipe": 1, "id": "b06", "steps": [
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "o.obj", "writer": "glb"}
            ]}"#,
            "requires a .glb path",
        ),
        (
            "writer_obj_on_glb",
            r#"{"recipe": 1, "id": "w_obj_glb", "steps": [
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "o.glb", "writer": "obj"}
            ]}"#,
            "requires a .obj path",
        ),
        (
            "writer_glb_no_ext",
            r#"{"recipe": 1, "id": "w_glb_noext", "steps": [
                {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": 100}},
                {"do": "save", "path": "out_no_ext", "writer": "glb"}
            ]}"#,
            "requires a .glb path",
        ),
    ] {
        let rec = parse_recipe_str(src).unwrap();
        let err = match plan_recipe(&rec, &reg) {
            Ok(_) => panic!("{label}: plan_recipe must reject writer/extension mismatch"),
            Err(e) => e,
        };
        assert!(err.to_string().contains(needle), "{label}: expected '{needle}' in '{err}'");
    }

    // 4. NUL and control characters in recipe `id` and step `id`s (`f13`).
    assert!(
        parse_recipe_str(r#"{"recipe": 1, "id": "f\u0000x", "steps": [{"do": "run", "id": "m", "module": "metric.info"}]}"#)
            .is_err(),
        "parse_recipe_str must reject NUL in recipe id"
    );
    for bad_id in ["a\0b", "a\x07b", "a\nb", "a\rb", "a\tb", "a\x1bb", "a\x7fb"] {
        let mut r_rec = builtin_recipe("info").unwrap();
        r_rec.id = bad_id.to_string();
        let e = match plan_recipe(&r_rec, &reg) {
            Ok(_) => panic!("plan_recipe accepted control char in recipe.id: {bad_id:?}"),
            Err(e) => e,
        };
        assert!(!e.to_string().contains('\n') && !e.to_string().contains('\0'), "{e}");

        let mut r_step = builtin_recipe("info").unwrap();
        r_step.steps[0] = Step::Run {
            id: bad_id.to_string(),
            module: "metric.info".into(),
            params: Value::Null,
            inputs: std::collections::BTreeMap::new(),
            pin: None,
            when: None,
        };
        let e2 = match plan_recipe(&r_step, &reg) {
            Ok(_) => panic!("plan_recipe accepted control char in Step::Run.id: {bad_id:?}"),
            Err(e) => e,
        };
        assert!(!e2.to_string().contains('\n') && !e2.to_string().contains('\0'), "{e2}");

        let mut r_save = builtin_recipe("clean").unwrap();
        r_save.steps[1] = Step::Save {
            id: Some(bad_id.to_string()),
            path: "out.glb".into(),
            what: None,
            writer: None,
        };
        let e3 = match plan_recipe(&r_save, &reg) {
            Ok(_) => panic!("plan_recipe accepted control char in Step::Save.id: {bad_id:?}"),
            Err(e) => e,
        };
        assert!(!e3.to_string().contains('\n') && !e3.to_string().contains('\0'), "{e3}");
    }
}

#[test]
fn fym_q1_quad_route_a_as_is_high_ref_and_field_slot() {
    let reg = Registry::builtin();
    let m = reg.get("quad.route_a").unwrap();

    // Validation rejects invalid high_ref and conflicting options.
    for bad in [
        json!({"high_ref": "other"}),
        json!({"high_ref": "high", "use_work_ref": true}),
        json!({"use_field_slot": true, "use_work_ref": true}),
    ] {
        let e = m.parse_params(&bad).err().unwrap_or_else(|| panic!("accepted {bad}"));
        assert!(matches!(e, Error::Invalid(_)), "{bad}: {e}");
    }

    // Missing upstream CrossField fails statically at plan_recipe.
    let bad_rec = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "missing-field",
            "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": {"budgets": [160], "use_field_slot": true}}
            ]
        }"#,
    )
    .unwrap();
    assert!(plan_recipe(&bad_rec, &reg).is_err());

    // End-to-end chain: pin ref:high -> isotropic remesh -> field.cross -> quad.route_a (as_is + high_ref + field slot).
    let rec = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "q1-chained-quad",
            "budget": {"tris": 200},
            "steps": [
                {"do": "run", "id": "pin", "module": "topo.split_pinch", "ref": "high"},
                {"do": "run", "id": "iso", "module": "remesh.tri",
                 "params": {"target_faces": 1200, "iterations": 3, "features": "dihedral", "predecimate": 0, "budget_iterations": 1}},
                {"do": "run", "id": "fld", "module": "field.cross", "params": {"features": "dihedral"}},
                {"do": "run", "id": "q", "module": "quad.route_a",
                 "params": {"budgets": ["$budget.tris"], "work_mode": "as_is", "high_ref": "high", "use_field_slot": true,
                            "scale_ladder": [1.0], "refit": {"rounds": 1, "samples": 2000}}},
                {"do": "save", "id": "out", "path": "quad", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]
        }"#,
    )
    .unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let d = temp_dir("fym_q1_chain");
    let mut asset = Asset::from_mesh(icosphere(1.0, 3), Provenance::Synthetic);
    let sum = execute(
        &plan,
        &mut asset,
        &reg,
        ExecOpts { out_dir: Some(&d), write_run_json: true, ..ExecOpts::default() },
    )
    .unwrap();
    let pin_faces = sum.steps[0].report.as_ref().unwrap().faces_out;
    let iso_faces = sum.steps[1].report.as_ref().unwrap().faces_out;
    let q_rec = &sum.steps[3];
    let q_rep = q_rec.report.as_ref().unwrap();
    assert_eq!(q_rep.counts.get("work_faces").copied(), Some(iso_faces as i64), "as_is must keep isotropic work faces");
    assert_eq!(q_rep.detail["report"]["high_faces"].as_u64(), Some(pin_faces as u64), "high_ref must supply refit HIGH surface");
    assert!(q_rep.detail["report"]["field"].is_null(), "use_field_slot must reuse upstream CrossField instead of solving internally");
    assert!(q_rec.evicted.contains(&"ref:high".to_string()), "high_ref must be evicted: {:?}", q_rec.evicted);
    assert!(q_rep.warnings.is_empty(), "no fallback warning expected: {:?}", q_rep.warnings);
    assert!(d.join("quad/lod0_quads_v01.obj").is_file());
    let _ = std::fs::remove_dir_all(&d);
}
