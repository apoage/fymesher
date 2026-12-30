//! REV-FYM-L1b3: tests that kill the mutants the lane's suite let survive (liveness of base analyses, metric
//! reference / candidate order after a transform, the `decimate.qem` full-params path).

use fymesher_core::asset::{Analysis, AnalysisKind, Asset, Provenance};
use fymesher_core::decimate::DecimateParams;
use fymesher_core::module::{
    parse_typed, run_step, Connectivity, Cost, Determinism, InputSlot, Inputs, Licence, Module, ModuleInfo, ModuleKind,
    ParamDoc, Params, ProblemClass, Report, RunCtx, SlotScope,
};
use fymesher_core::primitives::icosphere;
use fymesher_core::registry::Registry;
use fymesher_core::router::{execute, parse_recipe_str, plan_recipe, ExecOpts};
use fymesher_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

struct MainBvh;
static MAIN_BVH_INFO: ModuleInfo = ModuleInfo {
    id: "test.rev_main_bvh",
    version: 1,
    kind: ModuleKind::Analysis,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "test: reads the base Bvh of the main surface",
    catalogue: &[],
    bytes_per_tri: 0.0,
};
impl Module for MainBvh {
    fn info(&self) -> &'static ModuleInfo {
        &MAIN_BVH_INFO
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<Empty>(MAIN_BVH_INFO.id, v)
    }
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot { name: "bvh", kind: AnalysisKind::Bvh, scope: SlotScope::Main, required: true }]
    }
    fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        match cx.inputs.require("bvh")? {
            Analysis::Bvh(_) => Ok(Report::default()),
            _ => Err(Error::Recipe("expected Bvh".into())),
        }
    }
}
static M_MAIN_BVH: MainBvh = MainBvh;

/// M4: a base analysis used by two steps stays cached between them (no recompute) and is evicted after the second.
#[test]
fn rev_base_analysis_survives_until_its_last_consumer() {
    let reg = Registry::builtin().try_with(&[&M_MAIN_BVH]).unwrap();
    let rec = parse_recipe_str(
        r#"{"recipe":1,"id":"b","steps":[
            {"do":"run","id":"a","module":"test.rev_main_bvh"},
            {"do":"run","id":"i","module":"metric.info"},
            {"do":"run","id":"b","module":"test.rev_main_bvh"}]}"#,
    )
    .unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(icosphere(1.0, 2), Provenance::Synthetic);
    let s = execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap();
    assert!(s.steps[0].evicted.is_empty(), "Bvh evicted before its second consumer: {:?}", s.steps[0].evicted);
    assert!(s.steps[0].cache_heap_bytes > 0, "Bvh must stay cached after step a");
    assert_eq!(s.steps[2].evicted, vec!["Bvh@base".to_string()]);
}

/// Post-transform metric without --candidate: reference = the loaded `source`, candidate = the current surface.
#[test]
fn rev_metric_after_transform_compares_source_to_current() {
    let reg = Registry::builtin();
    let rec = parse_recipe_str(
        r#"{"recipe":1,"id":"q","steps":[
            {"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":40}},
            {"do":"run","id":"q","module":"metric.quality"}]}"#,
    )
    .unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(icosphere(1.0, 2), Provenance::Synthetic);
    let s = execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap();
    let rep = s.steps[1].report.as_ref().unwrap();
    assert_eq!((rep.faces_in, rep.faces_out), (320, 40), "reference must be the source, candidate the decimated");
}

/// `decimate.qem` with non-default extra fields goes through `decimate_params`: every field must reach the driver.
#[test]
fn rev_decimate_qem_full_params_path_passes_every_field() {
    let reg = Registry::builtin();
    let m = reg.get("decimate.qem").unwrap();
    let pj = json!({"target_faces": 60, "crease_deg": 5.0, "crease_weight": 10.0, "min_edge": 1e-12,
                    "max_normal_turn_deg": 170.0, "min_angle_deg": 0.5});
    let p = m.parse_params(&pj).unwrap();
    let mut a = Asset::from_mesh(icosphere(1.0, 2), Provenance::Synthetic);
    run_step(m, &mut a, &reg, &Inputs::default(), "d", &p, None).unwrap();
    let want = fymesher_core::drivers::decimate::decimate_params(
        icosphere(1.0, 2),
        true,
        &DecimateParams {
            target_faces: 60,
            crease_deg: 5.0,
            crease_weight: 10.0,
            min_edge: 1e-12,
            max_normal_turn_deg: 170.0,
            min_angle_deg: 0.5,
            // FYM-FIX319: the module bounds a closed input's volume
            volume_floor: Some(fymesher_core::decimate::RECOVERY_MIN_VOLUME_RATIO),
            ..Default::default()
        },
        0,
    );
    assert_eq!(a.tri().unwrap(), &want.mesh);
}
