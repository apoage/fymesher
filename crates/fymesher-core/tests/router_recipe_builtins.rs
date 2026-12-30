//! FYM-SOURCE29: public-API contracts of the builtin recipe table, `load_recipe` fallback, `apply_set` rejections and
//! the exact slot resolution of `plan_recipe` for `builtin:decimate-vis`. Complements (does not repeat)
//! `router_linear.rs::all_builtin_recipes_parse_and_plan_against_builtin_registry` (parse + plan + alias id).
//!
//! Every import below is `pub` (`router/mod.rs` re-exports; `asset` and `registry` are `pub mod` in `lib.rs`).

use std::collections::BTreeSet;

use fymesher_core::asset::{AnalysisKind, LoadOpts, Provenance, Scope, Weld};
use fymesher_core::registry::Registry;
use fymesher_core::router::{
    apply_set, builtin_recipe, builtin_recipes, load_recipe, plan_recipe, PlannedStep, ResolvedBinding,
};
use fymesher_core::Error;

/// The (canonical name, alias) pairs present in `BUILTINS` today (recipe.rs:339-401). The alias field is
/// documented as optional, so this pins the CURRENT table only; it is not a rule that every name needs an alias.
const ALIASED: [(&str, &str); 10] = [
    ("decimate-vis", "decimate_vis"),
    ("features-voting", "features_voting"),
    ("field-predec", "field_predec"),
    ("game-multipart", "game_multipart"),
    ("guide-check", "guide_check"),
    ("mirror-asym", "mirror_asym"),
    ("quad-all", "quad_all"),
    ("remesh-budget", "remesh_budget"),
    ("remesh-quad", "remesh_quad"),
    ("remesh-quad-dominant", "remesh_quad_dominant"),
];

#[test]
fn builtin_table_has_the_current_names_aliases_and_is_sorted_and_collision_free() {
    let all = builtin_recipes();
    assert_eq!(all.len(), 21, "21 BUILTINS entries today");
    let names: Vec<&str> = all.iter().map(|b| b.name).collect();
    for w in names.windows(2) {
        assert!(w[0] < w[1], "builtin_recipes() is documented sorted by canonical name: {} !< {}", w[0], w[1]);
    }
    let aliased: Vec<(&str, &str)> = all.iter().filter_map(|b| b.alias.map(|a| (b.name, a))).collect();
    assert_eq!(aliased, ALIASED.to_vec());
    let mut keys = BTreeSet::new();
    for b in all {
        assert!(keys.insert(b.name), "duplicate lookup key {}", b.name);
        if let Some(a) = b.alias {
            assert!(keys.insert(a), "duplicate lookup key {a}");
        }
    }
    assert_eq!(keys.len(), 31, "21 canonical names + 10 aliases");
}

#[test]
fn builtin_lookup_is_exact_and_unknown_names_are_recipe_errors() {
    for bad in ["", "Clean", "clean ", "decimate_VIS", "no-such", "decimate-vis-"] {
        let e = builtin_recipe(bad).err().unwrap_or_else(|| panic!("'{bad}' must not resolve"));
        assert!(matches!(e, Error::Recipe(_)), "'{bad}': {e}");
        assert!(format!("{e}").contains("unknown builtin recipe"), "'{bad}': {e}");
    }
    // both spellings resolve to the same canonical id
    assert_eq!(builtin_recipe("decimate-vis").unwrap().id, "decimate-vis");
    assert_eq!(builtin_recipe("decimate_vis").unwrap().id, "decimate-vis");
}

#[test]
fn load_recipe_builtin_prefix_empty_unknown_and_path_fallback() {
    assert_eq!(load_recipe("builtin:clean").unwrap().id, "clean");
    assert_eq!(load_recipe("builtin:remesh_quad").unwrap().id, "remesh-quad");
    let e = load_recipe("builtin:").err().unwrap();
    assert!(matches!(e, Error::Recipe(_)), "{e}");
    assert!(format!("{e}").contains("empty builtin recipe name"), "{e}");
    let e = load_recipe("builtin:nope").err().unwrap();
    assert!(matches!(e, Error::Recipe(_)), "{e}");
    assert!(format!("{e}").contains("unknown builtin recipe 'nope'"), "{e}");
    // The prefix is case-sensitive and a bare builtin name is NOT a builtin: both fall back to a file path, so the
    // error is a file error, never the "unknown builtin recipe" wording.
    for spec in ["Builtin:clean", "clean", "no/such/dir/recipe_s29.json"] {
        let e = load_recipe(spec).err().unwrap_or_else(|| panic!("'{spec}' must not load"));
        assert!(!format!("{e}").contains("unknown builtin recipe"), "'{spec}' took the builtin path: {e}");
    }
    // a real file path loads through the same entry point
    let dir = std::env::temp_dir().join(format!("fym_s29_recipe_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("r.json");
    std::fs::write(
        &p,
        r#"{"recipe":1,"id":"s29-file","steps":[{"do":"run","id":"info","module":"metric.info"}]}"#,
    )
    .unwrap();
    let r = load_recipe(p.to_str().unwrap()).unwrap();
    assert_eq!(r.id, "s29-file");
    assert_eq!(r.effective_load(), LoadOpts { weld: Weld::Exact, provenance: Provenance::Unknown });
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn apply_set_rejects_malformed_unknown_and_invalid_overrides_without_mutating_load_or_budget() {
    let mut r = builtin_recipe("clean").unwrap(); // load raw, no budget, run step "clean", save step id "out"
    let load0 = r.effective_load();
    assert_eq!(load0.weld, Weld::Raw);
    // malformed `<step>.<field>=<value>` shapes -> Error::Invalid
    for expr in ["clean", "clean=1", "=1", ".k=1", "clean.=1", "clean.a..b=1"] {
        let e = apply_set(&mut r, expr).err().unwrap_or_else(|| panic!("'{expr}' must be rejected"));
        assert!(matches!(e, Error::Invalid(_)), "'{expr}': {e}");
    }
    // unknown step -> Error::Recipe naming the step and the recipe
    let e = apply_set(&mut r, "nope.k=1").err().unwrap();
    assert!(matches!(e, Error::Recipe(_)), "{e}");
    assert!(format!("{e}").contains("unknown step 'nope'") && format!("{e}").contains("'clean'"), "{e}");
    // `save.<field>` only addresses a Save step WITHOUT an id (recipe.rs:511); builtin:clean's save is id "out", so
    // the generic `save` target is an unknown step there. (Docs: "save.* on the first Step::Save" - see notes.)
    let e = apply_set(&mut r, "save.path=x.glb").err().unwrap();
    assert!(matches!(e, Error::Recipe(_)), "{e}");
    // save field validation on the id'd step
    let e = apply_set(&mut r, "out.bogus=1").err().unwrap();
    assert!(matches!(e, Error::Invalid(_)) && format!("{e}").contains("unknown save field"), "{e}");
    for expr in ["out.path=5", "out.what=5", "out.writer=true"] {
        let e = apply_set(&mut r, expr).err().unwrap_or_else(|| panic!("'{expr}' must be rejected"));
        assert!(matches!(e, Error::Invalid(_)), "'{expr}': {e}");
    }
    // a scalar parameter cannot be indexed further
    apply_set(&mut r, "clean.k1=3").unwrap();
    let e = apply_set(&mut r, "clean.k1.x=2").err().unwrap();
    assert!(matches!(e, Error::Invalid(_)), "{e}");
    // budget / load: unknown field, wrong type, bad JSON -> Error::Invalid and the recipe is left untouched
    for expr in [
        "budget.bogus=1",
        "budget.tris=\"many\"",
        "load.bogus=1",
        r#"load.weld={"mode":"nope"}"#,
        "load.provenance=not_a_provenance",
        "load.weld={\"mode\":",
    ] {
        let e = apply_set(&mut r, expr).err().unwrap_or_else(|| panic!("'{expr}' must be rejected"));
        assert!(matches!(e, Error::Invalid(_)), "'{expr}': {e}");
    }
    assert!(r.budget.is_none(), "failed budget overrides must not create a budget");
    assert_eq!(r.effective_load(), load0, "failed load overrides must not change the load options");
    // valid overrides: provenance changes, the weld mode is kept; budget is created on demand
    apply_set(&mut r, "load.provenance=generated").unwrap();
    assert_eq!(r.effective_load(), LoadOpts { weld: Weld::Raw, provenance: Provenance::Generated });
    apply_set(&mut r, "budget.tris=77").unwrap();
    assert_eq!(r.budget.as_ref().unwrap().tris, Some(77));
}

#[test]
fn decimate_vis_plan_binds_the_vis_slot_to_the_vis_step_exactly() {
    let reg = Registry::builtin();
    let r = builtin_recipe("decimate-vis").unwrap();
    assert_eq!(r.effective_load().weld, Weld::Exact);
    let plan = plan_recipe(&r, &reg).unwrap();
    assert_eq!(plan.id, "decimate-vis");
    assert_eq!(plan.budget.as_ref().and_then(|b| b.tris), Some(50000));
    assert_eq!(plan.steps.len(), 3, "vis, decimate, out");
    let PlannedStep::Run(vis) = &plan.steps[0] else { panic!("step 0 must be a run step") };
    assert_eq!(vis.id, "vis");
    assert_eq!(vis.module.info().id, "analysis.visibility");
    assert!(vis.provides.contains(&AnalysisKind::Visibility));
    let PlannedStep::Run(dec) = &plan.steps[1] else { panic!("step 1 must be a run step") };
    assert_eq!(dec.id, "decimate");
    assert_eq!(dec.module.info().id, "decimate.qem_vis");
    let slot = dec.bindings.iter().find(|b| b.slot == "vis").expect("decimate.qem_vis has a `vis` slot");
    assert_eq!(slot.kind, AnalysisKind::Visibility);
    assert!(slot.required);
    assert!(matches!(slot.scope, Scope::Main));
    assert_eq!(
        slot.source,
        ResolvedBinding::Step { producer_step: 0, producer_id: "vis".into(), kind: AnalysisKind::Visibility }
    );
    // the optional `creases` slot is declared optional (decimate_vis.rs:210)
    let creases = dec.bindings.iter().find(|b| b.slot == "creases").expect("`creases` slot");
    assert!(!creases.required);
    assert!(matches!(plan.steps[2], PlannedStep::Save(_)));
}
