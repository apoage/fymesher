//! The linear recipe router (ROUTER_v02 1.3, 2.1; FYM-L1b-3): recipes as JSON data (`recipe`), static validation and
//! input slot bindings (`bind`), reference-surface + analysis-cache static liveness eviction (`live`), and whole-asset
//! linear execution (`exec`). Conditional `when`, `choose` branching and per-region `regions` routing land in lane L9.

#![warn(missing_docs)]

pub mod bind;
pub mod exec;
pub mod live;
pub mod notes;
pub mod recipe;

pub use bind::{
    plan_recipe, PlannedRecipe, PlannedRun, PlannedSave, PlannedStep, ResolvedBinding, SaveTarget, SlotBinding,
};
pub use exec::{execute, run_recipe_on_files, run_recipe_on_files_prepass, ExecOpts, PrepassFn, RunSummary};
pub use live::LivenessPlan;
pub use recipe::{
    apply_set, builtin_recipe, builtin_recipes, check_json_depth, load_recipe, load_recipe_file, parse_recipe_str,
    Branch, Budget, BuiltinRecipe, PostDecimate, Recipe, ScreenSpec, SolverRef, Step, MAX_JSON_DEPTH, MAX_RECIPE_BYTES,
    RECIPE_VERSION,
};
