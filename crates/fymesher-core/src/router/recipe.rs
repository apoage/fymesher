//! Recipe JSON schema, size/depth-bounded parser, `--set` parameter overrides, and embedded builtin recipes
//! (ROUTER_v02 2.1, FYM-L1b-3).

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{LoadOpts, Provenance, Weld};
use crate::{Error, Result};

/// Supported recipe format version (`"recipe": 1`).
pub const RECIPE_VERSION: u32 = 1;

/// Maximum byte size of a recipe JSON file (1 MiB), checked before reading into memory.
pub const MAX_RECIPE_BYTES: u64 = 1_048_576;

/// Maximum JSON container (`{` / `[`) nesting depth accepted for recipes and `--set` values.
pub const MAX_JSON_DEPTH: usize = 64;

fn tol_102() -> f64 {
    1.02
}

/// Top-level pipeline recipe (`"recipe": 1`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    /// Schema format version (`1`).
    pub recipe: u32,
    /// Stable recipe identifier (e.g. `"clean"`, `"decimate"`).
    pub id: String,
    /// One-line human summary for `fymesher recipes`.
    #[serde(default)]
    pub doc: String,
    /// Optional triangle / LOD / screen-error budget (`"$budget.tris"` references).
    #[serde(default)]
    pub budget: Option<Budget>,
    /// Input load and weld semantics; defaults to `{ weld: exact, provenance: unknown }`.
    #[serde(default)]
    pub load: Option<LoadOpts>,
    /// Ordered pipeline steps.
    pub steps: Vec<Step>,
}

impl Recipe {
    /// Effective [`LoadOpts`] (`Weld::Exact`, `Provenance::Unknown` when omitted).
    pub fn effective_load(&self) -> LoadOpts {
        self.load.clone().unwrap_or(LoadOpts { weld: Weld::Exact, provenance: Provenance::Unknown })
    }
}

/// Pipeline triangle / LOD / screen-space budget specification (ROUTER_v02 2.1).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// Single-output triangle budget (`"$budget.tris"`).
    #[serde(default)]
    pub tris: Option<usize>,
    /// Multi-LOD triangle budgets.
    #[serde(default)]
    pub lods: Option<Vec<usize>>,
    /// Screen-space error target.
    #[serde(default)]
    pub screen: Option<ScreenSpec>,
    /// Allowed budget overshoot factor (`output <= tolerance * tris`, default `1.02`).
    #[serde(default = "tol_102")]
    pub tolerance: f64,
}

impl Default for Budget {
    fn default() -> Self {
        Budget { tris: None, lods: None, screen: None, tolerance: tol_102() }
    }
}

/// Screen-space error specification for [`Budget`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenSpec {
    /// Viewport height in pixels.
    pub height_px: u32,
    /// Vertical field-of-view in degrees.
    pub fov_deg: f64,
    /// Viewing distance in mesh units.
    pub distance: f64,
    /// Maximum screen-space geometric error in pixels.
    pub max_error_px: f64,
}

/// One recipe step (ROUTER_v02 2.1). Linear `run` and `save` execute in FYM-L1b-3; `when`, `regions`, and `choose`
/// belong to lane L9 and are rejected with a clear `Error::Recipe` during static planning.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "do", rename_all = "snake_case")]
pub enum Step {
    /// Run one registered module (`Module::run` or `Module::evaluate`).
    Run {
        /// Unique step identifier (referenced by bindings, `--set`, and `run.json`).
        id: String,
        /// Registered module id (e.g. `"clean.t210"`).
        module: String,
        /// Module parameters JSON (`null` / `{}` = module defaults).
        #[serde(default)]
        params: Value,
        /// Explicit input slot bindings: `slot_name -> producer_step_id` (M3).
        #[serde(default)]
        inputs: BTreeMap<String, String>,
        /// Optional reference-surface name pinned after this step runs (M4).
        #[serde(rename = "ref", default)]
        pin: Option<String>,
        /// Optional execution condition (lane L9).
        #[serde(default)]
        when: Option<String>,
    },
    /// Per-region routing step (lane L9).
    Regions {
        /// Unique step identifier.
        id: String,
        /// Segmentation module id.
        segment: String,
        /// Candidate region solvers.
        solvers: Vec<SolverRef>,
        /// Region fallback module.
        fallback: SolverRef,
        /// Seam stitcher module id.
        stitch: String,
        /// Explicit input slot bindings.
        #[serde(default)]
        inputs: BTreeMap<String, String>,
        /// Post-stitch decimation mode.
        #[serde(default)]
        post_decimate: PostDecimate,
        /// Optional execution condition (lane L9).
        #[serde(default)]
        when: Option<String>,
    },
    /// First-matching conditional branch step (lane L9).
    Choose {
        /// Unique step identifier.
        id: String,
        /// Ordered conditional branches.
        branches: Vec<Branch>,
    },
    /// Save an output file inside the run's output directory.
    Save {
        /// Optional step identifier for `--set <id>.path=...` overrides.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Relative path under the output directory.
        path: String,
        /// What to write: `"surface"` (default), `"report"`, `"scores"`, `"visibility_glb"`, `"features"`, or
        /// `"artefact:<name>"`.
        #[serde(default)]
        what: Option<String>,
        /// Explicit writer id (e.g. for directory writers); `None` selects by file extension.
        #[serde(default)]
        writer: Option<String>,
    },
}

/// Solver or fallback reference inside [`Step::Regions`] (lane L9).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverRef {
    /// Registered solver / fallback module id.
    pub module: String,
    /// Module parameters JSON.
    #[serde(default)]
    pub params: Value,
    /// Minimum claim confidence threshold (`0..=1`).
    #[serde(default)]
    pub min_confidence: Option<f64>,
    /// Explicit input slot bindings.
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
}

/// Conditional branch inside [`Step::Choose`] (lane L9).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    /// Branch condition (`None` on the final default branch).
    #[serde(default)]
    pub when: Option<String>,
    /// Steps executed when the branch is selected.
    pub steps: Vec<Step>,
}

/// Post-stitch decimation policy for [`Step::Regions`] (lane L9).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostDecimate {
    /// No post-stitch whole-asset decimation.
    #[default]
    Off,
    /// Lock vertices of solved template regions during post-decimation.
    LockSolved,
}

/// Scan raw JSON bytes before `serde_json` parsing and reject container (`{` / `[`) nesting deeper than `max_depth`.
pub fn check_json_depth(bytes: &[u8], max_depth: usize) -> Result<()> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for &b in bytes {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > max_depth {
                    return Err(Error::Recipe(format!(
                        "recipe JSON nesting depth exceeds the maximum {max_depth}"
                    )));
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    Ok(())
}

/// Reject NUL and any Unicode control character (`\0`, `\n`, `\r`, `\t`, `\x1b`, `\x7f`, ...) in a recipe or step
/// identifier, escaping control characters so the error stays on one clean line.
pub(crate) fn reject_control_id(what: &str, id: &str) -> Result<()> {
    if id.chars().any(char::is_control) {
        return Err(Error::Recipe(format!(
            "{what} '{}' must not contain NUL or control characters",
            id.escape_debug()
        )));
    }
    Ok(())
}

/// Parse and validate a recipe JSON string (size, non-empty, nesting depth, format version `1`, non-empty `id` free of
/// NUL / control characters).
pub fn parse_recipe_str(text: &str) -> Result<Recipe> {
    if text.len() as u64 > MAX_RECIPE_BYTES {
        return Err(Error::Recipe(format!(
            "recipe is {} bytes, above the {} byte limit",
            text.len(),
            MAX_RECIPE_BYTES
        )));
    }
    if text.trim().is_empty() {
        return Err(Error::Recipe("recipe is empty".into()));
    }
    check_json_depth(text.as_bytes(), MAX_JSON_DEPTH)?;
    let r: Recipe = serde_json::from_str(text).map_err(|e| Error::Recipe(format!("invalid recipe JSON: {e}")))?;
    if r.recipe != RECIPE_VERSION {
        return Err(Error::Recipe(format!(
            "unsupported recipe format version {} (expected {RECIPE_VERSION})",
            r.recipe
        )));
    }
    if r.id.trim().is_empty() {
        return Err(Error::Recipe("recipe id must not be empty".into()));
    }
    reject_control_id("recipe id", &r.id)?;
    for (idx, st) in r.steps.iter().enumerate() {
        match st {
            Step::Run { id, .. } | Step::Regions { id, .. } | Step::Choose { id, .. } => {
                reject_control_id(&format!("step {idx}: step id"), id)?;
            }
            Step::Save { id: Some(id), .. } => {
                reject_control_id(&format!("step {idx}: save step id"), id)?;
            }
            Step::Save { id: None, .. } => {}
        }
    }
    Ok(r)
}

/// Load a recipe JSON file from disk, enforcing regular-file status, [`MAX_RECIPE_BYTES`] before allocating, and
/// [`MAX_JSON_DEPTH`] before `serde_json` recursion.
pub fn load_recipe_file(path: &Path) -> Result<Recipe> {
    crate::io::check_regular_file("recipe", path)?;
    let f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Error::Invalid(format!("recipe '{}' not found", path.display())));
        }
        Err(e) => return Err(Error::Invalid(format!("cannot read recipe '{}': {e}", path.display()))),
    };
    let meta = f
        .metadata()
        .map_err(|e| Error::Invalid(format!("cannot read recipe '{}': {e}", path.display())))?;
    if meta.len() > MAX_RECIPE_BYTES {
        return Err(Error::Recipe(format!(
            "recipe '{}' is {} bytes, above the {} byte limit",
            path.display(),
            meta.len(),
            MAX_RECIPE_BYTES
        )));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_RECIPE_BYTES as usize));
    f.take(MAX_RECIPE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| Error::Invalid(format!("cannot read recipe '{}': {e}", path.display())))?;
    if buf.len() as u64 > MAX_RECIPE_BYTES {
        return Err(Error::Recipe(format!(
            "recipe '{}' exceeds the {} byte limit",
            path.display(),
            MAX_RECIPE_BYTES
        )));
    }
    let text = String::from_utf8(buf)
        .map_err(|e| Error::Recipe(format!("recipe '{}' is not valid UTF-8: {e}", path.display())))?;
    parse_recipe_str(&text)
}

/// Metadata + embedded JSON source of one builtin recipe (`builtin:<name>`).
#[derive(Clone, Copy, Debug)]
pub struct BuiltinRecipe {
    /// Canonical builtin name (`"clean"`, `"decimate"`, ...), used as `builtin:<name>`.
    pub name: &'static str,
    /// Optional underscore alias (e.g. `"mirror_asym"` for `"mirror-asym"`).
    pub alias: Option<&'static str>,
    /// Embedded JSON source (`crates/fymesher-core/recipes/*.json`).
    pub json: &'static str,
}

const BUILTINS: &[BuiltinRecipe] = &[
    BuiltinRecipe { name: "clean", alias: None, json: include_str!("../../recipes/clean.json") },
    BuiltinRecipe { name: "decimate", alias: None, json: include_str!("../../recipes/decimate.json") },
    BuiltinRecipe {
        name: "decimate-vis",
        alias: Some("decimate_vis"),
        json: include_str!("../../recipes/decimate_vis.json"),
    },
    BuiltinRecipe { name: "dist", alias: None, json: include_str!("../../recipes/dist.json") },
    BuiltinRecipe { name: "features", alias: None, json: include_str!("../../recipes/features.json") },
    BuiltinRecipe {
        name: "features-voting",
        alias: Some("features_voting"),
        json: include_str!("../../recipes/features_voting.json"),
    },
    BuiltinRecipe { name: "field", alias: None, json: include_str!("../../recipes/field.json") },
    BuiltinRecipe {
        name: "field-predec",
        alias: Some("field_predec"),
        json: include_str!("../../recipes/field_predec.json"),
    },
    BuiltinRecipe {
        name: "game-multipart",
        alias: Some("game_multipart"),
        json: include_str!("../../recipes/game_multipart.json"),
    },
    BuiltinRecipe {
        name: "guide-check",
        alias: Some("guide_check"),
        json: include_str!("../../recipes/guide_check.json"),
    },
    BuiltinRecipe { name: "info", alias: None, json: include_str!("../../recipes/info.json") },
    BuiltinRecipe {
        name: "mirror-asym",
        alias: Some("mirror_asym"),
        json: include_str!("../../recipes/mirror_asym.json"),
    },
    BuiltinRecipe { name: "quad", alias: None, json: include_str!("../../recipes/quad.json") },
    BuiltinRecipe {
        name: "quad-all",
        alias: Some("quad_all"),
        json: include_str!("../../recipes/quad_all.json"),
    },
    BuiltinRecipe { name: "remesh", alias: None, json: include_str!("../../recipes/remesh.json") },
    BuiltinRecipe {
        name: "remesh-budget",
        alias: Some("remesh_budget"),
        json: include_str!("../../recipes/remesh_budget.json"),
    },
    BuiltinRecipe {
        name: "remesh-quad",
        alias: Some("remesh_quad"),
        json: include_str!("../../recipes/remesh_quad.json"),
    },
    BuiltinRecipe {
        name: "remesh-quad-dominant",
        alias: Some("remesh_quad_dominant"),
        json: include_str!("../../recipes/remesh_quad_dominant.json"),
    },
    BuiltinRecipe { name: "score", alias: None, json: include_str!("../../recipes/score.json") },
    BuiltinRecipe { name: "visibility", alias: None, json: include_str!("../../recipes/visibility.json") },
    BuiltinRecipe { name: "work", alias: None, json: include_str!("../../recipes/work.json") },
];

/// Every embedded builtin recipe, sorted by canonical name.
pub fn builtin_recipes() -> &'static [BuiltinRecipe] {
    BUILTINS
}

/// Look up and parse `builtin:<name>` (without the `"builtin:"` prefix).
pub fn builtin_recipe(name: &str) -> Result<Recipe> {
    let b = BUILTINS
        .iter()
        .find(|b| b.name == name || b.alias == Some(name))
        .ok_or_else(|| Error::Recipe(format!("unknown builtin recipe '{name}'; see `fymesher recipes`")))?;
    parse_recipe_str(b.json)
}

/// Resolve either `"builtin:<name>"` or a filesystem recipe path.
pub fn load_recipe(spec: &str) -> Result<Recipe> {
    if let Some(name) = spec.strip_prefix("builtin:") {
        if name.is_empty() {
            return Err(Error::Recipe("empty builtin recipe name after 'builtin:'; see `fymesher recipes`".into()));
        }
        builtin_recipe(name)
    } else {
        load_recipe_file(Path::new(spec))
    }
}

fn parse_override_value(expr: &str, rhs: &str) -> Result<Value> {
    if rhs.len() as u64 > MAX_RECIPE_BYTES {
        return Err(Error::Invalid(format!("--set: value exceeds {MAX_RECIPE_BYTES} bytes")));
    }
    check_json_depth(rhs.as_bytes(), MAX_JSON_DEPTH)?;
    let trimmed = rhs.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') || trimmed.starts_with('"') {
        return serde_json::from_str(trimmed)
            .map_err(|e| Error::Invalid(format!("--set '{expr}': invalid JSON value: {e}")));
    }
    Ok(serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(rhs.to_string())))
}

fn set_dotted(root: &mut Value, path: &str, val: Value) -> Result<()> {
    let parts: Vec<&str> = path.split('.').collect();
    if parts.is_empty() || parts.iter().any(|p| p.is_empty()) {
        return Err(Error::Invalid(format!("invalid field path '{path}'")));
    }
    if root.is_null() {
        *root = json!({});
    }
    let mut cur = root;
    for seg in &parts[..parts.len() - 1] {
        let obj = cur
            .as_object_mut()
            .ok_or_else(|| Error::Invalid(format!("cannot index field '{seg}' on non-object parameter")))?;
        let next = obj.entry((*seg).to_string()).or_insert_with(|| json!({}));
        if next.is_null() {
            *next = json!({});
        }
        cur = next;
    }
    let last = parts[parts.len() - 1];
    let obj = cur
        .as_object_mut()
        .ok_or_else(|| Error::Invalid(format!("cannot set field '{last}' on non-object parameter")))?;
    obj.insert(last.to_string(), val);
    Ok(())
}

/// Apply one `--set <target>.<field>=<json-or-string>` override to a [`Recipe`].
///
/// Supported targets:
/// - `<step_id>.<param_path>` on a `Step::Run` (nested dotted paths supported, e.g. `work.fair_params.fold_deg=20`);
/// - `<save_id>.path|what|writer` on a `Step::Save` whose `id` equals the target; the target `save` also
///   matches a `Step::Save` that has no `id`. Steps are scanned in order and the FIRST matching step wins, so an
///   earlier step (Run or Save) whose id is literally `save` takes precedence over an anonymous Save;
/// - `budget.<field>` (e.g. `budget.tris=100000`);
/// - `load.<field>` (e.g. `load.provenance=generated`, `load.weld={"mode":"tol","tol":1e-5}`).
pub fn apply_set(recipe: &mut Recipe, expr: &str) -> Result<()> {
    let Some((lhs, rhs)) = expr.split_once('=') else {
        return Err(Error::Invalid(format!("--set '{expr}': expected <step>.<field>=<value>")));
    };
    let Some((target, field)) = lhs.trim().split_once('.') else {
        return Err(Error::Invalid(format!("--set '{expr}': expected <step>.<field>=<value>")));
    };
    if target.is_empty() || field.is_empty() {
        return Err(Error::Invalid(format!("--set '{expr}': expected <step>.<field>=<value>")));
    }
    let val = parse_override_value(expr, rhs)?;
    if target == "budget" {
        let mut b_val = serde_json::to_value(recipe.budget.clone().unwrap_or_default())
            .map_err(|e| Error::Invalid(format!("--set '{expr}': {e}")))?;
        set_dotted(&mut b_val, field, val)?;
        let b: Budget =
            serde_json::from_value(b_val).map_err(|e| Error::Invalid(format!("--set '{expr}': budget: {e}")))?;
        recipe.budget = Some(b);
        return Ok(());
    }
    if target == "load" {
        let mut l_val = serde_json::to_value(recipe.effective_load())
            .map_err(|e| Error::Invalid(format!("--set '{expr}': {e}")))?;
        set_dotted(&mut l_val, field, val)?;
        let l: LoadOpts =
            serde_json::from_value(l_val).map_err(|e| Error::Invalid(format!("--set '{expr}': load: {e}")))?;
        recipe.load = Some(l);
        return Ok(());
    }
    for step in &mut recipe.steps {
        match step {
            Step::Run { id, params, .. } if id == target => {
                return set_dotted(params, field, val);
            }
            Step::Save { id, path, what, writer }
                if id.as_deref() == Some(target) || (target == "save" && id.is_none()) =>
            {
                let as_opt_str = |v: Value, f: &str| -> Result<Option<String>> {
                    match v {
                        Value::Null => Ok(None),
                        Value::String(s) => Ok(Some(s)),
                        other => Err(Error::Invalid(format!(
                            "--set '{expr}': save.{f} expects a string or null, got {other}"
                        ))),
                    }
                };
                match field {
                    "path" => match val {
                        Value::String(s) => *path = s,
                        other => {
                            return Err(Error::Invalid(format!(
                                "--set '{expr}': save.path expects a string, got {other}"
                            )))
                        }
                    },
                    "what" => *what = as_opt_str(val, "what")?,
                    "writer" => *writer = as_opt_str(val, "writer")?,
                    other => {
                        return Err(Error::Invalid(format!(
                            "--set '{expr}': unknown save field '{other}' (expected path, what, or writer)"
                        )))
                    }
                }
                return Ok(());
            }
            _ => {}
        }
    }
    Err(Error::Recipe(format!("--set '{expr}': unknown step '{target}' in recipe '{}'", recipe.id)))
}
