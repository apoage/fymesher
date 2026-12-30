//! The module interface (ROUTER_v02 1.2, FYM-L1b-1): one `Module` trait with a `kind` and default-`Unsupported`
//! methods per kind. A new paper = one file under `modules/` + one registry line. Frozen interface.
//!
//! `run_step` and `parse_typed` are the two helpers every executor / module shares: `run_step` runs ONE whole-asset
//! step (input check, `RunCtx`, error context, keying + caching of provided values); `parse_typed` is the typed
//! params parse with canonical JSON. The linear executor (bindings, refs, liveness) lands in L1b-3.

#![warn(missing_docs)]

use std::any::Any;
use std::collections::BTreeMap;
use std::time::Instant;

use crate::{
    asset::{canonical_json, Analysis, AnalysisKey, AnalysisKind, Asset, Fnv, Scope, Surface},
    regions::{ClaimPayload, Estimate, Patch, RegionScope, Regions},
    registry::Registry,
    Error, Result,
};

/// What a module does; decides which trait methods it must implement (the others keep the `Unsupported` default).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ModuleKind {
    /// Whole asset, read-only: hands values to `RunCtx::provide` (`run`).
    Analysis,
    /// Whole asset: replaces or edits the main surface (`run`).
    Transform,
    /// Whole asset: provides a segmentation proposal (`Analysis::Labels`) (`run`).
    Segment,
    /// Per region: `claim`, `estimate`, `run_region`.
    Solver,
    /// Per region, takes what no solver claimed: `estimate`, `run_region`.
    Fallback,
    /// Joins the region patches by `SeamVertexId` into one surface (`stitch`).
    Stitch,
    /// Whole asset: regularises the stitched surface (`run`).
    Regulariser,
    /// Compares a candidate with a reference, no `&mut Asset` (`evaluate`).
    Metric,
}

/// Problem classes = the benchmark labels (5.2), aligned with FYM-B0 `models.json` names (serde strings).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProblemClass {
    // geometry
    /// geometry: planar hard-surface parts
    PlanarHardSurface,
    /// geometry: surfaces of revolution and round parts
    RevolutionRound,
    /// geometry: extrusions
    Extrusion,
    /// geometry: CAD parts with sharp features
    CadSharpFeatures,
    /// geometry: organic shapes
    Organic,
    /// geometry: thin shells
    ThinShell,
    /// geometry: assemblies of mixed parts
    MixedAssembly,
    // condition (a module may declare one: e.g. a shell extractor's class is DoubleShellGenerated)
    /// condition: generated double shells (a shell extractor's class)
    DoubleShellGenerated,
    /// condition: raw triangle soup
    RawSoup,
    /// condition: scanned meshes
    Scan,
    /// general-purpose (clean, QEM, voxel fallback): judged on the full set
    Any,
}

/// 1.6: which input connectivity a module relies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Connectivity {
    /// Reads only the surface geometry; input connectivity may be arbitrary.
    SurfaceOnly,
    /// Relies on local neighbourhoods (edge adjacency) of the input.
    Neighbourhood,
    /// Relies on, and keeps, the input connectivity.
    Preserving,
}

/// External = a separate process/model; licence text in `catalogue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Licence {
    /// MIT / Apache-2.0 compatible, linked in.
    Permissive,
    /// GPL-3.0, linked in.
    Gpl3,
    /// A separate process / model; its licence text is in `catalogue`.
    External,
}

/// M7: determinism class decides what the registry tests compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Determinism {
    /// 1 vs N threads byte-equal
    Exact,
    /// equal for equal seed + same thread count
    Seeded,
    /// no equality claim (named so it does not shadow `Option::None` under a glob import)
    Nondeterministic,
}

/// M7: cost class decides where the module may run in tests and benches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Cost {
    /// cargo test, all fixtures
    Light,
    /// cargo test: 2 smallest fixtures; bench under orch-res heavy
    Heavy,
    /// never in cargo test; bench under `orch-res run gpu --`
    Gpu,
}

/// A module's static description: identity, kind, classes, contract declarations (connectivity, licence,
/// determinism, cost, timeout) and the listing text. One `static` per module; `Module::info` returns it.
#[derive(Debug, serde::Serialize)]
pub struct ModuleInfo {
    /// "decimate.qem", "template.cylinder"
    pub id: &'static str,
    /// bump when output bytes change on purpose (in every cache key)
    pub version: u32,
    /// what the module does; decides which trait methods it implements
    pub kind: ModuleKind,
    /// multi-label (S7); [Any] for general stages
    pub classes: &'static [ProblemClass],
    /// which input connectivity the module relies on (1.6)
    pub connectivity: Connectivity,
    /// licence class (External = a separate process / model)
    pub licence: Licence,
    /// what the registry tests compare (M7)
    pub determinism: Determinism,
    /// where the module may run in tests and benches (M7)
    pub cost: Cost,
    /// None = no limit; executor enforces (cooperative / kill for external)
    pub timeout_s: Option<u32>,
    /// external models: "<file name>@sha256:<hex>"; hashed into cache keys
    pub weights: Option<&'static str>,
    /// one-line description for the module listing
    pub summary: &'static str,
    /// docs/CATALOGUE.json ids, e.g. ["S01", "S13"] (7)
    pub catalogue: &'static [&'static str],
    /// declared peak state per input triangle (1.4)
    pub bytes_per_tri: f64,
}

/// Documentation of one parameter (the module listing and `--explain`).
#[derive(Debug, serde::Serialize)]
pub struct ParamDoc {
    /// the JSON field name
    pub name: &'static str,
    /// the Rust type as text, e.g. "f64"
    pub ty: &'static str,
    /// the default as text
    pub default: &'static str,
    /// one-line description, ranges included
    pub doc: &'static str,
}

/// Parsed params: the typed struct (downcast by the module) + its canonical JSON (sorted keys, defaults filled).
pub struct Params {
    /// the module's own params struct; read it with `get::<T>()`
    pub typed: Box<dyn Any + Send + Sync>,
    /// canonical JSON (sorted keys, defaults filled); hashed into the cache key
    pub canonical: serde_json::Value,
}

impl Params {
    /// The typed struct; `Err(Invalid)` if it is not a `T` (a module handed another module's params).
    pub fn get<T: Any>(&self) -> Result<&T> {
        self.typed
            .downcast_ref::<T>()
            .ok_or_else(|| Error::Invalid(format!("params are not a {}", std::any::type_name::<T>())))
    }
    /// FNV of the canonical JSON (the `AnalysisKey.params` hash).
    pub fn hash(&self) -> crate::asset::Hash64 {
        Fnv::new().json(&self.canonical).finish()
    }
}

/// Typed parse shared by all modules: `null` = defaults (`{}`); `T` should carry `deny_unknown_fields` and serde
/// defaults; the canonical JSON is `T` serialised back (defaults filled) with sorted keys. Errors name the module and
/// serde's message names the field.
pub fn parse_typed<T>(id: &str, v: &serde_json::Value) -> Result<Params>
where
    T: serde::de::DeserializeOwned + serde::Serialize + Send + Sync + 'static,
{
    let v = if v.is_null() { serde_json::json!({}) } else { v.clone() };
    let t: T = serde_json::from_value(v).map_err(|e| Error::Invalid(format!("{id}: params: {e}")))?;
    let canonical = canonical_json(&serde_json::to_value(&t).map_err(|e| Error::Invalid(format!("{id}: params: {e}")))?);
    Ok(Params { typed: Box::new(t), canonical })
}

/// An input the module reads (M3). The recipe binds `name` to a step id; default = latest earlier provider of `kind`.
#[derive(Clone, Debug)]
pub struct InputSlot {
    /// the slot name the recipe binds and the module reads (`Inputs::get`)
    pub name: &'static str,
    /// the analysis kind the slot accepts
    pub kind: AnalysisKind,
    /// which surface the value must describe
    pub scope: SlotScope,
    /// a required slot without a producer is `Err(Recipe)`; an optional one is simply absent
    pub required: bool,
}

/// The surface an input slot reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotScope {
    /// the current main surface
    Main,
    /// e.g. "cleaned": the module reads that reference surface
    Ref(&'static str),
}

/// Resolved inputs handed to the module: slot name -> value (+ the key, for provenance).
#[derive(Clone, Default)]
pub struct Inputs {
    pub(crate) map: BTreeMap<&'static str, (AnalysisKey, Analysis)>,
}

impl Inputs {
    /// The value bound to a slot; `None` if the slot is not bound (an optional slot without a producer).
    pub fn get(&self, slot: &str) -> Option<&Analysis> {
        self.map.get(slot).map(|(_, v)| v)
    }
    /// `Err(Recipe)` naming the slot if it is not bound.
    pub fn require(&self, slot: &str) -> Result<&Analysis> {
        self.get(slot).ok_or_else(|| Error::Recipe(format!("input '{slot}' is not bound")))
    }
    /// The key a slot was bound to (provenance).
    pub fn key(&self, slot: &str) -> Option<&AnalysisKey> {
        self.map.get(slot).map(|(k, _)| k)
    }
    /// Executor / harness: bind a slot.
    pub fn bind(&mut self, slot: &'static str, key: AnalysisKey, v: Analysis) {
        self.map.insert(slot, (key, v));
    }
}

fn timeout(deadline: Option<Instant>, budget_s: u64) -> Result<()> {
    match deadline {
        Some(d) if Instant::now() >= d => Err(Error::Timeout { seconds: budget_s }),
        _ => Ok(()),
    }
}

/// Context for whole-asset modules. Built by the executor (`run_step`); modules in other crates receive one but
/// cannot construct it.
pub struct RunCtx<'a> {
    /// the asset; transforms replace / edit its main surface: use `replace_surface` / `tri_mut`; assigning
    /// `*cx.asset` is detected (epoch) and its provided values are dropped
    pub asset: &'a mut Asset,
    /// the registry (loaders / writers for external tools)
    pub reg: &'a Registry,
    /// the resolved input slots
    pub inputs: &'a Inputs,
    /// the recipe step id
    pub step: &'a str,
    /// cooperative deadline: call `check_deadline`
    pub deadline: Option<Instant>,
    pub(crate) allowed: Vec<AnalysisKind>,
    /// (kind, value, the surface gen at the `provide` call): only values provided on the gen the step leaves are
    /// cached as current (a value provided before a surface change describes the OLD surface)
    pub(crate) provided: Vec<(AnalysisKind, Analysis, (u64, u64))>,
    /// the time budget the deadline was set from (whole seconds, rounded up, at least 1), reported by
    /// `Error::Timeout`
    pub(crate) budget_s: u64,
}

/// Context for per-region work: the asset is SHARED (`&Asset`, Asset: Sync), so regions can run in parallel later.
pub struct RegionCtx<'a> {
    /// the asset, shared (read-only)
    pub asset: &'a Asset,
    /// the router state the region belongs to
    pub regions: &'a Regions,
    /// the region the module works on (faces, margin, claim payload, seam mode)
    pub scope: &'a RegionScope,
    /// the registry
    pub reg: &'a Registry,
    /// the resolved input slots
    pub inputs: &'a Inputs,
    /// the recipe step id
    pub step: &'a str,
    /// cooperative deadline: call `check_deadline`
    pub deadline: Option<Instant>,
}

impl RunCtx<'_> {
    /// `Err(Timeout)` once the deadline has passed.
    pub fn check_deadline(&self) -> Result<()> {
        timeout(self.deadline, self.budget_s)
    }
    /// Buffer a produced analysis; the executor keys it (producer, version, params, inputs, step id) and caches it
    /// after `run` returns. `Err(Recipe)` if `kind` is not in the module's `provides()` (`allowed`, set by the
    /// executor) or the value is of another kind. The value must describe the main surface AS IT IS at this call:
    /// the surface gen is recorded here, and a value provided before the module replaces / edits the surface is not
    /// cached as current (see `StepOut::provided`).
    ///
    /// Rule: provide only values computed from the main surface as it is at this call: never one computed before a
    /// change, from `cx.inputs`, or from a ref surface. The check sees only the asset's (epoch, gen) at this call,
    /// not where the value came from, so such a value is cached and served as describing the new main surface
    /// (pinned by the `rv_*` tests in `framework_modules.rs`, incl. `rv_computed_before_change_is_served`).
    pub fn provide(&mut self, kind: AnalysisKind, v: Analysis) -> Result<()> {
        if !self.allowed.contains(&kind) {
            return Err(Error::Recipe(format!(
                "step {}: provided {kind:?}, which is not in the module's provides() {:?}",
                self.step, self.allowed
            )));
        }
        if v.kind() != kind {
            return Err(Error::Recipe(format!("step {}: provided a {:?} value as {kind:?}", self.step, v.kind())));
        }
        if self.provided.iter().any(|(k, _, _)| *k == kind) {
            return Err(Error::Recipe(format!("step {}: provided {kind:?} more than once in one step", self.step)));
        }
        let on = self.asset.validity();
        self.provided.push((kind, v, on));
        Ok(())
    }
}

impl RegionCtx<'_> {
    /// `Err(Timeout)` once the deadline has passed, with `seconds: 0`: a `RegionCtx` carries the deadline, not the
    /// budget it was set from (the region executor, L9, knows the budget and reports it in its context).
    pub fn check_deadline(&self) -> Result<()> {
        timeout(self.deadline, 0)
    }
}

/// A solver's claim on ONE region (S1: region-granular; a solver never splits a region).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Claim {
    /// the claimed region's id
    pub region: u32,
    /// 0..1; THRESHOLD ONLY (min_confidence), never used for ranking
    pub confidence: f64,
    /// e.g. {"axis_residual_d": 4e-4}
    pub evidence: BTreeMap<String, f64>,
    /// solver-specific fitted data, handed back in `RegionScope.claim` for `estimate` / `run_region`
    pub payload: ClaimPayload,
}

/// The module interface: one trait for every kind; `ModuleInfo.kind` decides which methods a module implements, the
/// others keep their default (`Err(Unsupported)`, or an abstaining `claim`). A new paper = one file under
/// `modules/` + one registry line.
pub trait Module: Send + Sync {
    /// The module's static description (always the same `&'static`).
    fn info(&self) -> &'static ModuleInfo;
    /// One entry per parameter (listing, `--explain`).
    fn params_doc(&self) -> &'static [ParamDoc];
    /// The default params as JSON (parses to the defaults).
    fn default_params(&self) -> serde_json::Value;
    /// Typed parse (deny_unknown_fields, ranges checked). Errors name the module and the field.
    fn parse_params(&self, v: &serde_json::Value) -> Result<Params>;
    /// The analyses the module reads (M3); default: none.
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![]
    }
    /// The kinds the module hands to `RunCtx::provide`; anything else is `Err(Recipe)`. Default: none.
    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![]
    }

    /// Analysis / Transform / Regulariser / Segment: whole asset. Analyses hand values to `cx.provide`;
    /// transforms call `cx.asset.replace_surface` / `tri_mut`.
    fn run(&self, _cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        Err(unsupported(self.info().id, "run"))
    }

    /// Solver: the applicability test per region (Addendum 2). Default: abstain.
    fn claim(&self, _cx: &RegionCtx<'_>, _p: &Params) -> Result<Option<Claim>> {
        Ok(None)
    }
    /// Solver / Fallback: error-vs-tris curve + per-curve count demands for this region (M2, S5).
    fn estimate(&self, _cx: &RegionCtx<'_>, _p: &Params) -> Result<Estimate> {
        Err(unsupported(self.info().id, "estimate"))
    }
    /// Solver / Fallback: produce the region's patch at the allocated budget, reproducing every boundary curve's
    /// polyline exactly (seam_map covers all of them) (M1).
    fn run_region(&self, _cx: &RegionCtx<'_>, _p: &Params, _tris: usize) -> Result<(Patch, Report)> {
        Err(unsupported(self.info().id, "run_region"))
    }
    /// Stitch: join patches by SeamVertexId into one surface (2.5). Never welds by position.
    fn stitch(&self, _regions: &Regions, _patches: &[(u32, Patch)], _p: &Params) -> Result<(Surface, Report)> {
        Err(unsupported(self.info().id, "stitch"))
    }
    /// Metric (S2): no &mut Asset. `design` = the clean design for design-truth items (5.4).
    fn evaluate(&self, _reference: &Asset, _candidate: &Asset, _design: Option<&Asset>, _p: &Params) -> Result<Report> {
        Err(unsupported(self.info().id, "evaluate"))
    }
}

/// `Error::Unsupported("<id>: <what>")`.
pub fn unsupported(id: &str, what: &str) -> Error {
    Error::Unsupported(format!("{id}: {what}"))
}

/// What a module run reports: counts, quality numbers, warnings and its own stats struct (`detail`). Feeds the trace,
/// `--explain` and `run.json`.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Report {
    /// the module id (filled in by `run_step`)
    pub module: String,
    /// the module version (filled in by `run_step`)
    pub version: u32,
    /// excluded from identity comparisons
    pub seconds: f64,
    /// excluded too
    pub peak_rss_mb: Option<f64>,
    /// faces of the input surface
    pub faces_in: usize,
    /// faces of the output surface
    pub faces_out: usize,
    /// vertices of the output surface
    pub verts_out: usize,
    /// named integer counts
    pub counts: BTreeMap<String, i64>,
    /// named quality numbers
    pub quality: BTreeMap<String, f64>,
    /// human-readable warnings
    pub warnings: Vec<String>,
    /// the existing stats struct verbatim (CleanReport, ...)
    pub detail: serde_json::Value,
}

fn strip_volatile_detail(v: &mut serde_json::Value) {
    const VOLATILE: &[&str] = &[
        "seconds",
        "peak_rss_mb",
        "seconds_total",
        "seconds_constraints",
        "seconds_assemble",
        "seconds_factor",
        "seconds_solve",
        "seconds_smooth",
        "seconds_position",
        "seconds_extract",
        "seconds_field",
        "seconds_work",
        "seconds_features",
        "seconds_predecimate",
        "load_seconds",
        "solve_seconds",
        // FYM-GM3 skin.self_shell
        "seconds_layers",
        "seconds_visibility",
        "timing",
    ];
    fn mask(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(m) => {
                for x in m.values_mut() {
                    mask(x);
                }
            }
            serde_json::Value::Array(a) => {
                for x in a {
                    mask(x);
                }
            }
            other => *other = serde_json::Value::Null,
        }
    }
    match v {
        serde_json::Value::Object(m) => {
            for (k, x) in m.iter_mut() {
                if VOLATILE.contains(&k.as_str()) {
                    mask(x);
                } else {
                    strip_volatile_detail(x);
                }
            }
        }
        serde_json::Value::Array(a) => {
            for x in a {
                strip_volatile_detail(x);
            }
        }
        _ => {}
    }
}

impl Report {
    /// Canonical identity bytes: the report as sorted-key JSON with `seconds` and `peak_rss_mb` (including nested
    /// timing / RSS fields inside `detail`, such as `CleanReport.seconds` or `DecimateStats.seconds`) cleared (1.4).
    pub fn identity_json(&self) -> String {
        let mut r = self.clone();
        r.seconds = 0.0;
        r.peak_rss_mb = None;
        strip_volatile_detail(&mut r.detail);
        serde_json::to_value(&r).map(|v| canonical_json(&v).to_string()).unwrap_or_default()
    }
}

/// What `run_step` returns: the module's report (module id, version and wall seconds filled in) and the keys of the
/// provided analyses.
#[derive(Clone, Debug)]
pub struct StepOut {
    /// the module's report
    pub report: Report,
    /// One key per `provide` call, in call order. A value provided on the surface the step left is cached under its
    /// key (`Scope::Main`) and served by `Asset::analysis`. A value provided BEFORE the module replaced / edited the
    /// surface describes the old surface: its key is returned but the value is not cached (`analysis()` gives
    /// `Err(Recipe)`).
    pub provided: Vec<AnalysisKey>,
}

/// Run ONE whole-asset step (`Module::run`), the inner call of the executor (L1b-3):
/// 1. every REQUIRED `inputs()` slot must be bound in `inputs` with a value of the slot's kind (`Err(Recipe)`);
///    a bound optional slot must have the right kind too;
/// 2. `run` gets a `RunCtx` whose `provide` only accepts the module's `provides()` kinds;
/// 3. every error is wrapped in `Error::Module{module, step, region: None}` (context, M7);
/// 4. provided values are keyed (`AnalysisKey{kind, producer = id, version, params = Params::hash, inputs = FNV of
///    the bound keys in slot order, step}`); a value is cached on `Scope::Main` at the surface gen after the run
///    only if it was provided on that gen (a value provided before a surface change is never cached as current).
///
/// `deadline` is cooperative: the module calls `check_deadline`. `Error::Timeout.seconds` = the seconds between the
/// call and the deadline, rounded up, at least 1 (a fired deadline never reads "0 s").
///
/// Surface mutation on error (N2, D4 P3): `run_step` performs no copy-on-entry rollback (cloning a 31M-triangle mesh
/// before every step would violate the +3 % RSS budget). If a module calls `replace_surface` / `tri_mut` and then
/// returns `Err`, nothing is cached and the asset surface remains as the step left it; the executor (`router::exec`)
/// detects the changed `Asset::validity`, reports that the asset is partly changed, and aborts the run immediately.
pub fn run_step(
    m: &dyn Module,
    asset: &mut Asset,
    reg: &Registry,
    inputs: &Inputs,
    step: &str,
    p: &Params,
    deadline: Option<Instant>,
) -> Result<StepOut> {
    let info = m.info();
    let wrap = |e: Error| Error::Module { module: info.id.to_string(), step: Some(step.to_string()), region: None, source: Box::new(e) };
    let slots = m.inputs(p);
    for s in &slots {
        match inputs.get(s.name) {
            Some(v) if v.kind() != s.kind => {
                return Err(wrap(Error::Recipe(format!(
                    "input '{}' wants {:?}, it is bound to a {:?} value",
                    s.name,
                    s.kind,
                    v.kind()
                ))))
            }
            None if s.required => {
                return Err(wrap(Error::Recipe(format!("input '{}' ({:?}) has no producer", s.name, s.kind))))
            }
            _ => {}
        }
    }
    let start = Instant::now();
    let budget_s = deadline.map_or(0, |d| {
        let b = d.saturating_duration_since(start);
        (b.as_secs() + u64::from(b.subsec_nanos() > 0)).max(1)
    });
    let mut cx = RunCtx { asset: &mut *asset, reg, inputs, step, deadline, allowed: m.provides(p), provided: Vec::new(), budget_s };
    let mut report = m.run(&mut cx, p).map_err(wrap)?;
    let provided = std::mem::take(&mut cx.provided);
    report.module = info.id.to_string();
    report.version = info.version;
    report.seconds = start.elapsed().as_secs_f64();

    let mut ih = Fnv::new();
    for s in &slots {
        match inputs.key(s.name) {
            Some(k) => ih.str(s.name).json(k),
            None => ih.str(s.name).word(0),
        };
    }
    let (params, inputs_hash, now) = (p.hash(), ih.finish(), asset.validity());
    let gen = now.1;
    let mut keys = Vec::with_capacity(provided.len());
    for (kind, v, on) in provided {
        let key = AnalysisKey { kind, producer: info.id, version: info.version, params, inputs: inputs_hash, step: Some(step.to_string()) };
        // a value provided before the module replaced / edited the surface describes the OLD surface: never cache it
        // as current (M1)
        if on == now {
            asset.cache().insert(Scope::Main, key.clone(), v, gen);
        }
        keys.push(key);
    }
    Ok(StepOut { report, provided: keys })
}
