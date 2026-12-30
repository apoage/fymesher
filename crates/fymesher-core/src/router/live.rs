//! Static liveness analysis and eviction schedule for produced analyses, base analyses, and reference surfaces
//! (ROUTER_v02 1.3 M4, FYM-L1b-3).
//!
//! Computes for every produced `(step_idx, AnalysisKind)`, every base `(Scope, AnalysisKind)` slot, `"source"`, and
//! every `"ref": "<name>"` pin the index of its LAST consumer step. Right after that step runs, the executor evicts
//! the cache entry (`Cache::evict`) or drops the ref (`Asset::drop_ref`) and logs it in `StepRecord.evicted`.
//! `"source"` is pinned at load ONLY when a step reads `Scope::Ref("source")` or a `Metric` step runs without an
//! external candidate after a surface-replacing transform, so single-mesh transforms (`clean.t210`, `decimate.qem`,
//! `decimate.work`, `topo.split_pinch`) take sole ownership of the loaded `TriMesh` without cloning.

#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};

use crate::asset::{AnalysisKind, RefName, Scope};
use crate::module::ModuleKind;
use crate::router::bind::{PlannedRecipe, PlannedStep, ResolvedBinding, SaveTarget};

/// Per-step eviction actions computed statically from a [`PlannedRecipe`].
#[derive(Clone, Debug)]
pub struct LivenessPlan {
    /// True only when `"source"` must be pinned on `Asset` before step `0`.
    pub pin_source_at_load: bool,
    /// Evictions to run right after each step `0..steps.len()`.
    pub after_step: Vec<StepEvictions>,
    /// For each step `k`, the set of `(Scope, AnalysisKind)` base analyses still needed by any step `> k`.
    pub live_base_after: Vec<BTreeSet<(Scope, AnalysisKind)>>,
}

/// Items whose last consumer is step `k` and which must be released right after step `k` completes.
#[derive(Clone, Debug, Default)]
pub struct StepEvictions {
    /// Produced analyses `(producer_step_idx, AnalysisKind)` to evict from `Scope::Main`.
    pub produced: Vec<(usize, AnalysisKind)>,
    /// Statically bound base analyses `(Scope, AnalysisKind)` to evict.
    pub base: Vec<(Scope, AnalysisKind)>,
    /// Reference surfaces (`"source"` or step `"ref"` names) to release via `Asset::drop_ref`.
    pub refs: Vec<RefName>,
}

impl LivenessPlan {
    /// Compute the static liveness and eviction schedule for `plan`.
    ///
    /// `has_external_candidate` is true when `ExecOpts.candidate` supplies a separate candidate `Asset` to `Metric`
    /// steps (so `Metric` steps compare `&asset` as reference against `candidate`, and do not need `"source"` pinned
    /// separately).
    pub fn compute(plan: &PlannedRecipe, has_external_candidate: bool) -> LivenessPlan {
        let n = plan.steps.len();
        let mut after_step = vec![StepEvictions::default(); n];

        // 1. Produced analyses: default last_use is the producer step itself unless consumed by a later Run or Save.
        let mut produced_last: BTreeMap<(usize, AnalysisKind), usize> = BTreeMap::new();
        for (idx, st) in plan.steps.iter().enumerate() {
            if let PlannedStep::Run(pr) = st {
                for &kind in &pr.provides {
                    produced_last.insert((idx, kind), idx);
                }
            }
        }
        for (idx, st) in plan.steps.iter().enumerate() {
            match st {
                PlannedStep::Run(pr) => {
                    for b in &pr.bindings {
                        if let ResolvedBinding::Step { producer_step, kind, .. } = &b.source {
                            let entry = produced_last.entry((*producer_step, *kind)).or_insert(*producer_step);
                            *entry = (*entry).max(idx);
                        }
                    }
                }
                PlannedStep::Save(ps) => match ps.target {
                    SaveTarget::Scores { producer_step } | SaveTarget::VisibilityGlb { producer_step } => {
                        let entry =
                            produced_last.entry((producer_step, AnalysisKind::Visibility)).or_insert(producer_step);
                        *entry = (*entry).max(idx);
                    }
                    SaveTarget::Features { producer_step } => {
                        let entry =
                            produced_last.entry((producer_step, AnalysisKind::Features)).or_insert(producer_step);
                        *entry = (*entry).max(idx);
                    }
                    SaveTarget::FieldDirs { producer_step } => {
                        let entry =
                            produced_last.entry((producer_step, AnalysisKind::CrossField)).or_insert(producer_step);
                        *entry = (*entry).max(idx);
                    }
                    SaveTarget::Surface | SaveTarget::Report { .. } | SaveTarget::Artefact { .. } => {}
                },
            }
        }
        for ((p_idx, kind), last_idx) in produced_last {
            after_step[last_idx].produced.push((p_idx, kind));
        }

        // 2. Base analyses bound via M3 rule 3: track last consumer per surface interval (Main resets on transform;
        //    Ref resets on re-pin).
        let mut base_uses: Vec<Vec<(Scope, AnalysisKind)>> = vec![Vec::new(); n];
        for (idx, st) in plan.steps.iter().enumerate() {
            if let PlannedStep::Run(pr) = st {
                for b in &pr.bindings {
                    if let ResolvedBinding::Base { scope, kind } = &b.source {
                        base_uses[idx].push((scope.clone(), *kind));
                    }
                }
            }
        }
        for (idx, uses) in base_uses.iter().enumerate() {
            for item in uses {
                // Is `item` used again at some step `later > idx` before `item.0` is invalidated?
                let mut used_later = false;
                for later in (idx + 1)..n {
                    if scope_invalidated_at(&plan.steps[later], &item.0) {
                        break;
                    }
                    if base_uses[later].contains(item) {
                        used_later = true;
                        break;
                    }
                }
                if !used_later && !after_step[idx].base.contains(item) {
                    after_step[idx].base.push(item.clone());
                }
            }
        }

        let mut live_base_after = vec![BTreeSet::new(); n];
        for (idx, slot) in live_base_after.iter_mut().enumerate() {
            for (scope, kind) in base_uses.iter().flatten() {
                let mut needed = false;
                for later in (idx + 1)..n {
                    if scope_invalidated_at(&plan.steps[later], scope) {
                        break;
                    }
                    if base_uses[later].iter().any(|(s, k)| s == scope && k == kind) {
                        needed = true;
                        break;
                    }
                }
                if needed {
                    slot.insert((scope.clone(), *kind));
                }
            }
        }

        // 3. "source" reference surface: pinned ONLY if read by `Scope::Ref("source")` or by a post-transform Metric
        //    step when no external candidate Asset was supplied.
        let source_ref = RefName("source".to_string());
        let source_scope = Scope::Ref(source_ref.clone());
        let mut last_source_use: Option<usize> = None;
        let mut seen_transform = false;
        for (idx, st) in plan.steps.iter().enumerate() {
            if let PlannedStep::Run(pr) = st {
                if pr.bindings.iter().any(|b| b.scope == source_scope) {
                    last_source_use = Some(idx);
                }
                if pr.module.info().kind == ModuleKind::Metric && !has_external_candidate && seen_transform {
                    last_source_use = Some(idx);
                }
                if pr.mutates_surface {
                    seen_transform = true;
                }
            }
        }
        let pin_source_at_load = last_source_use.is_some();
        if let Some(last_idx) = last_source_use {
            after_step[last_idx].refs.push(source_ref);
        }

        // 4. Named `"ref": "<name>"` pins on `Step::Run`: find the last consumer before any re-pin of the same name.
        for (idx, st) in plan.steps.iter().enumerate() {
            let PlannedStep::Run(pr) = st else { continue };
            let Some(pin_name) = &pr.pin else { continue };
            let rname = RefName(pin_name.clone());
            let rscope = Scope::Ref(rname.clone());
            let repin_at = plan.steps[(idx + 1)..]
                .iter()
                .position(|later| matches!(later, PlannedStep::Run(r) if r.pin.as_deref() == Some(pin_name.as_str())))
                .map(|rel| idx + 1 + rel)
                .unwrap_or(n);
            let mut last_use = idx;
            for (later_idx, later_st) in plan.steps.iter().enumerate().take(repin_at).skip(idx + 1) {
                if let PlannedStep::Run(later_r) = later_st {
                    if later_r.bindings.iter().any(|b| b.scope == rscope) {
                        last_use = later_idx;
                    }
                }
            }
            // If `repin_at < n` and `last_use < repin_at`, drop right after `last_use` (before the re-pin).
            if !after_step[last_use].refs.contains(&rname) {
                after_step[last_use].refs.push(rname);
            }
        }

        LivenessPlan { pin_source_at_load, after_step, live_base_after }
    }
}

fn scope_invalidated_at(step: &PlannedStep, scope: &Scope) -> bool {
    match (step, scope) {
        (PlannedStep::Run(pr), Scope::Main) => pr.mutates_surface,
        (PlannedStep::Run(pr), Scope::Ref(rname)) => pr.pin.as_deref() == Some(rname.0.as_str()),
        _ => false,
    }
}
