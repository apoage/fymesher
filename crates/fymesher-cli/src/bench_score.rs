//! `fymesher bench-score` (FYM-L2a): the benchmark's metric command (docs/design/ROUTER_v02.md 5.3; JSON schema in
//! docs/API.md). The metrics live in `fymesher_core::metrics::bench_score`; this file loads the meshes, turns a broken
//! candidate into a row with a typed status (exit 0) and prints the row.

use super::{bounds, check_exists, invalid, load, peak_rss_mb, ps, seed_u64};
use fymesher_core::metrics::{bench_score, deviation_guard, BenchParams, DeviationTruth};
use fymesher_core::{io, TriMesh};
use serde_json::json;
use std::path::{Path, PathBuf};

/// Version of the output's layout (bumped when a field changes meaning or goes away; new fields keep it).
pub const SCHEMA: &str = "fymesher.bench_score/1";

#[derive(clap::Args)]
pub struct BenchScoreArgs {
    /// The item's reference: the input the arm was given (the truth unless --design is given).
    pub reference: PathBuf,
    /// The arm's output mesh. Empty, NaN / inf or zero-area meshes give a row with that status (exit 0).
    pub candidate: PathBuf,
    /// The clean design mesh of a `design` item: the fidelity metrics are measured against it, the dev_* columns
    /// against the reference.
    #[arg(long)]
    pub design: Option<PathBuf>,
    /// The unregularised arm's output mesh at the same budget (ROUTER_v02 5.4 two-sided excess-deviation guard).
    #[arg(long)]
    pub unreg: Option<PathBuf>,
    /// Max injected displacement relative to `d` (from the degrader log on `design` items, or calibrated P95 jitter on `generated-no-truth` items; requires --unreg).
    #[arg(long, allow_hyphen_values = true)]
    pub delta_inj: Option<f64>,
    /// Mark the L14 degrader / jitter calibration as present (requires --unreg; until set, `generated-no-truth` uses `g = 0.01 d` and reports `guard = uncalibrated` when within `g`).
    #[arg(long)]
    pub degrader_calibrated: bool,
    /// Score as truth type `generated-no-truth` (cannot be combined with `--design`): metrics compare against the reference and apply the 5.4 guard when `--unreg` is given.
    #[arg(long)]
    pub generated_no_truth: bool,
    /// Area samples per surface and direction, at most 1e7 (~150 bytes per sample at peak, ~220 with --design).
    #[arg(long, default_value_t = 200000, value_parser = bounds::count(1, bounds::MAX_SCORE_SAMPLES, "~150 bytes per sample, ~220 with --design: 1e7 measured 1.6 / 2.2 GB"), allow_hyphen_values = true)]
    pub samples: usize,
    /// Seed of the sample streams (deterministic, no random state).
    #[arg(long, default_value_t = 1, value_parser = seed_u64, allow_hyphen_values = true)]
    pub seed: u64,
    /// Accepted for the form `bench-score <ref> <cand> --json` (ROUTER_v02 5.3): the output is always one JSON object.
    #[arg(long)]
    pub json: bool,
}

/// A candidate / unreg mesh as written by an arm: exists, a mesh extension, parses; nothing else is refused (the
/// status says what is wrong). Exact duplicate vertices are welded like every other command's input.
fn load_mesh_or_broken(role: &str, p: &Path) -> fymesher_core::Result<TriMesh> {
    check_exists(role, p)?;
    let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if !matches!(ext.as_str(), "obj" | "glb" | "gltf") {
        let shown = if ext.is_empty() { "(none)".to_string() } else { format!(".{ext}") };
        return Err(invalid(format!("unsupported {role} extension {shown} for '{}' (use .obj, .glb or .gltf)", p.display())));
    }
    let mut m = io::load(p).map_err(|e| invalid(format!("cannot read '{}': {e}", p.display())))?;
    if fymesher_core::metrics::candidate_status(&m) == fymesher_core::metrics::CandidateStatus::Ok {
        m.weld(0.0);
    }
    Ok(m)
}

pub fn run(a: BenchScoreArgs) -> fymesher_core::Result<serde_json::Value> {
    if a.generated_no_truth && a.design.is_some() {
        return Err(invalid("--generated-no-truth cannot be combined with --design".to_string()));
    }
    if a.unreg.is_none() && (a.delta_inj.is_some() || a.degrader_calibrated) {
        return Err(invalid("--delta-inj and --degrader-calibrated require --unreg".to_string()));
    }
    if let Some(di) = a.delta_inj {
        if !di.is_finite() || di < 0.0 {
            return Err(invalid(format!("--delta-inj must be a finite non-negative number (got {di})")));
        }
    }
    let t0 = std::time::Instant::now();
    let reference = load(&a.reference, 0.0)?;
    let design = match &a.design {
        Some(p) => Some(load(p, 0.0)?),
        None => None,
    };
    let cand = load_mesh_or_broken("candidate", &a.candidate)?;
    let unreg = match &a.unreg {
        Some(p) => Some(load_mesh_or_broken("unreg", p)?),
        None => None,
    };
    let t_load = t0.elapsed().as_secs_f64();
    let p = BenchParams { samples: a.samples, seed: a.seed, ..Default::default() };
    let s = bench_score(&reference, &cand, design.as_ref(), &p)?;
    let truth_str = if a.generated_no_truth { "generated-no-truth" } else { s.truth };
    let truth_kind = if a.generated_no_truth {
        DeviationTruth::GeneratedNoTruth
    } else if design.is_some() {
        DeviationTruth::Design
    } else {
        DeviationTruth::Input
    };
    let detail = match s.status {
        fymesher_core::metrics::CandidateStatus::Ok => "",
        fymesher_core::metrics::CandidateStatus::Empty => "the candidate has no faces",
        fymesher_core::metrics::CandidateStatus::NonFinite => "the candidate has NaN / inf coordinates (or beyond the f32 range)",
        fymesher_core::metrics::CandidateStatus::ZeroArea => "every face of the candidate has zero area",
    };
    let mut v = json!({
        "schema": SCHEMA,
        "reference": ps(&a.reference),
        "candidate": ps(&a.candidate),
        "design": a.design.as_deref().map(ps),
        "status": s.status,
        "status_detail": detail,
        "truth": truth_str,
        "d": s.d,
        "reference_faces": reference.n_faces(),
        "design_faces": design.as_ref().map(|m| m.n_faces()),
        "tris_out": s.candidate_faces,
        "candidate_vertices": s.candidate_vertices,
        "params": p,
        "metrics": s.metrics,
        "truth_to_candidate": s.truth_to_candidate,
        "candidate_to_truth": s.candidate_to_truth,
        "bake": s.bake,
        "views": s.views,
    });
    if let (Some(unreg_path), Some(unreg_mesh)) = (a.unreg.as_deref(), unreg.as_ref()) {
        let us = bench_score(&reference, unreg_mesh, design.as_ref(), &p)?;
        let g = deviation_guard(&s.metrics, &us.metrics, truth_kind, a.delta_inj, a.degrader_calibrated)?;
        v["unreg"] = json!(ps(unreg_path));
        v["unreg_status"] = json!(us.status);
        v["deviation_guard"] = json!(g);
    }
    v["load_seconds"] = json!(t_load);
    v["seconds"] = json!(t0.elapsed().as_secs_f64());
    v["peak_rss_mb"] = json!(peak_rss_mb());
    Ok(v)
}
