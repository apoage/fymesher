//! FYM-L1b-2: the `fymesher remesh --mode tri` driver (ROUTER_v02 0.1 "remesh tri", 1.5 `remesh.isotropic`). The
//! KNOWN over-budget stall of the isotropic remesher at game budgets (docs/STATUS.md) is carried byte-identically.

#![warn(missing_docs)]

use crate::bvh::Bvh;
use crate::clean::ManifoldRepairStats;
use crate::decimate::{DecimateParams, DecimateStats};
use crate::metrics::Distance;
use crate::remesh::isotropic::{remesh_isotropic_planned, FeatureMode, IsotropicParams, RemeshStats};
use crate::remesh::part_plan::{faces_where, held, join, split, PartPlan};
use crate::{mesh::TriMesh, Error, Guides, Result};

/// The budget and remesh settings (the CLI's defaults are applied by the caller).
#[derive(Clone, Debug)]
pub struct RemeshBudget {
    /// target edge length in mesh units (wins over the others)
    pub target_edge: Option<f64>,
    /// face budget: edge from the area of the (pre-decimated) mesh, then the budget loop
    pub target_faces: Option<usize>,
    /// edge as a fraction of the bounding-box diagonal (used when neither of the above; None = 0.01)
    pub target_rel: Option<f64>,
    /// isotropic remesh passes
    pub iterations: usize,
    /// feature angle in degrees (remesher and pre-decimation crease angle)
    pub feature_angle: f64,
    /// `voting` | `dihedral`; anything else is `Err(Invalid)` (checked where the CLI checked it)
    pub features: String,
    /// pre-decimate to this many faces; None = `(40 * target_faces).max(60_000)` in legacy mode,
    /// or `(4 * target_faces).clamp(2_000, (2 * target_faces).max(120_000))` in guarded mode
    pub predecimate: Option<usize>,
    /// most extra remesh runs of the budget loop
    pub budget_iterations: usize,
    /// enable guarded Botsch-Kobbelt remeshing, scale-aware feature filtering, sub-resolution component
    /// retirement, and warm-started bracketed budget controller (`false` = legacy byte-identical path)
    pub guarded: bool,
    /// tangential relaxation weight in `0..=1` (`None` = `1.0` legacy, `0.5` guarded)
    pub smoothing: Option<f64>,
    /// max per-face normal turn in degrees in `0..=180` (`None` = `60.0` in guarded mode)
    pub max_normal_turn_deg: Option<f64>,
    /// minimum triangle angle guard in degrees (`0..=60`, default `0.0`)
    pub min_angle_deg: f64,
    /// route non-manifold / inconsistent / degenerate inputs through `clean::repair_manifold` instead of refusing
    pub repair_input: bool,
    /// run a final guarded crease-aware QEM trim (+ 2 guarded flip/smooth polish rounds) if the budget loop
    /// still exceeds `1.05 * target_faces`
    pub qem_trim: bool,
    /// FYM-RM1f (the CLI sets it with `--guarded`): after the input repair, reverse closed components the repair re-wound
    /// into an exposed inside-out shell (`shell_orient::orient_repaired_shells_outward`), and after a guarded remesh
    /// compare every closed output shell's orientation with its source shell (`RemeshOut::orientation`)
    pub orientation_guard: bool,
}

impl Default for RemeshBudget {
    fn default() -> Self {
        Self {
            target_edge: None,
            target_faces: None,
            target_rel: None,
            iterations: 10,
            feature_angle: 35.0,
            features: "voting".to_string(),
            predecimate: None,
            budget_iterations: 3,
            guarded: false,
            smoothing: None,
            max_normal_turn_deg: None,
            min_angle_deg: 0.0,
            repair_input: false,
            qem_trim: false,
            orientation_guard: false,
        }
    }
}

/// The remeshed mesh and what the CLI reports about it.
#[derive(Clone, Debug)]
pub struct RemeshOut {
    /// the remeshed mesh
    pub mesh: TriMesh,
    /// the edge length of the first run
    pub target_edge: f64,
    /// wall-clock seconds of the remesh runs (first run + budget loop)
    pub seconds: f64,
    /// vertices `split_pinch_vertices` split
    pub pinch_vertices_split: usize,
    /// (edge, faces) of every run, in order
    pub budget_runs: Vec<(f64, usize)>,
    /// the pre-decimation's stats, when it ran
    pub predecimate: Option<DecimateStats>,
    /// the last run's stats
    pub stats: RemeshStats,
    /// distance of the output to the pinch-split input (before pre-decimation)
    pub distance_to_input: Distance,
    /// non-destructive manifold repair stats when `repair_input` repaired a dirty input
    pub repair: Option<ManifoldRepairStats>,
    /// sub-resolution disconnected components retired in guarded mode
    pub components_retired: usize,
    /// share (0..=1) of the input surface area held by the retired components
    pub retired_area_share: f64,
    /// whether the final QEM budget trim ran
    pub qem_trimmed: bool,
    /// FYM-RM1f: per-shell orientation check of the output against the (repaired) input; `Some` only for a guarded
    /// run with `orientation_guard`
    pub orientation: Option<crate::shell_orient::OrientationCheck>,
    /// FYM-FIX312: input parts the output lost to a flat (or empty) counterpart; `Some` only for a
    /// [`remesh_budgeted_with_recovery`] run with a face budget that lost at least one
    pub flattened: Option<FlattenedParts>,
    /// FYM-FIX331: input parts whose output counterpart keeps less than [`SHRUNK_BELOW`] of their surface area
    pub shrunk: Vec<ShrunkPart>,
}

/// FYM-FIX331: a part that keeps less than this share of its input surface area is named.
pub const SHRUNK_BELOW: f64 = 0.9;

/// Most parts [`shrunk_notes`] names one by one (the worst ones).
const SHRUNK_NAMED: usize = 8;

/// FYM-FIX331: one vertex-connected input part that lost surface area.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShrunkPart {
    /// 1-based number of the part among the input's parts, most faces first
    pub part: usize,
    /// vertex-connected parts of the input
    pub input_parts: usize,
    /// input faces of the part
    pub faces: usize,
    /// bounding-box centre of the part
    pub center: [f64; 3],
    /// output area / input area of the part
    pub area_ratio: f64,
}

/// One line per shrunk part, worst first; past [`SHRUNK_NAMED`] the rest are counted in one line.
pub fn shrunk_notes(parts: &[ShrunkPart]) -> Vec<String> {
    let mut worst: Vec<&ShrunkPart> = parts.iter().collect();
    worst.sort_by(|a, b| a.area_ratio.total_cmp(&b.area_ratio).then(a.part.cmp(&b.part)));
    let mut out: Vec<String> = worst
        .iter()
        .take(SHRUNK_NAMED)
        .map(|p| {
            format!(
                "part {} of {} ({} faces, centred at {:.4} {:.4} {:.4}) keeps {:.1} % of its input surface area (below {:.0} %): the target edge is long for it",
                p.part,
                p.input_parts,
                p.faces,
                p.center[0],
                p.center[1],
                p.center[2],
                100.0 * p.area_ratio,
                100.0 * SHRUNK_BELOW
            )
        })
        .collect();
    if parts.len() > SHRUNK_NAMED {
        out.push(format!(
            "{} more part(s) keep less than {:.0} % of their input surface area (see shrunk_parts)",
            parts.len() - SHRUNK_NAMED,
            100.0 * SHRUNK_BELOW
        ));
    }
    out
}

/// The input part an output part (faces `own` of `out`) came from: the most frequent label under up to [`PART_VOTES`]
/// face centres, the lowest on a tie (`bvh` = `None`: the input has one part).
fn source_part(out: &TriMesh, own: &[u32], label: &[u32], bvh: Option<&Bvh>) -> Option<usize> {
    let Some(bvh) = bvh else { return Some(0) };
    let votes = own.len().min(PART_VOTES);
    let mut hits: Vec<u32> = (0..votes)
        .filter_map(|i| {
            let (a, b, d) = out.tri(own[i * own.len() / votes] as usize);
            let q = std::array::from_fn(|x| (a[x] + b[x] + d[x]) / 3.0);
            bvh.closest(q).map(|h| label[h.prim as usize])
        })
        .collect();
    hits.sort_unstable();
    hits.chunk_by(|a, b| a == b).rev().max_by_key(|run| run.len()).map(|run| run[0] as usize)
}

/// FYM-FIX331: the input parts of which `out` keeps less than [`SHRUNK_BELOW`] of the area. FYM-FIX334: a part with
/// nothing left is left out only when every face of it is set in `named` (the retirement / flattened-parts note has
/// already counted that very part); `named` is per input face, or empty.
pub fn shrunk_parts(input: &TriMesh, out: &TriMesh, named: &[bool]) -> Vec<ShrunkPart> {
    let (label, faces) = crate::edges::face_components_by_vertex(&input.triangles, input.positions.len(), |_| true);
    let n = faces.len();
    let mut area = vec![0.0; n];
    let mut lo = vec![[f64::INFINITY; 3]; n];
    let mut hi = vec![[f64::NEG_INFINITY; 3]; n];
    let mut said = vec![!named.is_empty(); n];
    for (f, t) in input.triangles.iter().enumerate() {
        let k = label[f] as usize;
        area[k] += input.face_area(f);
        said[k] &= named.get(f) == Some(&true);
        for &v in t {
            for a in 0..3 {
                lo[k][a] = lo[k][a].min(input.positions[v as usize][a]);
                hi[k][a] = hi[k][a].max(input.positions[v as usize][a]);
            }
        }
    }
    let mut kept = vec![0.0; n];
    if n == 1 {
        kept[0] = out.area();
    } else {
        let bvh = Bvh::from_mesh(input);
        let (out_label, out_faces) = crate::edges::face_components_by_vertex(&out.triangles, out.positions.len(), |_| true);
        let mut own: Vec<Vec<u32>> = out_faces.iter().map(|&c| Vec::with_capacity(c)).collect();
        for (f, &k) in out_label.iter().enumerate() {
            own[k as usize].push(f as u32);
        }
        for part in &own {
            if let Some(s) = source_part(out, part, &label, Some(&bvh)) {
                kept[s] += part.iter().map(|&f| out.face_area(f as usize)).sum::<f64>();
            }
        }
    }
    (0..n)
        .filter(|&k| area[k] > 0.0 && kept[k] < SHRUNK_BELOW * area[k] && !(said[k] && kept[k] == 0.0))
        .map(|k| ShrunkPart { part: k + 1, input_parts: n, faces: faces[k], center: std::array::from_fn(|a| 0.5 * (lo[k][a] + hi[k][a])), area_ratio: kept[k] / area[k] })
        .collect()
}

/// FYM-FIX312: the closed, not flat input parts of positive volume whose output counterpart is flat or missing.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct FlattenedParts {
    /// vertex-connected parts of the input
    pub input_parts: usize,
    /// parts that came out flat or missing
    pub count: usize,
    /// their share (0..=1) of the input surface area
    pub area_share: f64,
    /// lost parts that the retirement step did not drop (not in the report)
    #[serde(skip)]
    pub unretired: usize,
}

impl FlattenedParts {
    /// Above [`RECOVERY_MAX_RETIRED_AREA_SHARE`]: the output is not an acceptable remesh of the input.
    pub fn refused(&self) -> bool {
        self.area_share > RECOVERY_MAX_RETIRED_AREA_SHARE
    }

    /// Below the limit and every lost part is one that the retirement step dropped (and has named): nothing to add.
    pub fn named_by_retirement(&self) -> bool {
        !self.refused() && self.unretired == 0
    }
}

/// What [`FlatRef::lost`] compares an output with: the input's parts.
struct FlatRef {
    /// part label per input face
    label: Vec<u32>,
    /// closed, not flat, positive volume
    solid: Vec<bool>,
    area: Vec<f64>,
    /// `PART_FLAT_REL x bbox_diag^3` of the input part
    flat_volume: Vec<f64>,
}

/// Output faces of one output part that vote for the input part it came from.
const PART_VOTES: usize = 9;

impl FlatRef {
    fn of(m: &TriMesh) -> Self {
        let c = crate::decimate::PartCensus::with_edges(&m.positions, &m.triangles, &crate::edges::EdgeTable::build(&m.triangles));
        let n = c.n_parts();
        let mut area = vec![0.0; n];
        let mut lo = vec![[f64::INFINITY; 3]; n];
        let mut hi = vec![[f64::NEG_INFINITY; 3]; n];
        for (f, t) in m.triangles.iter().enumerate() {
            let k = c.label[f] as usize;
            area[k] += m.face_area(f);
            for &v in t {
                for a in 0..3 {
                    lo[k][a] = lo[k][a].min(m.positions[v as usize][a]);
                    hi[k][a] = hi[k][a].max(m.positions[v as usize][a]);
                }
            }
        }
        let flat_volume = (0..n)
            .map(|k| {
                let d = (0..3).map(|a| (hi[k][a] - lo[k][a]).powi(2)).sum::<f64>().sqrt();
                crate::decimate::PART_FLAT_REL * d * d * d
            })
            .collect();
        let solid = (0..n).map(|k| c.guarded(k) && c.volume[k] > 0.0).collect();
        FlatRef { label: c.label, solid, area, flat_volume }
    }

    /// `keep`: per input face, false where the retirement step dropped the face ([`Retirement`]).
    /// `input`: the mesh [`FlatRef::of`] read. FYM-FIX318c (memory): its closest-face tree (only with more than one
    /// part) is built here and dropped on return, so no input-sized tree is held across the recovery pass.
    fn lost(&self, out: &TriMesh, keep: Option<&[bool]>, input: &TriMesh) -> Option<FlattenedParts> {
        let lost = self.lost_parts(out, input);
        let total: f64 = self.area.iter().sum();
        // a part is retired only when all of its faces are
        let mut retired = vec![keep.is_some(); self.area.len()];
        for (&k, &kept) in self.label.iter().zip(keep.unwrap_or(&[])) {
            retired[k as usize] &= !kept;
        }
        (!lost.is_empty()).then(|| FlattenedParts {
            input_parts: self.area.len(),
            count: lost.len(),
            area_share: lost.iter().map(|&k| self.area[k]).sum::<f64>() / total,
            unretired: lost.iter().filter(|&&k| !retired[k]).count(),
        })
    }

    /// The input parts (labels) [`FlatRef::lost`] counts.
    fn lost_parts(&self, out: &TriMesh, input: &TriMesh) -> Vec<usize> {
        let bvh = (self.area.len() > 1).then(|| Bvh::from_mesh(input));
        let c = crate::decimate::PartCensus::with_edges(&out.positions, &out.triangles, &crate::edges::EdgeTable::build(&out.triangles));
        let mut volume = vec![0.0; self.area.len()];
        let mut start = vec![0usize; c.n_parts() + 1];
        for k in 0..c.n_parts() {
            start[k + 1] = start[k] + c.faces[k];
        }
        let mut faces = vec![0u32; out.n_faces()];
        let mut at = start.clone();
        for (f, &k) in c.label.iter().enumerate() {
            faces[at[k as usize]] = f as u32;
            at[k as usize] += 1;
        }
        for k in 0..c.n_parts() {
            let own = &faces[start[k]..start[k + 1]];
            let src = source_part(out, own, &self.label, bvh.as_ref());
            if let Some(s) = src {
                volume[s] += c.volume[k];
            }
        }
        (0..self.area.len()).filter(|&k| self.solid[k] && volume[k].abs() <= self.flat_volume[k]).collect()
    }
}

/// The shrunk parts of a finished run, without the vanished ones another note has already counted. Which those are is
/// worked out only when a part has vanished (it costs input-sized passes). `keep`: as in [`FlatRef::lost`].
fn run_shrunk_parts(input: &TriMesh, out: &RemeshOut, keep: Option<&[bool]>) -> Vec<ShrunkPart> {
    let all = shrunk_parts(input, &out.mesh, &[]);
    if (keep.is_none() && out.flattened.is_none()) || all.iter().all(|p| p.area_ratio > 0.0) {
        return all;
    }
    without_named(input, all, &named_faces(input, out, keep))
}

/// FYM-FIX346 (FIX334 review, finding 4): leave the parts with nothing left to a note that counts parts only when
/// the output has that many parts fewer than the input. A part that split while another vanished hides the loss from
/// the count, so then the vanished ones are named.
pub fn drop_counted_vanished(parts: &mut Vec<ShrunkPart>, output_parts: usize) {
    let gone = parts.iter().filter(|p| p.area_ratio == 0.0).count();
    if parts.first().is_some_and(|p| gone <= p.input_parts.saturating_sub(output_parts)) {
        parts.retain(|p| p.area_ratio > 0.0);
    }
}

/// `parts` without those that have nothing left and every face set in `named` (per input face, or empty).
fn without_named(input: &TriMesh, mut parts: Vec<ShrunkPart>, named: &[bool]) -> Vec<ShrunkPart> {
    if named.is_empty() {
        return parts;
    }
    let (label, faces) = crate::edges::face_components_by_vertex(&input.triangles, input.positions.len(), |_| true);
    let mut said = vec![true; faces.len()];
    for (f, &k) in label.iter().enumerate() {
        said[k as usize] &= named.get(f) == Some(&true);
    }
    parts.retain(|p| !(said[p.part - 1] && p.area_ratio == 0.0));
    parts
}

/// FYM-FIX334: per input face, whether the run has already counted its part in the retirement note (`keep` is false
/// there) or in the flattened-parts note (`flattened`: that report).
fn named_faces(input: &TriMesh, out: &RemeshOut, keep: Option<&[bool]>) -> Vec<bool> {
    let mut named = keep.map_or_else(|| vec![false; input.n_faces()], |k| k.iter().map(|&kept| !kept).collect::<Vec<_>>());
    if out.flattened.is_some() {
        let flat = FlatRef::of(input);
        let mut lost = vec![false; flat.area.len()];
        for k in flat.lost_parts(&out.mesh, input) {
            lost[k] = true;
        }
        for (n, &k) in named.iter_mut().zip(&flat.label) {
            *n |= lost[k as usize];
        }
    }
    named
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// Tolerance matching the CLI's default face-budget rule (`floor(target_faces * 1.10)`).
pub const OVER_BUDGET_TOL: f64 = 0.10;

/// Identifier of the bounded guarded recovery pass attempted when the legacy loop misses its face budget.
pub const GUARDED_RECOVERY_KIND: &str = "guarded-scale-filter-and-retire";

/// Largest share of the input surface area that the components retired by the recovery pass may hold: above it the
/// recovery is rejected and the legacy output is kept (the default command never drops real parts to reach a budget).
pub const RECOVERY_MAX_RETIRED_AREA_SHARE: f64 = 0.05;

/// Summary of the bounded guarded recovery pass attempted after the legacy `remesh --target-faces` loop ended
/// more than 10 % above its face budget.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BudgetRecovery {
    /// Recovery strategy that ran.
    pub kind: &'static str,
    /// Whether the recovery output replaced the legacy output.
    pub adopted: bool,
    /// Face count produced by the legacy loop before recovery ran.
    pub legacy_faces: usize,
    /// Face count produced by the recovery pass (`None` when the recovery pass returned an error).
    pub recovered_faces: Option<usize>,
    /// Sub-resolution disconnected components retired by the recovery pass.
    pub components_retired: usize,
    /// Share (0..=1) of the input surface area held by the retired components.
    #[serde(skip_serializing_if = "is_zero")]
    pub retired_area_share: f64,
    /// Parts the legacy output lost to a flat counterpart, when they are above the limit (they trigger the recovery
    /// even within the face budget).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub legacy_flattened: Option<FlattenedParts>,
    /// Whether the recovery pass ran its final guarded QEM trim.
    pub qem_trimmed: bool,
    /// Feature detector passed to the recovery pass.
    pub features: String,
    /// Feature angle (degrees) passed to the recovery pass.
    pub feature_angle: f64,
    /// Why the recovery output was rejected when `adopted` is `false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected_reason: Option<String>,
}

/// `fymesher remesh --mode tri` after the load and the CLI's size bounds (moved verbatim from main.rs), in the
/// CLI's order: refuse non-manifold input; `log` the refine note when `target_faces` exceeds the input; split pinch
/// vertices; call `guides` (the CLI loads its `--guides` file here); parse `features`; refuse input that still needs
/// cleanup (the first topology report is reused when the split changed nothing); pre-decimate; edge from the area
/// of the PRE-DECIMATED mesh; remesh; budget loop (rescale the edge by sqrt(faces / target) until the face ratio is
/// in 0.9..=1.1, at most `budget_iterations` times); distance to the pinch-split input.
pub fn remesh_budgeted(
    m_in: TriMesh,
    p: &RemeshBudget,
    guides: impl FnOnce() -> Result<Option<Guides>>,
    log: &dyn Fn(&str),
) -> Result<RemeshOut> {
    remesh_budgeted_with_features(m_in, p, None, guides, log)
}

/// As [`remesh_budgeted`], optionally reusing a bound [`crate::features::FeatureSet`] when vertex indices still match
/// (`pinch_split == 0` and no pre-decimation ran).
pub fn remesh_budgeted_with_features(
    m_in: TriMesh,
    p: &RemeshBudget,
    precomputed_features: Option<&crate::features::FeatureSet>,
    guides: impl FnOnce() -> Result<Option<Guides>>,
    log: &dyn Fn(&str),
) -> Result<RemeshOut> {
    remesh_budgeted_inner(m_in, p, precomputed_features, None, None, guides, log).map(|(out, _)| out)
}

/// As [`remesh_budgeted`], except when `!p.guarded`, `p.target_edge.is_none()`, `p.iterations > 0`,
/// `p.budget_iterations > 0`, and the legacy loop finishes strictly above `floor(target_faces * 1.10)`: runs one
/// bounded guarded recovery pass (without input repair) using `recovery_features` `(features, feature_angle_deg)`.
/// Adopts the recovered mesh only if it passes `orientation_check`, keeps a closed input closed (`orig_watertight`
/// when supplied, else measured before recovery), is non-empty, and strictly reduces the face count below the legacy
/// output. Cases that already meet the budget never enter recovery and remain byte-identical.
pub fn remesh_budgeted_with_recovery(
    m_in: TriMesh,
    p: &RemeshBudget,
    recovery_features: (&str, f64),
    orig_watertight: Option<bool>,
    guides: impl FnOnce() -> Result<Option<Guides>>,
    log: &dyn Fn(&str),
) -> Result<(RemeshOut, Option<BudgetRecovery>)> {
    remesh_budgeted_inner(m_in, p, None, Some(recovery_features), orig_watertight, guides, log)
}

fn remesh_budgeted_inner(
    mut m_in: TriMesh,
    p: &RemeshBudget,
    precomputed_features: Option<&crate::features::FeatureSet>,
    recovery_features: Option<(&str, f64)>,
    orig_watertight: Option<bool>,
    guides: impl FnOnce() -> Result<Option<Guides>>,
    log: &dyn Fn(&str),
) -> Result<(RemeshOut, Option<BudgetRecovery>)> {
    let (target_edge, target_faces, target_rel, iterations, feature_angle, predecimate, budget_iterations) =
        (p.target_edge, p.target_faces, p.target_rel, p.iterations, p.feature_angle, p.predecimate, p.budget_iterations);
    if iterations as u64 > crate::bounds::MAX_ITERATIONS {
        return Err(Error::Invalid(format!(
            "--iterations {iterations} is above the maximum {} (each pass is a full remesh pass)",
            crate::bounds::MAX_ITERATIONS
        )));
    }
    if budget_iterations as u64 > crate::bounds::MAX_ITERATIONS {
        return Err(Error::Invalid(format!(
            "--budget-iterations {budget_iterations} is above the maximum {} (each re-run is a full remesh)",
            crate::bounds::MAX_ITERATIONS
        )));
    }
    if !(feature_angle.is_finite() && (0.0..=180.0).contains(&feature_angle)) {
        return Err(Error::Invalid(format!("--feature-angle must be a finite number in 0..=180, got '{feature_angle}'")));
    }
    crate::bounds::check_remesh_guarded_params("", p.smoothing, p.max_normal_turn_deg, p.min_angle_deg)?;
    let default_rel = (target_edge.is_none() && target_faces.is_none() && target_rel.is_none()).then_some(0.01);
    crate::bounds::check_remesh_size(&m_in, target_faces, target_edge, target_rel.or(default_rel), default_rel.is_some())?;
    let mut rep0 = crate::topology_report(&m_in);
    let mut repair_stats: Option<ManifoldRepairStats> = None;
    let mut reoriented = 0usize;
    let needs_repair = rep0.nonmanifold_edges > 0 || rep0.inconsistent_edges > 0 || rep0.degenerate_faces > 0;
    if needs_repair && p.repair_input {
        let (repaired, rst) = crate::clean::repair_manifold(&m_in);
        log(&format!(
            "note: repair_input cleaned {} non-manifold edges ({} detached), {} flipped, {} degenerate/dup, {} sanitize-dropped",
            rst.nonmanifold_edges_found,
            rst.nonmanifold_detached_tris,
            rst.orientation_flipped_tris,
            rst.degenerate_dropped + rst.duplicate_dropped,
            rst.sanitize_dropped_tris
        ));
        if repaired.n_faces() == 0 {
            return Err(Error::Topology("input has no faces left after manifold repair".into()));
        }
        let mut repaired = repaired;
        if p.orientation_guard {
            // the repair orients by area majority (no outward test): reverse what it wound into an exposed inside-out shell
            let ro = crate::shell_orient::orient_repaired_shells_outward(&m_in, &mut repaired);
            if ro.ambiguous > 0 {
                // FYM-RM1g: the repair re-wound an inside-out shell whose nesting is unresolved (intersecting or
                // touching shells, a non-alternating enclosing chain): refuse rather than pass the repair's guess on
                // as the input's orientation (the orientation check compares the output with the repaired input)
                let (n, s) = (ro.ambiguous, if ro.ambiguous == 1 { "" } else { "s" });
                return Err(Error::Topology(format!(
                    "--guarded: the input repair re-wound {n} inside-out closed component{s} whose nesting is ambiguous \
                     (intersecting or touching shells); orientation cannot be decided, nothing written (fix the input \
                     winding, e.g. fymesher clean, or separate the shells)"
                )));
            }
            reoriented = ro.reversed;
            if reoriented > 0 {
                log(&format!("note: {reoriented} repaired closed component(s) were inside-out and exposed; reversed to face outward"));
            }
        }
        m_in = repaired;
        rep0 = crate::topology_report(&m_in);
        repair_stats = Some(rst);
    }
    let nm_in = rep0.nonmanifold_edges;
    if nm_in > 0 {
        let (n, s) = (nm_in, if nm_in == 1 { "" } else { "s" });
        return Err(Error::Topology(format!(
            "input has {n} non-manifold edge{s} (3+ faces per edge); run fymesher clean first"
        )));
    }
    if let Some(t) = target_faces {
        if t > m_in.n_faces() {
            log(&format!("note: --target-faces {t} exceeds the input face count {}; the mesh will be refined", m_in.n_faces()));
        }
    }
    // pinch vertices (fans meeting at one vertex) defeat the collapse link condition: split them first
    let pinch_split = m_in.split_pinch_vertices();
    let g = guides()?;
    let fmode = match p.features.as_str() {
        "voting" => FeatureMode::Voting(Default::default()),
        "dihedral" => FeatureMode::Dihedral,
        f => return Err(Error::Invalid(format!("features {f}: voting | dihedral"))),
    };
    // refuse non-manifold input before any work (the remesher's precondition)
    // (reuse the first report when the split changed nothing: the mesh is then identical)
    let rep_in = if pinch_split == 0 { rep0 } else { crate::topology_report(&m_in) };
    if rep_in.nonmanifold_edges > 0 || rep_in.inconsistent_edges > 0 || rep_in.degenerate_faces > 0 {
        return Err(Error::Topology(format!(
            "input needs cleanup first: {} non-manifold, {} inconsistent edges, {} degenerate faces (run fymesher clean)",
            rep_in.nonmanifold_edges, rep_in.inconsistent_edges, rep_in.degenerate_faces
        )));
    }

    // FYM-FIX346: under a face budget the small parts get edges of their own and the budget loops steer the rest. Made
    // once, here, for the legacy loop, the guarded run and the recovery. The legacy path without iterations sizes nothing.
    let plan = target_faces
        .filter(|_| target_edge.is_none() && (p.guarded || iterations > 0))
        .and_then(|t| PartPlan::of(&m_in, t, feature_angle));

    if p.guarded {
        let (mut out, keep) = remesh_budgeted_guarded(
            &m_in,
            p,
            plan.as_ref(),
            fmode,
            precomputed_features,
            g.as_ref(),
            pinch_split,
            repair_stats,
            reoriented,
            log,
        )?;
        out.shrunk = run_shrunk_parts(&m_in, &out, keep.as_deref());
        return Ok((out, None));
    }

    let pre_n = match (predecimate, target_faces) {
        (Some(n), _) => n,
        (None, Some(t)) => (40 * t).max(60_000),
        (None, None) => 0,
    };
    let mut owner = plan.as_ref().map(|p| p.owner.clone());
    let (pre_mesh, pre_stats) = if pre_n > 0 && m_in.n_faces() > pre_n {
        let dp = DecimateParams { target_faces: pre_n, crease_deg: feature_angle, zero_ties_by_length: true, ..Default::default() };
        let (d, st) = match &plan {
            None => crate::decimate::decimate(&m_in, &dp),
            Some(plan) => {
                let (rest, mut st) = crate::decimate::decimate(&faces_where(&m_in, |f| plan.owner[f] == 0), &dp);
                let (d, own) = plan.join_pre(&rest, |_| true);
                (st.faces_in, st.faces_out) = (m_in.n_faces(), d.n_faces());
                owner = Some(own);
                (d, st)
            }
        };
        (Some(d), Some(st))
    } else {
        (None, None)
    };
    let m: &TriMesh = pre_mesh.as_ref().unwrap_or(&m_in);
    let bound_fs = precomputed_features.filter(|_| pinch_split == 0 && pre_mesh.is_none() && repair_stats.is_none());
    if precomputed_features.is_some() && bound_fs.is_none() {
        // REV-FYM-L1b4 S: never drop a bound input silently (legacy passes None: no change there)
        log("warning: the bound features slot is not used: the pinch split / pre-decimation changed the vertex indices, so the remesher detects its own features");
    }
    let l = match (target_edge, target_faces) {
        (Some(l), _) => l,
        (None, Some(n)) => start_edge(m, n, plan.as_ref().zip(owner.as_deref())),
        _ => target_rel.unwrap_or(0.01) * m.bbox_diag(),
    };
    let params = IsotropicParams {
        target_edge: l,
        iterations,
        feature_angle_deg: feature_angle,
        smoothing: p.smoothing.unwrap_or(1.0),
        features: fmode,
        // FYM-FIX334: small parts get a shorter edge when the edge is the default or --target-rel. An explicit
        // --target-edge is taken literally. A face budget sizes them through `plan` instead (FYM-FIX346)
        part_sizing: target_edge.is_none() && target_faces.is_none(),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    // budget correction: features and boundaries hold vertices, so the first pass overshoots; rescale the
    // edge length by sqrt(faces / target) and run again (at most `budget_iterations` times)
    let budget_loop = |l: f64, plan: Option<(&PartPlan, &[u32])>| -> Result<_> {
        let run = |p: &IsotropicParams| remesh_held(m, None, p, plan, g.as_ref(), bound_fs);
        let mut p2 = IsotropicParams { target_edge: l, ..params.clone() };
        let mut r = run(&p2)?;
        let mut budget_runs = vec![(l, r.mesh.n_faces())];
        if let Some(t) = target_faces {
            for _ in 0..budget_iterations {
                let ratio = r.mesh.n_faces() as f64 / t as f64;
                if (0.9..=1.1).contains(&ratio) {
                    break;
                }
                p2.target_edge *= steered_ratio(&r, t).sqrt();
                r = run(&p2)?;
                budget_runs.push((p2.target_edge, r.mesh.n_faces()));
            }
        }
        Ok((r, budget_runs))
    };
    let sizing = plan.as_ref().zip(owner.as_deref());
    let (mut r, mut budget_runs) = budget_loop(l, sizing)?;
    if sizing.is_some_and(|(p, _)| held(&r.owner) > p.reserve().0) {
        // the planned parts did not go down to their reserve: nothing is sized
        (r, budget_runs) = budget_loop(start_edge(m, target_faces.unwrap_or(1), None), None)?;
    }
    let Held { mesh: out, stats, .. } = r;
    let secs = t0.elapsed().as_secs_f64();
    let distance_to_input = crate::metrics::distance(&m_in, &out);
    // FYM-FIX312: the legacy collapse has no link condition: compare each input part with its output counterpart
    let flat_ref = (recovery_features.is_some() && target_edge.is_none() && iterations > 0 && target_faces.is_some())
        .then(|| FlatRef::of(&m_in));
    let flattened = flat_ref.as_ref().and_then(|r| r.lost(&out, None, &m_in));
    let legacy_out = RemeshOut {
        mesh: out,
        target_edge: budget_runs[0].0,
        seconds: secs,
        pinch_vertices_split: pinch_split,
        budget_runs,
        predecimate: pre_stats,
        stats,
        distance_to_input,
        repair: repair_stats.clone(),
        components_retired: 0,
        retired_area_share: 0.0,
        qem_trimmed: false,
        orientation: None,
        flattened,
        shrunk: Vec::new(),
    };

    let legacy_faces = legacy_out.mesh.n_faces();
    let legacy_flattened = flattened.filter(FlattenedParts::refused);
    let should_recover = recovery_features.is_some()
        && target_edge.is_none()
        && iterations > 0
        && budget_iterations > 0
        && target_faces.is_some_and(|tf| {
            let limit = ((tf as f64) * (1.0 + OVER_BUDGET_TOL) + 1e-9).floor() as usize;
            legacy_faces > limit || legacy_flattened.is_some()
        });
    // FYM-FIX331: said about the mesh that is returned
    let named = |mut o: RemeshOut, keep: Option<&[bool]>| {
        o.shrunk = run_shrunk_parts(&m_in, &o, keep);
        o
    };
    if !should_recover {
        return Ok((named(legacy_out, None), None));
    }

    let (rec_feat_str, rec_angle) = recovery_features.unwrap();
    let rec_fmode = match rec_feat_str {
        "voting" => FeatureMode::Voting(Default::default()),
        "dihedral" => FeatureMode::Dihedral,
        f => {
            return Ok((
                named(legacy_out, None),
                Some(BudgetRecovery {
                    kind: GUARDED_RECOVERY_KIND,
                    adopted: false,
                    legacy_faces,
                    recovered_faces: None,
                    components_retired: 0,
                    retired_area_share: 0.0,
                    legacy_flattened,
                    qem_trimmed: false,
                    features: f.to_string(),
                    feature_angle: rec_angle,
                    rejected_reason: Some(format!("invalid recovery features '{f}'")),
                }),
            ));
        }
    };
    let orig_closed = orig_watertight.unwrap_or_else(|| crate::watertight::topo_summary(&m_in).watertight);
    let rec_p = RemeshBudget {
        target_edge: None,
        target_faces,
        target_rel: None,
        iterations,
        feature_angle: rec_angle,
        features: rec_feat_str.to_string(),
        predecimate,
        budget_iterations,
        guarded: true,
        smoothing: Some(0.5),
        max_normal_turn_deg: Some(60.0),
        min_angle_deg: 5.0,
        repair_input: false,
        qem_trim: true,
        orientation_guard: true,
    };
    let rec_logs = std::cell::RefCell::new(Vec::<String>::new());
    // which input faces the adopted recovery retired
    let mut retired_keep: Option<Vec<bool>> = None;
    let done: Result<(RemeshOut, Option<BudgetRecovery>)> = match remesh_budgeted_guarded(
        &m_in,
        &rec_p,
        plan.as_ref(),
        rec_fmode,
        None,
        g.as_ref(),
        pinch_split,
        repair_stats,
        reoriented,
        &|s| rec_logs.borrow_mut().push(s.to_string()),
    ) {
        Ok((mut rec_out, rec_keep)) => {
            let rec_faces = rec_out.mesh.n_faces();
            let share = rec_out.retired_area_share;
            rec_out.flattened = flat_ref.as_ref().and_then(|r| r.lost(&rec_out.mesh, rec_keep.as_deref(), &m_in));
            let rejected_reason = if share > RECOVERY_MAX_RETIRED_AREA_SHARE {
                Some(format!(
                    "it would retire {} component(s) holding {:.1} % of the input surface area (limit {:.0} %); pass --guarded to retire them anyway, or raise --target-faces",
                    rec_out.components_retired,
                    100.0 * share,
                    100.0 * RECOVERY_MAX_RETIRED_AREA_SHARE
                ))
            } else if let Some(f) = rec_out.flattened.filter(FlattenedParts::refused) {
                Some(format!(
                    "it leaves {} part(s) flat or missing, holding {:.1} % of the input surface area",
                    f.count,
                    100.0 * f.area_share
                ))
            } else if let Some(oc) = rec_out.orientation.as_ref().filter(|oc| oc.failed()) {
                Some(format!(
                    "orientation check failed ({} new inside-out, {} flipped negative source, {} exposed negative source, {} ambiguous lineage)",
                    oc.new_inside_out, oc.flipped_negative_source, oc.exposed_negative_source, oc.ambiguous_lineage
                ))
            } else if orig_closed && !crate::watertight::topo_summary(&rec_out.mesh).watertight {
                Some("recovery opened a closed input".to_string())
            } else if rec_faces == 0 && legacy_faces > 0 {
                Some("recovery produced an empty mesh".to_string())
            } else if rec_faces >= legacy_faces && legacy_flattened.is_none() {
                Some(format!("recovery produced {rec_faces} faces (>= legacy {legacy_faces})"))
            } else {
                None
            };
            let components_retired = rec_out.components_retired;
            let qem_trimmed = rec_out.qem_trimmed;
            if let Some(reason) = rejected_reason {
                Ok((
                    legacy_out,
                    Some(BudgetRecovery {
                        kind: GUARDED_RECOVERY_KIND,
                        adopted: false,
                        legacy_faces,
                        recovered_faces: Some(rec_faces),
                        components_retired,
                        retired_area_share: share,
                        legacy_flattened,
                        qem_trimmed,
                        features: rec_feat_str.to_string(),
                        feature_angle: rec_angle,
                        rejected_reason: Some(reason),
                    }),
                ))
            } else {
                for line in rec_logs.borrow().iter() {
                    log(line);
                }
                rec_out.seconds += legacy_out.seconds;
                retired_keep = rec_keep;
                Ok((
                    rec_out,
                    Some(BudgetRecovery {
                        kind: GUARDED_RECOVERY_KIND,
                        adopted: true,
                        legacy_faces,
                        recovered_faces: Some(rec_faces),
                        components_retired,
                        retired_area_share: share,
                        legacy_flattened,
                        qem_trimmed,
                        features: rec_feat_str.to_string(),
                        feature_angle: rec_angle,
                        rejected_reason: None,
                    }),
                ))
            }
        }
        Err(e) => Ok((
            legacy_out,
            Some(BudgetRecovery {
                kind: GUARDED_RECOVERY_KIND,
                adopted: false,
                legacy_faces,
                recovered_faces: None,
                components_retired: 0,
                retired_area_share: 0.0,
                legacy_flattened,
                qem_trimmed: false,
                features: rec_feat_str.to_string(),
                feature_angle: rec_angle,
                rejected_reason: Some(format!("recovery pass failed: {e}")),
            }),
        )),
    };
    done.map(|(o, rec)| (named(o, retired_keep.as_deref()), rec))
}

/// The first edge of the faces that follow the model's edge: `t` faces on `m`, less what the planned parts may take.
fn start_edge(m: &TriMesh, t: usize, plan: Option<(&PartPlan, &[u32])>) -> f64 {
    let Some((plan, owner)) = plan else { return crate::remesh::edge_for_faces(m.area(), t) };
    let rest: f64 = (0..m.n_faces()).filter(|&f| owner[f] == 0).map(|f| m.face_area(f)).sum();
    crate::remesh::edge_for_faces(rest, t.saturating_sub(plan.reserve().0))
}

/// One remesh run under a budget.
#[derive(Clone)]
struct Held {
    mesh: TriMesh,
    stats: RemeshStats,
    /// per face, as [`PartPlan::owner`] (empty without a plan)
    owner: Vec<u32>,
}

/// One remesh run; the planned parts never leave it with more faces than their reserve, so what they overshoot is not
/// taken from the rest.
fn remesh_held(
    m: &TriMesh,
    surface: Option<&Bvh>,
    params: &IsotropicParams,
    plan: Option<(&PartPlan, &[u32])>,
    guides: Option<&Guides>,
    features: Option<&crate::features::FeatureSet>,
) -> Result<Held> {
    let (mut mesh, mut stats, mut owner) = remesh_isotropic_planned(m, surface, None, params, plan, guides, features)?;
    if let Some((p, _)) = plan {
        (mesh, owner) = p.hold(mesh, owner, params.feature_angle_deg);
        (stats.output_faces, stats.output_vertices) = (mesh.n_faces(), mesh.n_verts());
    }
    Ok(Held { mesh, stats, owner })
}

/// Faces over budget `t`, counted on the faces that follow the model's edge: what the square of that edge is scaled by.
fn steered_ratio(r: &Held, t: usize) -> f64 {
    let held = held(&r.owner);
    r.mesh.n_faces().saturating_sub(held).max(1) as f64 / t.saturating_sub(held).max(1) as f64
}

/// The components of a mesh and which of them a face budget keeps: dropped are those strictly below the Nyquist area of
/// `target_faces` (`area < 2.5 * A_tot / target_faces`) or beyond the top `max(1, target_faces / 16)` by area, never the
/// largest one.
struct Retirement {
    /// component per face
    label: Vec<u32>,
    areas: Vec<f64>,
    keep: Vec<bool>,
}

impl Retirement {
    /// `None`: one component, or no area.
    fn of(m: &TriMesh, target_faces: usize) -> Option<Self> {
        let et = crate::edges::EdgeTable::build(&m.triangles);
        let (label, sizes) = crate::edges::face_components(&m.triangles, &et, |_| true);
        drop(et);
        let nc = sizes.len();
        if nc <= 1 {
            return None;
        }
        let mut areas = vec![0.0f64; nc];
        for f in 0..m.n_faces() {
            areas[label[f] as usize] += m.face_area(f);
        }
        let tot_area: f64 = areas.iter().sum();
        if tot_area <= 0.0 {
            return None;
        }
        let a_tri = tot_area / target_faces.max(1) as f64;
        let min_area = 2.5 * a_tri;
        let max_comps = (target_faces / 16).max(1);
        let mut order: Vec<usize> = (0..nc).collect();
        order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]).then(a.cmp(&b)));
        let mut keep = vec![false; nc];
        keep[order[0]] = true;
        for (rank, &c) in order.iter().enumerate().skip(1) {
            if rank < max_comps && areas[c] >= min_area {
                keep[c] = true;
            }
        }
        Some(Retirement { label, areas, keep })
    }

    /// Per face whether it is kept, the number of dropped components and their share of the area; `None`: none is
    /// dropped. FYM-FIX346: a component with faces of a planned part (`owner`) is kept.
    fn mask(&self, owner: Option<&[u32]>) -> Option<(Vec<bool>, usize, f64)> {
        let mut keep = self.keep.clone();
        for (&c, _) in self.label.iter().zip(owner.unwrap_or(&[])).filter(|(_, &o)| o > 0) {
            keep[c as usize] = true;
        }
        let retired = keep.iter().filter(|k| !**k).count();
        if retired == 0 {
            return None;
        }
        let gone: f64 = (0..keep.len()).filter(|&c| !keep[c]).map(|c| self.areas[c]).sum();
        let share = gone / self.areas.iter().sum::<f64>();
        Some((self.label.iter().map(|&c| keep[c as usize]).collect(), retired, share))
    }
}

/// The unsized [`Retirement::mask`].
#[cfg(test)]
fn retirement_mask(m: &TriMesh, target_faces: usize) -> Option<(Vec<bool>, usize, f64)> {
    Retirement::of(m, target_faces)?.mask(None)
}

/// Guarded Botsch-Kobbelt driver: sub-resolution component retirement, shared original-surface BVH, smart
/// pre-decimation, warm-started bracketed budget controller (no target-edge explosion), and optional final QEM trim.
///
/// FYM-FIX346: with a `plan` the small parts are sized on their own edge. When that run misses the budget, the budget is
/// too small for every part: [`guarded_run`] is repeated without the plan and taken if it lands lower, so the larger
/// parts win. The input-sized work is not repeated: the plan's parts are pre-decimated apart from the rest, and the
/// second run starts from that same rest.
///
/// Also returns, per input face, whether the retirement kept it (`None`: nothing was retired).
#[allow(clippy::too_many_arguments)]
fn remesh_budgeted_guarded(
    m_in: &TriMesh,
    p: &RemeshBudget,
    plan: Option<&PartPlan>,
    fmode: FeatureMode,
    precomputed_features: Option<&crate::features::FeatureSet>,
    g: Option<&Guides>,
    pinch_split: usize,
    repair_stats: Option<ManifoldRepairStats>,
    reoriented: usize,
    log: &dyn Fn(&str),
) -> Result<(RemeshOut, Option<Vec<bool>>)> {
    let t0 = std::time::Instant::now();
    let retirement = p.target_faces.and_then(|t| Retirement::of(m_in, t));
    let mask = |owner: Option<&[u32]>| retirement.as_ref().and_then(|r| r.mask(owner));
    let survivors = |gone: &Option<(Vec<bool>, usize, f64)>| gone.as_ref().map(|(keep, ..)| faces_where(m_in, |f| keep[f]));
    let mut gone = mask(plan.map(|p| &p.owner[..]));
    // a plan needs faces that follow the model's edge: without any the budget goes to the planned parts alone
    let kept = |f: usize| gone.as_ref().is_none_or(|(keep, ..)| keep[f]);
    let plan = plan.filter(|p| (0..m_in.n_faces()).any(|f| p.owner[f] == 0 && kept(f)));
    if plan.is_none() {
        gone = mask(None);
    }
    let n_surv = gone.as_ref().map_or(m_in.n_faces(), |(keep, ..)| keep.iter().filter(|&&k| k).count());

    let pre_n = match (p.predecimate, p.target_faces) {
        (Some(n), _) => n,
        (None, Some(t)) => (4 * t).clamp(2_000, (2 * t).max(120_000)),
        (None, None) => 0,
    };
    let predecimated = |m: &TriMesh| {
        let (mut d, st) = crate::decimate::decimate(
            m,
            &DecimateParams {
                target_faces: pre_n,
                crease_deg: p.feature_angle,
                max_normal_turn_deg: p.max_normal_turn_deg.unwrap_or(60.0),
                // FYM-D4: the length tie order was measured here too and failed the owner's rule (P12 x {5000, 1500}:
                // 2 W / 18 T / 4 L, worst -0.62 dB): the guarded pre-decimation keeps the legacy order
                ..Default::default()
            },
        );
        d.split_pinch_vertices();
        (d, st)
    };
    // with a plan (memory): the survivors are not copied out beside the decimation of the rest
    let mut surv_owned = if plan.is_none() { survivors(&gone) } else { None };
    let pre = (pre_n > 0 && n_surv > pre_n).then(|| {
        #[cfg(test)]
        crate::bvh::live::mark();
        match plan {
            None => predecimated(surv_owned.as_ref().unwrap_or(m_in)),
            Some(plan) => predecimated(&faces_where(m_in, |f| plan.owner[f] == 0 && gone.as_ref().is_none_or(|(keep, ..)| keep[f]))),
        }
    });
    if plan.is_some() {
        surv_owned = survivors(&gone);
    }
    let m_surv: &TriMesh = surv_owned.as_ref().unwrap_or(m_in);

    // the bound edges are indexed by the input's vertices: they hold for a run on those vertices only
    let mut bound_fs = precomputed_features
        .filter(|_| pinch_split == 0 && pre.is_none() && repair_stats.is_none() && gone.is_none());
    let run = |work: &TriMesh, sizing: Option<(&PartPlan, &[u32])>, surface: &TriMesh, bound_fs: Option<&crate::features::FeatureSet>| {
        // FYM-FIX318 (memory): built after the pre-decimation (which does not use it) and dropped after the last
        // projection, so it is never alive beside the decimation heap or the input trees of the checks below
        #[cfg(test)]
        let started = std::time::Instant::now();
        let surf_ref = Bvh::from_mesh(surface);
        let done = guarded_run(work, p, sizing, &fmode, bound_fs, g, &surf_ref);
        #[cfg(test)]
        fix346b_tests::RUNS.with_borrow_mut(|r| r.push((started.elapsed().as_secs_f64(), work.n_faces())));
        done
    };
    let pre_stats = |out: &TriMesh| {
        pre.as_ref().map(|(_, st)| DecimateStats { faces_in: n_surv, faces_out: out.n_faces(), ..st.clone() })
    };
    let limit = p.target_faces.map_or(usize::MAX, |t| ((t as f64) * (1.0 + OVER_BUDGET_TOL) + 1e-9).floor() as usize);
    let (mut done, mut predecimate);
    match plan {
        None => {
            let work = pre.as_ref().map_or(m_surv, |(d, _)| d);
            done = run(work, None, m_surv, bound_fs)?;
            predecimate = pre_stats(work);
        }
        Some(plan) => {
            let joined = pre.as_ref().map(|(rest, _)| plan.join_pre(rest, |_| true));
            let (work, owner) = match &joined {
                Some((m, own)) => (m, own.clone()),
                None => {
                    let kept = |f: &usize| gone.as_ref().is_none_or(|(keep, ..)| keep[*f]);
                    (m_surv, (0..m_in.n_faces()).filter(kept).map(|f| plan.owner[f]).collect())
                }
            };
            done = run(work, Some((plan, &owner)), m_surv, bound_fs)?;
            predecimate = pre_stats(work);
            let starved = held(&done.out.owner) > plan.reserve().0;
            if starved || done.out.mesh.n_faces() > limit {
                let plain_gone = mask(None);
                let plain_surv = survivors(&plain_gone);
                let surface = plain_surv.as_ref().unwrap_or(m_in);
                // the planned parts that the retirement keeps without the plan
                let mut stay = vec![false; plan.len() + 1];
                for (f, &c) in plan.owner.iter().enumerate() {
                    stay[c as usize] |= plain_gone.as_ref().is_none_or(|(keep, ..)| keep[f]);
                }
                let rejoined = pre.as_ref().filter(|_| surface.n_faces() > pre_n).map(|(rest, _)| plan.join_pre(rest, |c| stay[c as usize]).0);
                let work = rejoined.as_ref().unwrap_or(surface);
                // a retirement that drops a part renumbers the vertices
                let plain_fs = bound_fs.filter(|_| plain_gone.is_none());
                let plain = run(work, None, surface, plain_fs)?;
                if starved || plain.out.mesh.n_faces() < done.out.mesh.n_faces() {
                    predecimate = rejoined.as_ref().and_then(pre_stats).map(|st| DecimateStats { faces_in: surface.n_faces(), ..st });
                    done = plain;
                    gone = plain_gone;
                    bound_fs = plain_fs;
                }
            }
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    if let (Some((_, n, _)), Some(t)) = (&gone, p.target_faces) {
        log(&format!("note: retired {n} sub-resolution component(s) below budget {t}"));
    }
    if precomputed_features.is_some() && bound_fs.is_none() {
        log("warning: the bound features slot is not used: input repair / pinch split / component retirement / pre-decimation changed vertex indices, so the remesher detects its own features");
    }
    // FYM-F1-style test hook (debug builds only): reverse the whole output so a test can prove the guard fires
    #[cfg(debug_assertions)]
    if p.orientation_guard && std::env::var_os("FYMESHER_DEBUG_TEST_INVERT_OUTPUT").is_some_and(|v| !v.is_empty()) {
        for t in done.out.mesh.triangles.iter_mut() {
            t.swap(1, 2);
        }
    }
    let mesh = done.out.mesh;
    let orientation = p.orientation_guard.then(|| {
        let mut c = crate::shell_orient::orientation_check(m_in, &mesh);
        c.repair_shells_reoriented = reoriented;
        c
    });
    let distance_to_input = crate::metrics::distance(m_in, &mesh);
    let (keep, components_retired, retired_area_share) = match gone {
        Some((keep, n, share)) => (Some(keep), n, share),
        None => (None, 0, 0.0),
    };
    let out = RemeshOut {
        mesh,
        target_edge: done.budget_runs[0].0,
        seconds,
        pinch_vertices_split: pinch_split,
        budget_runs: done.budget_runs,
        predecimate,
        stats: done.out.stats,
        distance_to_input,
        repair: repair_stats,
        components_retired,
        retired_area_share,
        qem_trimmed: done.qem_trimmed,
        orientation,
        flattened: None,
        shrunk: Vec::new(),
    };
    Ok((out, keep))
}

/// What [`guarded_run`] ends with.
struct GuardedRun {
    out: Held,
    /// (edge, faces) of every run, in order
    budget_runs: Vec<(f64, usize)>,
    qem_trimmed: bool,
}

/// The remesh, the budget controller and the final trim of [`remesh_budgeted_guarded`] on the prepared mesh `m_work`.
fn guarded_run(
    m_work: &TriMesh,
    p: &RemeshBudget,
    plan: Option<(&PartPlan, &[u32])>,
    fmode: &FeatureMode,
    bound_fs: Option<&crate::features::FeatureSet>,
    g: Option<&Guides>,
    surf_ref: &Bvh,
) -> Result<GuardedRun> {
    let max_turn = p.max_normal_turn_deg.unwrap_or(60.0);
    let smooth_w = p.smoothing.unwrap_or(0.5);
    let l0 = match (p.target_edge, p.target_faces) {
        (Some(l), _) => l,
        (None, Some(n)) => start_edge(m_work, n, plan),
        _ => p.target_rel.unwrap_or(0.01) * m_work.bbox_diag(),
    };
    let base_params = IsotropicParams {
        target_edge: l0,
        iterations: p.iterations,
        feature_angle_deg: p.feature_angle,
        smoothing: smooth_w,
        project: true,
        features: fmode.clone(),
        guarded: true,
        max_normal_turn_deg: max_turn,
        min_angle_deg: p.min_angle_deg,
        part_sizing: p.target_edge.is_none() && p.target_faces.is_none(),
    };
    let mut out = remesh_held(m_work, Some(surf_ref), &base_params, plan, g, bound_fs)?;
    let mut budget_runs = vec![(l0, out.mesh.n_faces())];
    let mut cur_l = l0;

    if let Some(t) = p.target_faces {
        let tf = t as f64;
        let in_band = |f: usize| {
            let r = f as f64 / tf;
            (0.92..=1.05).contains(&r)
        };
        let err_of = |f: usize| ((f.max(1) as f64) / tf).ln().abs();
        let mut best = out.clone();
        let mut best_l = cur_l;
        let mut best_err = err_of(out.mesh.n_faces());
        let mut l_lo: Option<(f64, usize)> = None; // f > t (edge too short)
        let mut l_hi: Option<(f64, usize)> = None; // f < t (edge too long)
        let mut lo_stale: usize = 0;
        let mut hi_stale: usize = 0;
        let l_min = 0.20 * l0;
        let l_max = 3.0 * l0;
        let warm_iters = if p.iterations == 0 { 0 } else { p.iterations.clamp(3, 6) };

        for _ in 0..p.budget_iterations {
            let cur_f = out.mesh.n_faces();
            if in_band(cur_f) {
                break;
            }
            if cur_f > t {
                if l_lo.is_none_or(|(ll, _)| cur_l > ll) {
                    l_lo = Some((cur_l, cur_f));
                    lo_stale = 0;
                }
                if l_hi.is_some() {
                    hi_stale += 1;
                }
            } else {
                if l_hi.is_none_or(|(lh, _)| cur_l < lh) {
                    l_hi = Some((cur_l, cur_f));
                    hi_stale = 0;
                }
                if l_lo.is_some() {
                    lo_stale += 1;
                }
            }
            // Drop stale non-equilibrated bracket end (Illinois-style escape from Run-0 overshoot).
            if lo_stale >= 2 && cur_f < t {
                l_lo = None;
                lo_stale = 0;
            } else if hi_stale >= 2 && cur_f > t {
                l_hi = None;
                hi_stale = 0;
            }

            let next_l = match (l_lo, l_hi) {
                (Some((ll, fl)), Some((lh, fh))) if lh > ll && fl > fh => {
                    let frac = if lo_stale >= 1 || hi_stale >= 1 {
                        0.5
                    } else {
                        (((fl as f64).ln() - tf.ln()) / ((fl as f64).ln() - (fh as f64).ln())).clamp(0.25, 0.75)
                    };
                    (ll.ln() + frac * (lh.ln() - ll.ln())).exp().clamp(l_min, l_max)
                }
                _ => {
                    let ratio = steered_ratio(&out, t);
                    let mult = ratio.sqrt().clamp(0.6, 1.8);
                    (cur_l * mult).clamp(l_min, l_max)
                }
            };
            if (next_l - cur_l).abs() <= 1e-4 * cur_l {
                break;
            }
            let p_warm = IsotropicParams {
                target_edge: next_l,
                iterations: warm_iters,
                ..base_params.clone()
            };
            let warm = plan.map(|(p, _)| (p, &out.owner[..]));
            let o2 = remesh_held(&out.mesh, Some(surf_ref), &p_warm, warm, g, None)?;
            let f2 = o2.mesh.n_faces();
            budget_runs.push((next_l, f2));
            let stalled = next_l >= 1.15 * cur_l && f2 > t && (f2 as f64) > 0.97 * (cur_f as f64);
            let e2 = err_of(f2);
            if e2 < best_err {
                best_err = e2;
                best = o2.clone();
                best_l = next_l;
            }
            out = o2;
            cur_l = next_l;
            if stalled {
                break;
            }
        }
        out = best;
        cur_l = best_l;
    }

    let mut qem_trimmed = false;
    if let Some(t) = p.target_faces {
        if p.qem_trim && out.mesh.n_faces() > ((t as f64) * 1.05).ceil() as usize {
            // the planned parts are within their reserve already ([`remesh_held`]): the rest is trimmed to what is left
            let parted = plan.map(|_| split(&out.mesh, &out.owner));
            let (rest, parts) = parted.as_ref().map_or((&out.mesh, &[][..]), |(r, p)| (r, &p[..]));
            let taken = held(&out.owner);
            let first = DecimateParams {
                target_faces: t.saturating_sub(taken).max(1),
                crease_deg: p.feature_angle,
                crease_weight: 100.0,
                max_normal_turn_deg: max_turn.min(55.0),
                min_angle_deg: p.min_angle_deg.max(5.0),
                ..Default::default()
            };
            let (mut trimmed, _) = crate::decimate::decimate(rest, &first);
            if trimmed.n_faces() + taken > ((t as f64) * 1.10).ceil() as usize {
                let again = DecimateParams { max_normal_turn_deg: max_turn, min_angle_deg: 0.0, ..first };
                (trimmed, _) = crate::decimate::decimate(&trimmed, &again);
            }
            let (mut trimmed, owner) = join(&trimmed, parts.iter().map(|(c, m)| (*c, m)));
            trimmed.split_pinch_vertices();
            // no face is added, dropped or moved to another part from here on: `owner` stays right
            trimmed = crate::remesh::isotropic::polish_guarded_with_ref(
                &trimmed,
                surf_ref,
                cur_l,
                p.feature_angle,
                max_turn,
                p.min_angle_deg,
                2,
            );
            budget_runs.push((cur_l, trimmed.n_faces()));
            out.stats.output_faces = trimmed.n_faces();
            out.stats.output_vertices = trimmed.n_verts();
            out.owner = if plan.is_some() { owner } else { Vec::new() };
            out.mesh = trimmed;
            qem_trimmed = true;
        }
    }
    Ok(GuardedRun { out, budget_runs, qem_trimmed })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn join(parts: &[TriMesh]) -> TriMesh {
        let mut m = TriMesh::new(Vec::new(), Vec::new());
        for p in parts {
            let off = m.positions.len() as u32;
            m.positions.extend(&p.positions);
            m.triangles.extend(p.triangles.iter().map(|t| t.map(|v| v + off)));
        }
        m
    }

    /// FYM-FIX312b: retiring 100 open crumbs must not hide one solid part that went missing: identity, not count.
    #[test]
    fn retired_crumbs_do_not_name_a_lost_part_that_was_not_retired() {
        let big = crate::primitives::icosphere(1.0, 3);
        let mut small = crate::primitives::icosphere(0.15, 2);
        small.positions.iter_mut().for_each(|p| p[0] += 3.0);
        let mut parts = vec![big.clone(), small];
        for k in 0..100 {
            let (x, y) = (5.0 + 0.2 * (k % 10) as f64, 0.2 * (k / 10) as f64);
            parts.push(TriMesh::new(vec![[x, y, 0.0], [x + 0.01, y, 0.0], [x, y + 0.01, 0.0]], vec![[0, 1, 2]]));
        }
        let m = join(&parts);
        let flat_ref = FlatRef::of(&m);
        // the output lacks the small sphere; at 1000 faces only the crumbs are retired, at 20 the sphere is too
        for (tf, retired, unretired) in [(1000, 100, 1), (20, 101, 0)] {
            let (keep, count, _) = retirement_mask(&m, tf).unwrap();
            assert_eq!(count, retired);
            let f = flat_ref.lost(&big, Some(&keep), &m).unwrap();
            assert_eq!((f.count, f.unretired, f.refused()), (1, unretired, false), "target {tf}");
            assert_eq!(f.named_by_retirement(), unretired == 0, "target {tf}");
        }
    }
}

#[cfg(test)]
mod fix346b_tests {
    use super::*;
    use crate::remesh::part_plan::tests::perforated;

    thread_local! {
        /// (seconds, faces of the working mesh) of every guarded run of this thread
        pub(super) static RUNS: std::cell::RefCell<Vec<(f64, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// A plate with 144 holes (its topology keeps it above 700 faces) and a ball of radius `r` that a budget sizes.
    fn plate_and_ball(r: f64) -> TriMesh {
        let mut ball = crate::primitives::icosphere(r, 3);
        ball.positions.iter_mut().for_each(|p| p[0] += 1.5);
        let mut m = join(&perforated(12, 2, 1.0), std::iter::once((0, &ball))).0;
        m.remove_unreferenced();
        m
    }

    fn guarded(m: &TriMesh, t: usize, predecimate: Option<usize>, plan: Option<&PartPlan>) -> (RemeshOut, Option<Vec<bool>>) {
        let p = RemeshBudget {
            target_faces: Some(t),
            iterations: 5,
            predecimate,
            guarded: true,
            min_angle_deg: 5.0,
            qem_trim: true,
            ..Default::default()
        };
        remesh_budgeted_guarded(m, &p, plan, FeatureMode::Voting(Default::default()), None, None, 0, None, 0, &|_| {}).unwrap()
    }

    /// The budget is too small for the plate and the sized ball: the run without sizing is taken. When the retirement
    /// drops the ball, it is the very run an unplanned model gets, though the pre-decimated plate is reused.
    #[test]
    fn fix346b_a_sized_run_over_budget_falls_back_to_the_unsized_one() {
        let m = plate_and_ball(0.02);
        for predecimate in [None, Some(1200), Some(0)] {
            let plan = PartPlan::of(&m, 720, 35.0).expect("the ball is planned");
            let (plain, plain_keep) = guarded(&m, 720, predecimate, None);
            let (sized, keep) = guarded(&m, 720, predecimate, Some(&plan));
            assert_eq!(sized.components_retired, 1, "{predecimate:?}: the fixture must fall back");
            assert_eq!(sized.predecimate.is_some(), predecimate != Some(0), "{predecimate:?}: the plate is above the pre-decimation");
            assert_eq!((&sized.mesh.positions, &sized.mesh.triangles), (&plain.mesh.positions, &plain.mesh.triangles), "{predecimate:?}");
            assert_eq!((sized.budget_runs, keep), (plain.budget_runs, plain_keep), "{predecimate:?}");
            assert_eq!(sized.retired_area_share, plain.retired_area_share);
        }
    }

    /// REV-FIX346b finding 1: the fallback retires the ball, whose vertices come first, so every plate vertex is
    /// renumbered: the bound feature edges must not be read with their old numbers.
    #[test]
    fn fix346c_the_fallback_drops_bound_features_when_its_retirement_renumbers_the_vertices() {
        let mut ball = crate::primitives::icosphere(0.02, 3);
        ball.positions.iter_mut().for_each(|p| p[0] += 1.5);
        let mut plate = perforated(12, 2, 1.0);
        plate.remove_unreferenced();
        let m = join(&ball, std::iter::once((0, &plate))).0;
        // only edges whose stale numbers stay in range: the others would make the remesher drop the whole set
        let mut fs = crate::features::detect_features(&m, 35.0);
        fs.edges.retain(|&(a, b)| (a.max(b) as usize) < plate.n_verts());
        assert!(!fs.edges.is_empty());
        let plan = PartPlan::of(&m, 720, 35.0).expect("the ball is planned");
        let run = |plan: Option<&PartPlan>| {
            let p = RemeshBudget {
                target_faces: Some(720),
                iterations: 5,
                predecimate: Some(0),
                guarded: true,
                min_angle_deg: 5.0,
                qem_trim: true,
                ..Default::default()
            };
            let logs = std::cell::RefCell::new(Vec::new());
            let log = |s: &str| logs.borrow_mut().push(s.to_string());
            let fmode = FeatureMode::Voting(Default::default());
            RUNS.take();
            let (out, keep) = remesh_budgeted_guarded(&m, &p, plan, fmode, Some(&fs), None, 0, None, 0, &log).unwrap();
            (out, keep, logs.into_inner(), RUNS.take().len())
        };
        let (plain, plain_keep, plain_logs, _) = run(None);
        let (sized, keep, logs, runs) = run(Some(&plan));
        assert_eq!((runs, sized.components_retired), (2, 1), "the fixture must fall back");
        assert_eq!((&sized.mesh.positions, &sized.mesh.triangles), (&plain.mesh.positions, &plain.mesh.triangles));
        assert_eq!((sized.budget_runs, keep), (plain.budget_runs, plain_keep));
        assert_eq!(logs, plain_logs, "the warning about the bound features speaks for the adopted run");
        assert!(logs.iter().any(|l| l.contains("bound features slot is not used")), "{logs:?}");
    }

    /// The same where the retirement would keep the ball: the reused pre-decimated parts meet the budget as well.
    #[test]
    fn fix346b_the_fallback_reuses_the_predecimated_parts_it_keeps() {
        let m = plate_and_ball(0.04);
        let plan = PartPlan::of(&m, 720, 35.0).expect("the ball is planned");
        let plain = guarded(&m, 720, Some(1200), None).0;
        RUNS.take();
        let sized = guarded(&m, 720, Some(1200), Some(&plan)).0;
        let runs = RUNS.take();
        assert_eq!(runs.len(), 2, "the fixture must fall back: {runs:?}");
        // the second run starts from the pre-decimated plate and ball, not from the input
        assert!(runs[1].1 < m.n_faces() / 2, "{runs:?} of {}", m.n_faces());
        // one clock over both runs
        assert!(sized.seconds >= runs[0].0 + runs[1].0, "{} {runs:?}", sized.seconds);
        assert_eq!((plain.components_retired, sized.components_retired), (0, 0));
        assert!(plain.mesh.n_faces() <= 792 && sized.mesh.n_faces() <= 792, "{} {}", plain.mesh.n_faces(), sized.mesh.n_faces());
        let kept = |o: &RemeshOut| o.mesh.area() / m.area();
        assert!((kept(&plain) - kept(&sized)).abs() < 0.02, "{} {}", kept(&plain), kept(&sized));
    }
}

#[cfg(test)]
mod fix334_tests {
    use super::*;

    /// FYM-FIX346: a vanished part stays named when the part count does not show it (another part split).
    #[test]
    fn fix346_a_vanished_part_is_not_hidden_by_the_part_count() {
        let gone = ShrunkPart { part: 2, input_parts: 3, faces: 80, center: [0.0; 3], area_ratio: 0.0 };
        let mut counted = vec![gone];
        drop_counted_vanished(&mut counted, 2);
        assert!(counted.is_empty());
        let mut hidden = vec![gone];
        drop_counted_vanished(&mut hidden, 3);
        assert_eq!(hidden, vec![gone]);
    }

    /// FYM-FIX334 (FIX331 review, finding 2): naming one vanished part must not hide another that vanished unnamed.
    #[test]
    fn fix334_a_named_vanished_part_does_not_hide_an_unnamed_one() {
        let big = crate::primitives::icosphere(1.0, 3);
        let mut m = big.clone();
        // two open triangles far apart, both absent from the output; only the first has been named
        for x in [3.0, 5.0] {
            let at = m.positions.len() as u32;
            m.positions.extend([[x, 0.0, 0.0], [x + 0.1, 0.0, 0.0], [x, 0.1, 0.0]]);
            m.triangles.push([at, at + 1, at + 2]);
        }
        let mut named = vec![false; m.n_faces()];
        named[big.n_faces()] = true;
        let got = shrunk_parts(&m, &big, &named);
        assert_eq!(got.len(), 1, "{got:?}");
        assert!(got[0].center[0] > 4.0 && got[0].area_ratio == 0.0, "{got:?}");
    }
}

#[cfg(test)]
mod fix318_tests {
    use super::*;
    use crate::bvh::live;

    /// One big sphere (20 480 faces) plus 200 tiny closed tetrahedra: the legacy loop cannot go below 4 faces per tet,
    /// so it overshoots a budget of 400; the guarded recovery retires the tets and is adopted.
    fn sphere_and_debris() -> TriMesh {
        let mut m = crate::primitives::icosphere(1.0, 5);
        for i in 0..200u32 {
            let o = [3.0 + 0.1 * (i % 20) as f64, 0.1 * (i / 20) as f64, 0.0];
            let h = 0.002;
            let base = m.positions.len() as u32;
            m.positions.extend([o, [o[0] + h, o[1], o[2]], [o[0], o[1] + h, o[2]], [o[0], o[1], o[2] + h]]);
            m.triangles.extend([[0u32, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]].map(|t| t.map(|v| v + base)));
        }
        m
    }

    #[test]
    fn fix318_f1_recovery_holds_one_input_sized_bvh_at_a_time() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            let m = sphere_and_debris();
            let n = m.n_faces();
            let p = RemeshBudget {
                target_edge: None,
                target_faces: Some(400),
                target_rel: None,
                iterations: 5,
                feature_angle: 35.0,
                features: "voting".into(),
                predecimate: None,
                budget_iterations: 3,
                guarded: false,
                smoothing: None,
                max_normal_turn_deg: None,
                min_angle_deg: 0.0,
                repair_input: false,
                qem_trim: false,
                orientation_guard: false,
            };
            live::reset();
            let (_, rec) = remesh_budgeted_with_recovery(m, &p, ("voting", 35.0), None, || Ok(None), &|_| {}).unwrap();
            let rec = rec.expect("the legacy loop must overshoot");
            assert!(rec.adopted, "{rec:?}");
            assert_eq!(live::marked(), Some(0), "BVH primitives live when the recovery decimation starts");
            let high = live::high_water();
            assert!(high * 10 <= n * 11, "high-water {high} BVH primitives for {n} input faces");
        });
    }
}
