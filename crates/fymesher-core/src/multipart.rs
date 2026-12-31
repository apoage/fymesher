//! Multi-part game-prop preparation and budgeted decimation (FYM-D1).
//!
//! Chains four published, deterministic building blocks for multi-part open/non-manifold props:
//! 1. **Hidden-component cull** ([`cull_hidden_components`]): removes edge-connected components whose visible area
//!    share (from [`crate::Visibility`]) falls below `min_vis_area_share`, keeping partly visible components whole
//!    and always protecting the `keep_largest` most-visible components.
//! 2. **Budget-tied crumb / island drop** ([`drop_crumbs`]): removes components too small to survive at
//!    `target_faces` — either because their bounding-box diagonal falls below the budget-derived equilateral target
//!    edge scale (`min_diag_edges * L_target`, or an explicit screen-pixel floor `min_px / screen_px * D`) or because
//!    their proportional visible-area budget share falls below the tetra-class floor `min_component_tris`; never drops
//!    the `keep_largest` components.
//! 3. **Per-component visible-area budget allocation** ([`allocate_budgets`]): splits `target_faces` across surviving
//!    components by visible area via exact capped water-filling with largest-remainder rounding, guaranteeing every
//!    kept component at least `min(n_faces, min_component_tris)` triangles (retiring excess components to rule 2 if
//!    floors exceed `target_faces`).
//! 4. **Per-component visibility-weighted QEM with staged stall recovery** ([`decimate_multipart`]): runs
//!    [`crate::decimate::try_decimate_detailed`] independently per component (deterministically across thread counts)
//!    with staged stall recovery (Garland & Heckbert 1997 boundary quadrics + vertex-pair contraction, Popovic & Hoppe
//!    1997 fold/duplicate cleanup) engaging only on individual components where strict pass-1 QEM stalled.

#![warn(missing_docs)]

use std::collections::HashSet;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bounds::{check_params, MAX_FACES};
use crate::decimate::{try_decimate_detailed, DecimateDetail, DecimateParams, DecimateStats, RecoveryReport, RefusalCounts};
use crate::edges::{self, EdgeTable};
use crate::math::dist;
use crate::mesh::{ekey, TriMesh};
use crate::modules::decimate_vis::{
    visibility_weight, DEFAULT_VIS_HIGH, DEFAULT_VIS_LOW, DEFAULT_W_FLOOR, MIN_W_FLOOR,
};
use crate::visibility::Visibility;
use crate::{Error, Result};

/// Default per-face visibility threshold (`score >= 0.05`, matching `HIDDEN_THRESHOLDS[1]` and `bench-score`).
pub const DEFAULT_FACE_VIS_THRESHOLD: f64 = 0.05;
/// Default minimum visible-area share for a component to survive [`cull_hidden_components`].
pub const DEFAULT_MIN_VIS_AREA_SHARE: f64 = 0.15;
/// Default tetra-class minimum triangle floor per surviving component.
pub const DEFAULT_MIN_COMPONENT_TRIS: usize = 6;
/// Default component diagonal floor as a multiple of target equilateral edge length `L_target`.
pub const DEFAULT_MIN_DIAG_EDGES: f64 = 0.75;
/// Default reference viewport height in pixels for optional `min_px` crumb culling.
pub const DEFAULT_SCREEN_PX: f64 = 512.0;
/// Default maximum normal turn (degrees) in stall-recovery passes 2-3 (strictly avoids inversion).
pub const DEFAULT_STALL_MAX_NORMAL_TURN_DEG: f64 = 89.0;

/// Whether face visibility score `s` counts as visible under `threshold` (`s > 0` when `threshold == 0`, else `s >= threshold`).
#[inline]
pub fn face_is_visible(score: f32, threshold: f64) -> bool {
    if threshold <= 0.0 {
        score > 0.0
    } else {
        (score as f64) >= threshold
    }
}

/// Summary statistics of one edge-connected component of a [`TriMesh`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct ComponentInfo {
    /// Component id in [`edges::face_components`] order (0 = largest by face count, ties by smallest face).
    pub id: usize,
    /// Number of triangles in the component.
    pub n_faces: usize,
    /// Total surface area of the component.
    pub area: f64,
    /// Area of faces in the component with `face_is_visible(score, face_vis_threshold)`.
    pub vis_area: f64,
    /// Sum of `area[f] * score[f]` across faces of the component.
    pub weighted_vis_area: f64,
    /// `vis_area / area` (`0.0` when `area == 0.0`).
    pub vis_area_share: f64,
    /// `weighted_vis_area / area` (`0.0` when `area == 0.0`).
    pub mean_vis_score: f64,
    /// Axis-aligned bounding-box diagonal of vertices referenced by this component.
    pub bbox_diag: f64,
    /// `bbox_diag / model_bbox_diag` (`0.0` when `model_bbox_diag == 0.0`).
    pub diag_rel: f64,
    /// Number of boundary edges (`degree == 1`) in this component.
    pub boundary_edges: usize,
    /// Number of non-manifold edges (`degree > 2`) in this component.
    pub nonmanifold_edges: usize,
}

/// Validate `vis` score length and values against `m`.
pub fn validate_visibility(who: &str, m: &TriMesh, vis: &Visibility) -> Result<()> {
    let nf = m.n_faces();
    if vis.score.len() != nf {
        return Err(Error::Invalid(format!(
            "{who}: stale or mismatched visibility: {} face scores for {nf} mesh faces",
            vis.score.len()
        )));
    }
    if let Some((i, &s)) = vis.score.iter().enumerate().find(|(_, &s)| !(s.is_finite() && s >= 0.0)) {
        return Err(Error::Invalid(format!(
            "{who}: visibility score[{i}] = {s} must be finite and >= 0"
        )));
    }
    Ok(())
}

/// Compute edge-connected component labels (`len == m.n_faces()`) and per-component [`ComponentInfo`].
///
/// Deterministic: uses [`EdgeTable::build`] and [`edges::face_components`], summing in face order.
pub fn analyze_components(
    m: &TriMesh,
    vis: Option<&Visibility>,
    face_vis_threshold: f64,
) -> (Vec<u32>, Vec<ComponentInfo>) {
    let nf = m.n_faces();
    if nf == 0 {
        return (Vec::new(), Vec::new());
    }
    let et = EdgeTable::build(&m.triangles);
    let (mut lab, mut sizes) = edges::face_components(&m.triangles, &et, |f| {
        let t = m.triangles[f];
        t[0] != t[1] && t[1] != t[2] && t[0] != t[2]
    });
    // Assign any degenerate triangles (skipped by EdgeTable) to their own trailing singleton components so every
    // face has a valid label in `0..sizes.len()`.
    for l in &mut lab {
        if *l == u32::MAX {
            let cid = sizes.len() as u32;
            *l = cid;
            sizes.push(1);
        }
    }
    let nc = sizes.len();
    let model_diag = m.bbox_diag();
    let mut lo = vec![[f64::INFINITY; 3]; nc];
    let mut hi = vec![[f64::NEG_INFINITY; 3]; nc];
    let mut infos: Vec<ComponentInfo> = (0..nc)
        .map(|id| ComponentInfo { id, n_faces: sizes[id], ..Default::default() })
        .collect();

    for (f, t) in m.triangles.iter().enumerate() {
        let c = lab[f] as usize;
        let a = m.face_area(f);
        let info = &mut infos[c];
        info.area += a;
        if let Some(v) = vis {
            let s = v.score[f];
            if face_is_visible(s, face_vis_threshold) {
                info.vis_area += a;
            }
            info.weighted_vis_area += a * s as f64;
        } else {
            info.vis_area += a;
            info.weighted_vis_area += a;
        }
        for &vid in t {
            let p = m.positions[vid as usize];
            for k in 0..3 {
                lo[c][k] = lo[c][k].min(p[k]);
                hi[c][k] = hi[c][k].max(p[k]);
            }
        }
    }
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.is_empty() {
            continue;
        }
        let c = lab[(s[0] >> 2) as usize] as usize;
        if s.len() == 1 {
            infos[c].boundary_edges += 1;
        } else if s.len() > 2 {
            infos[c].nonmanifold_edges += 1;
        }
    }
    for c in 0..nc {
        let info = &mut infos[c];
        if info.area > 0.0 {
            info.vis_area_share = info.vis_area / info.area;
            info.mean_vis_score = info.weighted_vis_area / info.area;
        }
        if lo[c][0].is_finite() {
            info.bbox_diag = dist(lo[c], hi[c]);
            info.diag_rel = if model_diag > 0.0 { info.bbox_diag / model_diag } else { 0.0 };
        }
    }
    (lab, infos)
}

/// Filter `m` (and optionally `vis`) to the faces where `keep_face[f]` is true, preserving original face order.
pub fn filter_mesh_and_vis(
    m: &TriMesh,
    vis: Option<&Visibility>,
    keep_face: &[bool],
) -> (TriMesh, Option<Visibility>) {
    let kept_tris: Vec<[u32; 3]> = m
        .triangles
        .iter()
        .enumerate()
        .filter(|(f, _)| keep_face[*f])
        .map(|(_, &t)| t)
        .collect();
    let mut out = TriMesh::new(m.positions.clone(), kept_tris);
    out.remove_unreferenced();

    let out_vis = vis.map(|v| {
        let mut score = Vec::with_capacity(out.n_faces());
        let mut outer = Vec::with_capacity(out.n_faces());
        let mut inner = Vec::with_capacity(out.n_faces());
        let has_outer = v.outer.len() == m.n_faces();
        let has_inner = v.inner.len() == m.n_faces();
        for (f, &k) in keep_face.iter().enumerate() {
            if k {
                score.push(v.score[f]);
                if has_outer {
                    outer.push(v.outer[f]);
                }
                if has_inner {
                    inner.push(v.inner[f]);
                }
            }
        }
        let degenerate_faces = (0..out.n_faces()).filter(|&f| out.face_area(f) == 0.0).count();
        Visibility {
            score,
            outer,
            inner,
            directions: v.directions,
            views_per_side_max: v.views_per_side_max,
            degenerate_faces,
            ground_faces: 0,
            eps: v.eps,
            eps_relative: v.eps_relative,
            ray_slack: v.ray_slack,
        }
    });
    (out, out_vis)
}

/// Return a boolean mask of the top `keep_largest` components ranked by `(vis_area desc, area desc, n_faces desc, id asc)`.
fn protected_mask(comps: &[ComponentInfo], keep_largest: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..comps.len()).collect();
    order.sort_by(|&a, &b| {
        comps[b]
            .vis_area
            .total_cmp(&comps[a].vis_area)
            .then(comps[b].area.total_cmp(&comps[a].area))
            .then(comps[b].n_faces.cmp(&comps[a].n_faces))
            .then(a.cmp(&b))
    });
    let mut prot = vec![false; comps.len()];
    for &c in order.iter().take(keep_largest.min(comps.len())) {
        prot[c] = true;
    }
    prot
}

// ------------------------------------------------------------------------------------------------ 1. Hidden-component cull

/// Parameters of [`cull_hidden_components`] and `cull.hidden_components`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CullHiddenParams {
    /// Drop any non-protected component whose visible area share (`vis_area / area`) is strictly below this threshold
    /// (`0.0..=1.0`, default `0.15`; `0.0` disables culling).
    pub min_vis_area_share: f64,
    /// Per-face visibility score threshold used to classify a face as visible (`0.0..=1.0`, default `0.05`;
    /// `0.0` means `score > 0.0`).
    pub face_vis_threshold: f64,
    /// Always protect at least this many most-visible components from culling (`1..=1024`, default `1`).
    pub keep_largest: usize,
}

impl Default for CullHiddenParams {
    fn default() -> Self {
        CullHiddenParams {
            min_vis_area_share: DEFAULT_MIN_VIS_AREA_SHARE,
            face_vis_threshold: DEFAULT_FACE_VIS_THRESHOLD,
            keep_largest: 1,
        }
    }
}

impl CullHiddenParams {
    /// Validate scalar ranges and `fymesher_core::bounds`.
    pub fn validate(&self, who: &str) -> Result<()> {
        let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{who}: params: {f} {msg}")));
        if !(self.min_vis_area_share.is_finite() && (0.0..=1.0).contains(&self.min_vis_area_share)) {
            return bad("min_vis_area_share", "must be finite and in 0..=1");
        }
        if !(self.face_vis_threshold.is_finite() && (0.0..=1.0).contains(&self.face_vis_threshold)) {
            return bad("face_vis_threshold", "must be finite and in 0..=1");
        }
        check_params(&format!("{who}: params"), self)
    }
}

/// Summary report emitted by [`cull_hidden_components`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct CullHiddenReport {
    /// Number of edge-connected components in the input mesh.
    pub components_in: usize,
    /// Number of edge-connected components surviving after culling.
    pub components_out: usize,
    /// Number of hidden components removed.
    pub dropped_components: usize,
    /// Total triangles removed across dropped components.
    pub dropped_tris: usize,
    /// Total surface area removed across dropped components.
    pub dropped_area: f64,
    /// Fraction of input surface area removed (`dropped_area / total_area`).
    pub dropped_area_share: f64,
    /// Total surface area of surviving components.
    pub kept_area: f64,
    /// Fraction of input visible area retained by surviving components.
    pub kept_vis_area_share: f64,
}

/// Remove edge-connected components whose visible area share falls below `params.min_vis_area_share`.
///
/// Partly visible components are kept whole. When zero components are dropped, the returned mesh and visibility are
/// clones of the input with identical vertex and face ordering.
pub fn cull_hidden_components(
    m: &TriMesh,
    vis: &Visibility,
    params: &CullHiddenParams,
) -> Result<(TriMesh, Visibility, CullHiddenReport)> {
    let (keep_face, rep) = cull_hidden_mask(m, vis, params)?;
    if rep.dropped_components == 0 {
        return Ok((m.clone(), vis.clone(), rep));
    }
    let (out, out_vis) = filter_mesh_and_vis(m, Some(vis), &keep_face);
    Ok((out, out_vis.expect("vis was Some"), rep))
}

/// FYM-A12: the decision of [`cull_hidden_components`] as a per-face keep mask (the attribute path filters its
/// per-corner tables with the same mask).
pub fn cull_hidden_mask(m: &TriMesh, vis: &Visibility, params: &CullHiddenParams) -> Result<(Vec<bool>, CullHiddenReport)> {
    params.validate("cull.hidden_components")?;
    crate::io::validate(m)?;
    validate_visibility("cull.hidden_components", m, vis)?;

    let (lab, comps) = analyze_components(m, Some(vis), params.face_vis_threshold);
    let prot = protected_mask(&comps, params.keep_largest);
    let total_area: f64 = comps.iter().map(|c| c.area).sum();
    let total_vis_area: f64 = comps.iter().map(|c| c.vis_area).sum();

    let mut keep_comp = vec![true; comps.len()];
    let mut rep = CullHiddenReport { components_in: comps.len(), ..Default::default() };
    for (c, info) in comps.iter().enumerate() {
        if !prot[c] && info.vis_area_share < params.min_vis_area_share {
            keep_comp[c] = false;
            rep.dropped_components += 1;
            rep.dropped_tris += info.n_faces;
            rep.dropped_area += info.area;
        }
    }
    rep.components_out = comps.len() - rep.dropped_components;
    rep.kept_area = (total_area - rep.dropped_area).max(0.0);
    rep.dropped_area_share = if total_area > 0.0 { rep.dropped_area / total_area } else { 0.0 };
    let kept_vis_area: f64 = comps
        .iter()
        .enumerate()
        .filter(|(c, _)| keep_comp[*c])
        .map(|(_, info)| info.vis_area)
        .sum();
    rep.kept_vis_area_share = if total_vis_area > 0.0 { kept_vis_area / total_vis_area } else { 1.0 };
    let keep_face: Vec<bool> = lab.iter().map(|&c| keep_comp[c as usize]).collect();
    Ok((keep_face, rep))
}

// ------------------------------------------------------------------------------------------------ 2. Crumb / island drop

/// Parameters of [`drop_crumbs`] and `cull.crumbs`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DropCrumbsParams {
    /// Target triangle budget used to derive `L_target` and per-component proportional shares (`1..=MAX_FACES`).
    pub target_faces: usize,
    /// Tetra-class minimum triangle floor per surviving component (`1..=10000`, default `6`). Components whose
    /// proportional visible-area budget share falls below this floor (when the mesh exceeds `target_faces`) are dropped.
    pub min_component_tris: usize,
    /// Bounding-box diagonal floor as a multiple of target equilateral edge length
    /// `L_target = sqrt(4 * A_vis / (sqrt(3) * target_faces))` (`>= 0`, default `0.75`; `0.0` disables diagonal drop).
    pub min_diag_edges: f64,
    /// Optional explicit screen-pixel diagonal floor (`d / D < min_px / screen_px`, `>= 0`, default `0.0` = off).
    pub min_px: f64,
    /// Reference viewport height in pixels for `min_px` (`> 0`, default `512.0`).
    pub screen_px: f64,
    /// Per-face visibility score threshold for visible area (`0.0..=1.0`, default `0.05`).
    pub face_vis_threshold: f64,
    /// Always protect at least this many most-visible components from culling (`1..=1024`, default `1`).
    pub keep_largest: usize,
}

impl Default for DropCrumbsParams {
    fn default() -> Self {
        DropCrumbsParams {
            target_faces: 50_000,
            min_component_tris: DEFAULT_MIN_COMPONENT_TRIS,
            min_diag_edges: DEFAULT_MIN_DIAG_EDGES,
            min_px: 0.0,
            screen_px: DEFAULT_SCREEN_PX,
            face_vis_threshold: DEFAULT_FACE_VIS_THRESHOLD,
            keep_largest: 1,
        }
    }
}

impl DropCrumbsParams {
    /// Validate scalar ranges and `fymesher_core::bounds`.
    pub fn validate(&self, who: &str) -> Result<()> {
        let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{who}: params: {f} {msg}")));
        if !(1..=MAX_FACES).contains(&self.target_faces) {
            return bad("target_faces", &format!("must be in 1..={MAX_FACES}, got {}", self.target_faces));
        }
        if !(self.min_diag_edges.is_finite() && (0.0..=1e6).contains(&self.min_diag_edges)) {
            return bad("min_diag_edges", "must be finite and in 0..=1e6");
        }
        if !(self.min_px.is_finite() && (0.0..=1e6).contains(&self.min_px)) {
            return bad("min_px", "must be finite and in 0..=1e6");
        }
        if !(self.screen_px.is_finite() && self.screen_px > 0.0 && self.screen_px <= 1e6) {
            return bad("screen_px", "must be finite and in (0, 1e6]");
        }
        if !(self.face_vis_threshold.is_finite() && (0.0..=1.0).contains(&self.face_vis_threshold)) {
            return bad("face_vis_threshold", "must be finite and in 0..=1");
        }
        check_params(&format!("{who}: params"), self)
    }
}

/// Summary report emitted by [`drop_crumbs`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct DropCrumbsReport {
    /// Number of edge-connected components in the input mesh.
    pub components_in: usize,
    /// Number of edge-connected components surviving after crumb drop.
    pub components_out: usize,
    /// Total components dropped (`dropped_by_diag + dropped_by_budget_floor`).
    pub dropped_components: usize,
    /// Components dropped because `bbox_diag < diag_floor`.
    pub dropped_by_diag: usize,
    /// Components dropped because their proportional budget share fell below `min_component_tris` (or floors exceeded `target_faces`).
    pub dropped_by_budget_floor: usize,
    /// Total triangles removed across dropped components.
    pub dropped_tris: usize,
    /// Total surface area removed across dropped components.
    pub dropped_area: f64,
    /// Fraction of input surface area removed.
    pub dropped_area_share: f64,
    /// Target equilateral triangle edge length `L_target` derived from visible area and `target_faces`.
    pub l_target: f64,
    /// Effective bounding-box diagonal threshold in mesh units.
    pub diag_floor: f64,
    /// Effective bounding-box diagonal threshold divided by model diagonal.
    pub diag_floor_rel: f64,
    /// Fraction of input visible area retained by surviving components.
    pub kept_vis_area_share: f64,
}

/// Remove sub-scale / sub-budget island components tied to `params.target_faces`, never dropping the top `keep_largest`.
pub fn drop_crumbs(
    m: &TriMesh,
    vis: Option<&Visibility>,
    params: &DropCrumbsParams,
) -> Result<(TriMesh, Option<Visibility>, DropCrumbsReport)> {
    let (keep_face, rep) = drop_crumbs_mask(m, vis, params)?;
    if rep.dropped_components == 0 {
        return Ok((m.clone(), vis.cloned(), rep));
    }
    let (out, out_vis) = filter_mesh_and_vis(m, vis, &keep_face);
    Ok((out, out_vis, rep))
}

/// FYM-A12: the decision of [`drop_crumbs`] as a per-face keep mask (the attribute path filters its per-corner tables
/// with the same mask).
pub fn drop_crumbs_mask(m: &TriMesh, vis: Option<&Visibility>, params: &DropCrumbsParams) -> Result<(Vec<bool>, DropCrumbsReport)> {
    params.validate("cull.crumbs")?;
    crate::io::validate(m)?;
    if let Some(v) = vis {
        validate_visibility("cull.crumbs", m, v)?;
    }

    let (lab, comps) = analyze_components(m, vis, params.face_vis_threshold);
    let nc = comps.len();
    let prot = protected_mask(&comps, params.keep_largest);
    let model_diag = m.bbox_diag();
    let total_area: f64 = comps.iter().map(|c| c.area).sum();
    let total_vis_area: f64 = comps.iter().map(|c| c.vis_area).sum();
    let basis_area = if total_vis_area > 0.0 { total_vis_area } else { total_area };
    let l_target = if basis_area > 0.0 {
        (4.0 * basis_area / (3.0f64.sqrt() * params.target_faces as f64)).sqrt()
    } else {
        0.0
    };
    let px_floor = if params.min_px > 0.0 && model_diag > 0.0 {
        (params.min_px / params.screen_px) * model_diag
    } else {
        0.0
    };
    let diag_floor = (params.min_diag_edges * l_target).max(px_floor);

    let mut keep_comp = vec![true; nc];
    let mut dropped_by_diag = 0usize;
    let mut dropped_by_budget_floor = 0usize;

    // Pass A: bounding-box diagonal / pixel-scale floor (only when there is budget pressure or an explicit min_px).
    let total_faces_in = m.n_faces();
    if diag_floor > 0.0 && (total_faces_in > params.target_faces || params.min_px > 0.0) {
        for (c, info) in comps.iter().enumerate() {
            if !prot[c] && info.bbox_diag < diag_floor {
                keep_comp[c] = false;
                dropped_by_diag += 1;
            }
        }
    }

    // Pass B: iterative budget-share / tetra-floor retirement when kept faces exceed `target_faces`.
    loop {
        let kept_faces: usize = comps
            .iter()
            .enumerate()
            .filter(|(c, _)| keep_comp[*c])
            .map(|(_, info)| info.n_faces)
            .sum();
        if kept_faces <= params.target_faces {
            break;
        }
        let sum_vis: f64 = comps
            .iter()
            .enumerate()
            .filter(|(c, _)| keep_comp[*c])
            .map(|(_, info)| info.vis_area)
            .sum();
        let sum_area: f64 = comps
            .iter()
            .enumerate()
            .filter(|(c, _)| keep_comp[*c])
            .map(|(_, info)| info.area)
            .sum();
        let use_vis = sum_vis > 0.0;
        let sum_w = if use_vis { sum_vis } else { sum_area };

        // Retire any non-protected component whose proportional share is below `min_component_tris`.
        let mut dropped_any = false;
        if sum_w > 0.0 {
            let floor_f = params.min_component_tris as f64;
            let budget_f = params.target_faces as f64;
            for (c, info) in comps.iter().enumerate() {
                if !keep_comp[c] || prot[c] {
                    continue;
                }
                let w = if use_vis { info.vis_area } else { info.area };
                if budget_f * (w / sum_w) < floor_f {
                    keep_comp[c] = false;
                    dropped_by_budget_floor += 1;
                    dropped_any = true;
                }
            }
        }
        if dropped_any {
            continue;
        }
        // Capacity check: even if every component met its proportional share, ensure `sum(floor) <= target_faces`.
        let floor_sum: usize = comps
            .iter()
            .enumerate()
            .filter(|(c, _)| keep_comp[*c])
            .map(|(_, info)| info.n_faces.min(params.min_component_tris))
            .sum();
        if floor_sum <= params.target_faces {
            break;
        }
        let victim = comps
            .iter()
            .enumerate()
            .filter(|(c, _)| keep_comp[*c] && !prot[*c])
            .min_by(|(ca, a), (cb, b)| {
                a.vis_area
                    .total_cmp(&b.vis_area)
                    .then(a.area.total_cmp(&b.area))
                    .then(a.n_faces.cmp(&b.n_faces))
                    .then(cb.cmp(ca))
            })
            .map(|(c, _)| c);
        if let Some(v) = victim {
            keep_comp[v] = false;
            dropped_by_budget_floor += 1;
        } else {
            break;
        }
    }

    let dropped_components = dropped_by_diag + dropped_by_budget_floor;
    let dropped_tris: usize = comps
        .iter()
        .enumerate()
        .filter(|(c, _)| !keep_comp[*c])
        .map(|(_, info)| info.n_faces)
        .sum();
    let dropped_area: f64 = comps
        .iter()
        .enumerate()
        .filter(|(c, _)| !keep_comp[*c])
        .map(|(_, info)| info.area)
        .sum();
    let kept_vis_area: f64 = comps
        .iter()
        .enumerate()
        .filter(|(c, _)| keep_comp[*c])
        .map(|(_, info)| info.vis_area)
        .sum();

    let rep = DropCrumbsReport {
        components_in: nc,
        components_out: nc - dropped_components,
        dropped_components,
        dropped_by_diag,
        dropped_by_budget_floor,
        dropped_tris,
        dropped_area,
        dropped_area_share: if total_area > 0.0 { dropped_area / total_area } else { 0.0 },
        l_target,
        diag_floor,
        diag_floor_rel: if model_diag > 0.0 { diag_floor / model_diag } else { 0.0 },
        kept_vis_area_share: if total_vis_area > 0.0 { kept_vis_area / total_vis_area } else { 1.0 },
    };
    let keep_face: Vec<bool> = lab.iter().map(|&c| keep_comp[c as usize]).collect();
    Ok((keep_face, rep))
}

// ------------------------------------------------------------------------------------------------ 3. Budget allocation

/// Exact per-component triangle budget allocation (capped proportional water-filling by visible area).
///
/// Returns a `Vec<usize>` of length `comps.len()` where `0` means the component was retired because even the
/// tetra-class floor `min_component_tris` did not fit inside `target_faces`, and otherwise
/// `min(c.n_faces, floor) <= alloc[i] <= c.n_faces`. When `sum(c.n_faces) > target_faces`, `sum(alloc) == target_faces`.
pub fn allocate_budgets(
    comps: &[ComponentInfo],
    target_faces: usize,
    min_component_tris: usize,
    keep_largest: usize,
) -> Vec<usize> {
    let nc = comps.len();
    if nc == 0 {
        return Vec::new();
    }
    let total_faces: usize = comps.iter().map(|c| c.n_faces).sum();
    if total_faces <= target_faces {
        return comps.iter().map(|c| c.n_faces).collect();
    }
    let prot = protected_mask(comps, keep_largest);
    let mut keep = vec![true; nc];

    // Ensure floors fit inside `target_faces` by retiring lowest-visible-area non-protected components first.
    loop {
        let floor_sum: usize = comps
            .iter()
            .enumerate()
            .filter(|(c, _)| keep[*c])
            .map(|(_, info)| info.n_faces.min(min_component_tris))
            .sum();
        if floor_sum <= target_faces {
            break;
        }
        let victim = comps
            .iter()
            .enumerate()
            .filter(|(c, _)| keep[*c] && !prot[*c])
            .min_by(|(ca, a), (cb, b)| {
                a.vis_area
                    .total_cmp(&b.vis_area)
                    .then(a.area.total_cmp(&b.area))
                    .then(a.n_faces.cmp(&b.n_faces))
                    .then(cb.cmp(ca))
            })
            .map(|(c, _)| c);
        if let Some(v) = victim {
            keep[v] = false;
        } else {
            break;
        }
    }

    // If even protected components exceed `target_faces` at `min_component_tris`, lower their floor to fit.
    let kept_ids: Vec<usize> = (0..nc).filter(|&c| keep[c]).collect();
    let mut alloc = vec![0usize; nc];
    let mut raw_floors: Vec<usize> = kept_ids.iter().map(|&c| comps[c].n_faces.min(min_component_tris)).collect();
    let raw_floor_sum: usize = raw_floors.iter().sum();
    if raw_floor_sum > target_faces {
        // Scale protected floors down evenly, minimum 1 (or 0 if kept_ids.len() > target_faces).
        let per = target_faces / kept_ids.len().max(1);
        for (i, &c) in kept_ids.iter().enumerate() {
            raw_floors[i] = comps[c].n_faces.min(per.max(usize::from(i < target_faces)));
        }
        // Trim any excess from the smallest protected components.
        let mut s: usize = raw_floors.iter().sum();
        for f in raw_floors.iter_mut().rev() {
            if s <= target_faces {
                break;
            }
            let take = (*f).min(s - target_faces);
            *f -= take;
            s -= take;
        }
    }
    for (&c, &fl) in kept_ids.iter().zip(&raw_floors) {
        alloc[c] = fl;
    }

    // Weight by visible area (fallback to total area, then face count).
    let sum_vis: f64 = kept_ids.iter().map(|&c| comps[c].vis_area).sum();
    let sum_area: f64 = kept_ids.iter().map(|&c| comps[c].area).sum();
    let weight = |c: usize| -> f64 {
        if sum_vis > 0.0 {
            comps[c].vis_area
        } else if sum_area > 0.0 {
            comps[c].area
        } else {
            comps[c].n_faces as f64
        }
    };

    // Exact water-filling distribution of remaining budget across uncapped kept components.
    let mut rem = target_faces.saturating_sub(alloc.iter().sum::<usize>());
    let mut active: Vec<usize> = kept_ids.iter().copied().filter(|&c| alloc[c] < comps[c].n_faces).collect();
    while rem > 0 && !active.is_empty() {
        let mut wsum: f64 = active.iter().map(|&c| weight(c)).sum();
        let fallback_uniform = wsum <= 0.0;
        if fallback_uniform {
            wsum = active.len() as f64;
        }
        let mut capped_any = false;
        let mut next_active = Vec::with_capacity(active.len());
        let mut shares: Vec<(usize, f64)> = Vec::with_capacity(active.len());
        for &c in &active {
            let w = if fallback_uniform { 1.0 } else { weight(c) };
            let exact = rem as f64 * (w / wsum);
            let cap = comps[c].n_faces - alloc[c];
            if exact >= cap as f64 {
                alloc[c] = comps[c].n_faces;
                rem -= cap;
                capped_any = true;
            } else {
                shares.push((c, exact));
                next_active.push(c);
            }
        }
        if capped_any {
            active = next_active;
            continue;
        }
        // No component hit its cap: apply floor + largest-remainder (Hamilton) rounding.
        let mut frac_list: Vec<(f64, f64, usize)> = Vec::with_capacity(shares.len());
        let mut given = 0usize;
        for (c, exact) in shares {
            let fl = exact.floor() as usize;
            let cap = comps[c].n_faces - alloc[c];
            let add = fl.min(cap);
            alloc[c] += add;
            given += add;
            if alloc[c] < comps[c].n_faces {
                frac_list.push((exact - fl as f64, weight(c), c));
            }
        }
        rem = rem.saturating_sub(given);
        frac_list.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1)).then(a.2.cmp(&b.2)));
        for &(_, _, c) in &frac_list {
            if rem == 0 {
                break;
            }
            if alloc[c] < comps[c].n_faces {
                alloc[c] += 1;
                rem -= 1;
            }
        }
        break;
    }
    alloc
}

// ------------------------------------------------------------------------------------------------ 4. Multi-part QEM

/// Parameters of [`decimate_multipart`] and `decimate.qem_multipart`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QemMultipartParams {
    /// Target output triangle count across all surviving components (`1..=MAX_FACES`).
    pub target_faces: usize,
    /// Tetra-class minimum triangle floor per surviving component (`1..=10000`, default `6`).
    pub min_component_tris: usize,
    /// Minimum number of largest components protected from floor retirement (`1..=1024`, default `1`).
    pub keep_largest: usize,
    /// Per-face visibility threshold for visible-area budget weights (`0.0..=1.0`, default `0.05`).
    pub face_vis_threshold: f64,
    /// Dihedral crease angle threshold in degrees (`0..=180`).
    pub crease_deg: f64,
    /// Crease / boundary constraint-plane weight (`>= 0`, finite).
    pub crease_weight: f64,
    /// Maximum allowed face-normal turn in strict pass 1 (`0..=180`, default `60.0`).
    pub max_normal_turn_deg: f64,
    /// Short-edge priority threshold in mesh units (`>= 0`, `0` = off).
    pub min_edge: f64,
    /// Minimum post-collapse triangle angle in strict pass 1 (`0..=180`, `0` = off).
    pub min_angle_deg: f64,
    /// Visibility QEM quadric weight floor for occluded faces (`1e-6..=1.0`, default `0.125`).
    pub w_floor: f64,
    /// Visibility score at or below which face quadric weight is `w_floor` (`[0, 1)`, `< vis_high`).
    pub vis_low: f64,
    /// Visibility score at or above which face quadric weight is `1.0` (`(0, 1]`, `> vis_low`).
    pub vis_high: f64,
    /// Enable staged stall recovery (boundary quadric + relaxed normal turn + Garland-Heckbert topology simplification)
    /// on individual components where strict pass 1 stalled above their allocated budget.
    pub stall_recovery: bool,
    /// Maximum face-normal turn (degrees, `0..=180`, default `89.0`) in stall-recovery passes 2-3.
    pub stall_max_normal_turn_deg: f64,
    /// Allow Garland-Heckbert (1997) topology-simplifying contraction in stall-recovery pass 3+ if pass 2 still stalls.
    pub stall_allow_topology_change: bool,
    /// FYM-X2: native collapse controls ([`crate::decimate_controls`]); vertex ids index the mesh handed to the module.
    /// A component holding a locked vertex or a protected curve is never retired, and the budget trim pass skips
    /// components with controls. Absent = byte-identical to main.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub controls: Option<crate::decimate_controls::DecimateControls>,
    /// FYM-MP1: what replaces a SMALL visible part (its visible-area budget share is below `small_part_tris`): `none`
    /// (default: every part keeps its QEM floor, byte-identical to main), `hull` (its convex hull when that has at most
    /// `proxy_max_tris` faces, else the box) or `box` (PCA-oriented bounding box, 12 triangles). With `hull` / `box` the
    /// small parts leave the floor-based allocation (their minimum is 0): hidden ones, ones below `part_min_px`, and the
    /// ones that no longer fit in `proxy_budget_share` of the budget are DROPPED; the rest of the budget goes to the big
    /// parts by visible area.
    pub part_fallback: PartFallback,
    /// FYM-MP1: a part whose nominal budget share (`target_faces * vis_area / total vis_area`) is below this many
    /// triangles is "small" (`1..=10000`, default `24`; only read when `part_fallback != none` or `part_min_px > 0`).
    pub small_part_tris: usize,
    /// FYM-MP1: a small part whose bounding-box diagonal is below this many pixels on a 512 px screen is dropped
    /// (`>= 0`, `0` = off, default `0`).
    pub part_min_px: f64,
    /// FYM-MP1: at most this share of `target_faces` is spent on hull / box stand-ins (`0..=1`, default `0.5`).
    pub proxy_budget_share: f64,
    /// FYM-MP1: a hull with more faces than this falls back to the box (`12..=1000`, default `12`).
    pub proxy_max_tris: usize,
    /// FYM-MP1: weld vertices of different parts that lie within `merge_tol_rel * bbox_diag` of each other BEFORE the
    /// components are found, so touching parts become one component and collapses can cross the old part boundary
    /// (`0..=0.01`, `0` = off, default `0`). Not available together with `controls` (vertex ids change) or bound creases.
    pub merge_tol_rel: f64,
    /// FYM-T42 (design notes of FYM-E1v section 7): the QEM error bound of FYM-E1 ([`crate::decimate::StallGuard`]) for
    /// every component's strict loop: `true` (the defaults), `false` / absent (off, default: byte-identical to before)
    /// or an object with any of `k`, `window`, `refused_share`, `max_error`, `min_error`, `consecutive`. A component the
    /// guard stops (`stopped == "error_bound"`) keeps the faces it has: its overshoot is NOT charged to the budget
    /// balancing (the anchor component is not asked to shrink for it, the slack trim ignores it), the total may end
    /// above `target_faces` and the report says so (`components_stopped_error_bound`, `stopped`, `budget_reached`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_guard: Option<crate::decimate::StallGuardSpec>,
}

/// FYM-MP1: replacement of a small visible part, see [`QemMultipartParams::part_fallback`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartFallback {
    /// No replacement (default).
    #[default]
    None,
    /// Convex hull (box when the hull is too big).
    Hull,
    /// PCA-oriented bounding box.
    Box,
}

const DEFAULT_SMALL_PART_TRIS: usize = 24;
const DEFAULT_PROXY_BUDGET_SHARE: f64 = 0.5;
const DEFAULT_PROXY_MAX_TRIS: usize = 12;

impl Default for QemMultipartParams {
    fn default() -> Self {
        let d = DecimateParams::default();
        QemMultipartParams {
            target_faces: d.target_faces,
            min_component_tris: DEFAULT_MIN_COMPONENT_TRIS,
            keep_largest: 1,
            face_vis_threshold: DEFAULT_FACE_VIS_THRESHOLD,
            crease_deg: d.crease_deg,
            crease_weight: d.crease_weight,
            max_normal_turn_deg: d.max_normal_turn_deg,
            min_edge: d.min_edge,
            min_angle_deg: d.min_angle_deg,
            w_floor: DEFAULT_W_FLOOR,
            vis_low: DEFAULT_VIS_LOW,
            vis_high: DEFAULT_VIS_HIGH,
            stall_recovery: true,
            stall_max_normal_turn_deg: DEFAULT_STALL_MAX_NORMAL_TURN_DEG,
            stall_allow_topology_change: true,
            controls: None,
            part_fallback: PartFallback::None,
            small_part_tris: DEFAULT_SMALL_PART_TRIS,
            part_min_px: 0.0,
            proxy_budget_share: DEFAULT_PROXY_BUDGET_SHARE,
            proxy_max_tris: DEFAULT_PROXY_MAX_TRIS,
            merge_tol_rel: 0.0,
            stall_guard: None,
        }
    }
}

impl QemMultipartParams {
    /// True when the FYM-MP1 small-part plan (stand-ins / drops) is on.
    fn part_plan_active(&self) -> bool {
        self.part_fallback != PartFallback::None || self.part_min_px > 0.0
    }

    /// Validate all scalar ranges and `fymesher_core::bounds`.
    pub fn validate(&self, who: &str) -> Result<()> {
        let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{who}: params: {f} {msg}")));
        if !(1..=MAX_FACES).contains(&self.target_faces) {
            return bad("target_faces", &format!("must be in 1..={MAX_FACES}, got {}", self.target_faces));
        }
        for (name, deg) in [
            ("crease_deg", self.crease_deg),
            ("max_normal_turn_deg", self.max_normal_turn_deg),
            ("min_angle_deg", self.min_angle_deg),
            ("stall_max_normal_turn_deg", self.stall_max_normal_turn_deg),
        ] {
            if !(deg.is_finite() && (0.0..=180.0).contains(&deg)) {
                return bad(name, "must be finite and in 0..=180");
            }
        }
        if !(self.face_vis_threshold.is_finite() && (0.0..=1.0).contains(&self.face_vis_threshold)) {
            return bad("face_vis_threshold", "must be finite and in 0..=1");
        }
        if !(self.crease_weight.is_finite() && self.crease_weight >= 0.0) {
            return bad("crease_weight", "must be finite and >= 0");
        }
        if !(self.min_edge.is_finite() && self.min_edge >= 0.0) {
            return bad("min_edge", "must be finite and >= 0");
        }
        if !(self.w_floor.is_finite() && (MIN_W_FLOOR..=1.0).contains(&self.w_floor)) {
            return bad("w_floor", "must be finite and in 1e-6..=1.0");
        }
        if !(self.vis_low.is_finite() && (0.0..1.0).contains(&self.vis_low)) {
            return bad("vis_low", "must be finite and in [0, 1)");
        }
        if !(self.vis_high.is_finite() && self.vis_high > 0.0 && self.vis_high <= 1.0) {
            return bad("vis_high", "must be finite and in (0, 1]");
        }
        if self.vis_low >= self.vis_high {
            return bad("vis_low", "must be strictly < vis_high");
        }
        if !(1..=10_000).contains(&self.small_part_tris) {
            return bad("small_part_tris", "must be in 1..=10000");
        }
        if !(self.part_min_px.is_finite() && self.part_min_px >= 0.0) {
            return bad("part_min_px", "must be finite and >= 0");
        }
        if !(self.proxy_budget_share.is_finite() && (0.0..=1.0).contains(&self.proxy_budget_share)) {
            return bad("proxy_budget_share", "must be finite and in 0..=1");
        }
        if !(12..=1000).contains(&self.proxy_max_tris) {
            return bad("proxy_max_tris", "must be in 12..=1000");
        }
        if !(self.merge_tol_rel.is_finite() && (0.0..=0.01).contains(&self.merge_tol_rel)) {
            return bad("merge_tol_rel", "must be finite and in 0..=0.01");
        }
        if self.merge_tol_rel > 0.0 && self.controls.is_some() {
            return bad("merge_tol_rel", "cannot be combined with controls (welding renumbers the vertices)");
        }
        if let Some(c) = &self.controls {
            c.validate_shape(&format!("{who}: params: controls"))?;
        }
        if let Some(g) = self.stall_guard.as_ref().and_then(|s| s.resolve()) {
            g.validate(&format!("{who}: params"))?;
        }
        check_params(&format!("{who}: params"), self)
    }
}

/// Summary report emitted by [`decimate_multipart`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct MultipartDecimateReport {
    /// Input component count.
    pub components_in: usize,
    /// Surviving output component count.
    pub components_out: usize,
    /// Components retired because floors did not fit `target_faces`.
    pub retired_components: usize,
    /// Triangles removed by component retirement.
    pub retired_tris: usize,
    /// Area removed by component retirement.
    pub retired_area: f64,
    /// Total pinch vertices split across components.
    pub pinch_vertices_split: usize,
    /// Total edge collapses executed across all stages.
    pub collapses: usize,
    /// Total refused collapses counted in `DecimateStats::refused`.
    pub refused: usize,
    /// Per-reason refusal counts aggregated across strict pass 1.
    pub refusals: RefusalCounts,
    /// Per-reason blocker counts across live edges of components that stalled after pass 1 (before recovery).
    pub stalled_edges_pass1: RefusalCounts,
    /// Per-reason refusal counts aggregated across stall-recovery passes 2-4.
    pub recovery_refusals: RefusalCounts,
    /// FYM-FIX295: [`DecimateStats::recovery`] summed over the components whose stall recovery ran (only then). Its
    /// `refused_volume_drift` attempts are in `refused` and in neither per-reason count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery: Option<RecoveryReport>,
    /// Collapses per stage: `[pass1_strict, pass2_relaxed_geom, pass3_topo_simplify, pass4_last_resort]`.
    pub stage_collapses: [usize; 4],
    /// Number of components where pass 1 stalled above its allocated budget.
    pub components_stalled_pass1: usize,
    /// Number of components still above their allocated budget after stall recovery.
    pub components_stalled_final: usize,
    /// Maximum QEM collapse error across components.
    pub max_error: f64,
    /// Maximum trace-normalised squared plane deviation across components.
    pub max_norm_error_sq: f64,
    /// Maximum vertex collapse displacement across components.
    pub max_collapse_disp: f64,
    /// Sum of squared collapse displacements across components.
    pub sum_collapse_disp_sq: f64,
    /// Total faces in.
    pub faces_in: usize,
    /// Total faces out.
    pub faces_out: usize,
    /// FYM-X2: what the controls did, summed over components (only with controls).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub controls: Option<crate::decimate_controls::ControlReport>,
    /// FYM-MP1: vertices merged by `merge_tol_rel` before the components were found (only with it on).
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub welded_vertices: usize,
    /// FYM-MP1: per input component, what happened to it (only with `part_fallback` / `part_min_px` on).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<PartReport>,
    /// FYM-T42: components the QEM error bound stopped above their budget (only with `stall_guard` on and non-zero).
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub components_stopped_error_bound: usize,
    /// FYM-T42: `"error_bound"` when at least one component was stopped by the guard (only then).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<&'static str>,
    /// FYM-T42: `faces_out <= target_faces` (only with `stall_guard` on).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_reached: Option<bool>,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// FYM-MP1: the fate of one input component under the small-part plan.
#[derive(Clone, Debug, Serialize)]
pub struct PartReport {
    /// Input component id ([`ComponentInfo::id`]).
    pub component: usize,
    /// Triangles in.
    pub faces_in: usize,
    /// Visible area share of the whole model.
    pub vis_area_share_of_model: f64,
    /// `decimated` | `untouched` | `hull` | `box` | `dropped_hidden` | `dropped_px` | `dropped_budget` | `retired_floor`.
    pub action: &'static str,
    /// Triangles out.
    pub faces_out: usize,
}

struct ExtractedComp {
    mesh: TriMesh,
    weights: Vec<f32>,
    creases: Option<HashSet<(u32, u32)>>,
    controls: Option<crate::decimate_controls::DecimateControls>,
}

/// Extract the faces belonging to one component as a compact [`TriMesh`], preserving original face & vertex order.
fn extract_component(
    m: &TriMesh,
    face_ids: &[usize],
    face_weights: &[f32],
    creases: Option<&HashSet<(u32, u32)>>,
    controls: Option<&crate::decimate_controls::DecimateControls>,
) -> ExtractedComp {
    let mut v_used: Vec<u32> = Vec::with_capacity(face_ids.len() * 3);
    for &f in face_ids {
        v_used.extend_from_slice(&m.triangles[f]);
    }
    v_used.sort_unstable();
    v_used.dedup();
    let mut positions = Vec::with_capacity(v_used.len());
    for &v in &v_used {
        positions.push(m.positions[v as usize]);
    }
    let map_v = |old: u32| -> u32 { v_used.binary_search(&old).expect("vertex in v_used") as u32 };
    let mut triangles = Vec::with_capacity(face_ids.len());
    let mut weights = Vec::with_capacity(face_ids.len());
    for &f in face_ids {
        let t = m.triangles[f];
        triangles.push([map_v(t[0]), map_v(t[1]), map_v(t[2])]);
        weights.push(face_weights[f]);
    }
    let sub_creases = creases.map(|set| {
        let mut out = HashSet::new();
        for &(a, b) in set {
            if let (Ok(la), Ok(lb)) = (v_used.binary_search(&a), v_used.binary_search(&b)) {
                out.insert(ekey(la as u32, lb as u32));
            }
        }
        out
    });
    let mesh = TriMesh::new(positions, triangles);
    let controls = controls.map(|c| {
        let (dw, dc) = (m.bbox_diag(), mesh.bbox_diag());
        c.restrict(&v_used, if dc > 0.0 { dw / dc } else { 1.0 })
    });
    ExtractedComp { mesh, weights, creases: sub_creases, controls }
}

fn build_dp(
    params: &QemMultipartParams,
    target_faces: usize,
    face_weights: Vec<f32>,
    creases: Option<HashSet<(u32, u32)>>,
    controls: Option<crate::decimate_controls::DecimateControls>,
) -> DecimateParams {
    DecimateParams {
        target_faces,
        crease_deg: params.crease_deg,
        crease_weight: params.crease_weight,
        max_normal_turn_deg: params.max_normal_turn_deg,
        crease_edges: creases,
        min_edge: params.min_edge,
        min_angle_deg: params.min_angle_deg,
        min_edge_zone: None,
        face_weights: Some(face_weights),
        locked: None,
        stall_recovery: params.stall_recovery,
        stall_max_normal_turn_deg: params.stall_max_normal_turn_deg,
        stall_allow_topology_change: params.stall_allow_topology_change,
        controls,
        stall_guard: params.stall_guard.as_ref().and_then(|s| s.resolve()),
        stall_keep_closed: true,
        zero_ties_by_length: false,
        stall_keep_components: false,
        stall_track_parts: false,
        stall_min_volume_ratio: crate::decimate::RECOVERY_MIN_VOLUME_RATIO,
        guard_folds: false,
        report_volume: false,
        volume_floor: None,
        volume_scale: None,
    }
}

fn error_bound_overshoot(done_tgt: usize, out: usize, st: &Option<(DecimateStats, DecimateDetail)>) -> usize {
    match st {
        Some((s, _)) if s.stopped.as_deref() == Some("error_bound") => out.saturating_sub(done_tgt),
        _ => 0,
    }
}

fn fold_component_stats(rep: &mut MultipartDecimateReport, st: &DecimateStats, det: &DecimateDetail, target: usize) {
    rep.collapses += st.collapses;
    rep.refused += st.refused;
    rep.refusals.add_assign(&det.refusals);
    rep.stalled_edges_pass1.add_assign(&det.stalled_edges);
    rep.recovery_refusals.add_assign(&det.recovery_refusals);
    if let Some(r) = st.recovery {
        let sum = rep.recovery.get_or_insert(RecoveryReport { min_volume_ratio: r.min_volume_ratio, ..Default::default() });
        sum.collapses += r.collapses;
        sum.refused_volume_drift += r.refused_volume_drift;
    }
    for (dst, &src) in rep.stage_collapses.iter_mut().zip(&det.stage_collapses) {
        *dst += src;
    }
    if let Some(c) = &det.controls {
        rep.controls.get_or_insert_with(Default::default).add_assign(c);
    }
    if det.stalled_edges.total() > 0 {
        rep.components_stalled_pass1 += 1;
    }
    if st.faces_out > target {
        rep.components_stalled_final += 1;
    }
    if st.stopped.as_deref() == Some("error_bound") {
        rep.components_stopped_error_bound += 1;
        rep.stopped = Some("error_bound");
    }
    rep.max_error = rep.max_error.max(st.max_error);
    rep.max_norm_error_sq = rep.max_norm_error_sq.max(det.max_norm_error_sq);
    rep.max_collapse_disp = rep.max_collapse_disp.max(det.max_collapse_disp);
    rep.sum_collapse_disp_sq += det.sum_collapse_disp_sq;
}

/// FYM-MP1: weld vertices of `m` within `tol` of each other (across parts too) and drop the triangles that collapse;
/// `vis` follows the surviving faces. Returns the new mesh, its visibility and the number of vertices merged away.
fn weld_parts(m: &TriMesh, vis: &Visibility, tol: f64) -> (TriMesh, Visibility, usize) {
    let mut w = m.clone();
    let remap = w.weld(tol);
    let merged = m.n_verts() - w.n_verts();
    let tris: Vec<[u32; 3]> =
        m.triangles.iter().map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]]).collect();
    let keep: Vec<bool> = tris.iter().map(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).collect();
    let (out, out_vis) = filter_mesh_and_vis(&TriMesh::new(w.positions, tris), Some(vis), &keep);
    (out, out_vis.expect("visibility was given"), merged)
}

/// FYM-MP1: what the small-part plan does with one component.
enum PartPlan {
    Drop(&'static str),
    Proxy(TriMesh, &'static str),
}

/// FYM-MP1: the vertices of component `c` (face ids `faces`) of `m`, in vertex-id order.
fn component_points(m: &TriMesh, faces: &[usize]) -> Vec<[f64; 3]> {
    let mut v: Vec<u32> = faces.iter().flat_map(|&f| m.triangles[f]).collect();
    v.sort_unstable();
    v.dedup();
    v.iter().map(|&i| m.positions[i as usize]).collect()
}

/// FYM-T43 (A2-1): the results of a parallel per-component run, in component order; when several components fail,
/// the error of the LOWEST index is returned (rayon's own `collect::<Result<..>>` returns whichever failure it sees
/// first, which varies from run to run).
fn first_error_by_index<T>(results: Vec<Result<T>>) -> Result<Vec<T>> {
    results.into_iter().collect()
}

/// Decimate a (possibly multi-part) triangle mesh to `params.target_faces` by splitting the budget across edge-connected
/// components proportionally to visible area and running staged visibility-weighted QEM independently per component.
///
/// Deterministic (1 vs N threads byte-identical): per-component QEM runs in parallel via Rayon and results are
/// reassembled in canonical component order `0..nc`. On single-component meshes that do not stall, executes the exact
/// same path as `decimate.qem_vis` (byte-identical).
pub fn decimate_multipart(
    m: TriMesh,
    vis: &Visibility,
    creases: Option<HashSet<(u32, u32)>>,
    params: &QemMultipartParams,
) -> Result<(TriMesh, MultipartDecimateReport)> {
    let (out, _, rep) = multipart_impl(m, None, vis, creases, params)?;
    Ok((out, rep))
}

/// FYM-A12: [`decimate_multipart`] under `run --attributes`: the per-corner tables `w` of `m` follow every face drop
/// (hidden / sub-pixel / over-budget parts, retired parts), each component runs the single-mesh attribute engine
/// ([`crate::attrs::decimate::decimate_attrs`], seams / materials / skins as there) with its budget share, and a hull /
/// box stand-in gets approximate tables ([`crate::attrs::multipart::proxy_attrs`]). The staged stall recovery is off
/// (its passes drop faces and fold topology; the attribute engine refuses it); the stall guard and `stall_keep_closed`
/// are as on the position-only path. `merge_tol_rel` is refused (welding parts would merge their charts).
pub fn decimate_multipart_attrs(
    m: TriMesh,
    w: &crate::attrs::WedgeAttrs,
    vis: &Visibility,
    params: &QemMultipartParams,
    ap: &crate::attrs::decimate::AttrDecimateParams,
) -> Result<MultipartAttrsOut> {
    w.validate(m.n_faces())?;
    ap.validate()?;
    if params.merge_tol_rel > 0.0 {
        return Err(Error::Invalid(
            "decimate.qem_multipart: params: merge_tol_rel is not supported with attributes (welding parts merges their UV charts)".into(),
        ));
    }
    let p = QemMultipartParams { stall_recovery: false, ..params.clone() };
    let (out, a, rep) = multipart_impl(m, Some((w, ap)), vis, None, &p)?;
    let (ow, arep) = a.expect("attributes were given");
    Ok((out, ow, rep, arep))
}

type AttrOut = (crate::attrs::WedgeAttrs, crate::attrs::multipart::AttrMultipartReport);
type AttrIn<'a> = Option<(&'a crate::attrs::WedgeAttrs, &'a crate::attrs::decimate::AttrDecimateParams)>;
/// FYM-A12: what [`decimate_multipart_attrs`] returns: mesh, its tables, the multipart report, the attribute report.
pub type MultipartAttrsOut = (TriMesh, crate::attrs::WedgeAttrs, MultipartDecimateReport, crate::attrs::multipart::AttrMultipartReport);

fn multipart_impl(
    m: TriMesh,
    attrs: AttrIn<'_>,
    vis: &Visibility,
    creases: Option<HashSet<(u32, u32)>>,
    params: &QemMultipartParams,
) -> Result<(TriMesh, Option<AttrOut>, MultipartDecimateReport)> {
    use crate::attrs::multipart as am;
    params.validate("decimate.qem_multipart")?;
    crate::io::validate(&m)?;
    validate_visibility("decimate.qem_multipart", &m, vis)?;
    if let Some(c) = &params.controls {
        c.validate("decimate.qem_multipart: params: controls", &m)?;
    }

    let welded_owned;
    let (m, vis, welded_vertices) = if params.merge_tol_rel > 0.0 {
        if creases.is_some() {
            return Err(Error::Invalid(
                "decimate.qem_multipart: params: merge_tol_rel cannot be combined with bound creases (welding renumbers the vertices)"
                    .into(),
            ));
        }
        let (wm, wv, n) = weld_parts(&m, vis, params.merge_tol_rel * m.bbox_diag());
        welded_owned = wv;
        (wm, &welded_owned, n)
    } else {
        (m, vis, 0)
    };
    let faces_in = m.n_faces();
    let face_weights: Vec<f32> = vis
        .score
        .iter()
        .map(|&s| visibility_weight(s, params.w_floor, params.vis_low, params.vis_high))
        .collect();

    let (lab, comps) = analyze_components(&m, Some(vis), params.face_vis_threshold);
    let nc = comps.len();
    let mut rep = MultipartDecimateReport { components_in: nc, faces_in, welded_vertices, ..Default::default() };

    let mut arep = am::AttrMultipartReport { target_faces: params.target_faces, faces_in, ..Default::default() };
    // Fast path: already at or below target budget.
    if faces_in <= params.target_faces {
        rep.components_out = nc;
        rep.faces_out = faces_in;
        if let Some(c) = &params.controls {
            rep.controls = Some(crate::decimate_controls::ControlReport::for_untouched(c, &m));
        }
        let a = attrs.map(|(w, _)| {
            arep.faces_out = faces_in;
            arep.budget_reached = true;
            (w.clone(), arep)
        });
        return Ok((m, a, rep));
    }

    // Single-component fast path: avoids submesh extraction/renumbering so non-stalling single-part meshes are
    // byte-identical to `decimate.qem_vis`.
    if nc == 1 {
        let mut m_work = m;
        // FYM-A12: not under attributes: the split copies would be moved apart by the per-part collapses and the
        // position-welded output opens (barrel bake reference: 12 open edges, 28 welded pieces); the single-mesh
        // attribute path does not split either
        let pinch = if creases.is_none() && params.controls.is_none() && attrs.is_none() { m_work.split_pinch_vertices() } else { 0 };
        rep.pinch_vertices_split = pinch;
        let dp = build_dp(params, params.target_faces, face_weights, creases, params.controls.clone());
        let (out, st, det, a) = match attrs {
            Some((w, ap)) => {
                let o = crate::attrs::decimate::decimate_attrs(&m_work, w, &dp, ap)?;
                arep.add_component(&o.report, o.mesh.n_faces(), dp.target_faces);
                (o.mesh, o.stats, o.detail, Some(o.attrs))
            }
            None => {
                let (out, st, det) = try_decimate_detailed(&m_work, &dp)?;
                (out, st, det, None)
            }
        };
        fold_component_stats(&mut rep, &st, &det, params.target_faces);
        rep.components_out = usize::from(out.n_faces() > 0);
        rep.faces_out = out.n_faces();
        if let Some(c) = rep.controls.as_mut() {
            // the single component's own report (budget, bound, message) is the run's
            *c = det.controls.clone().unwrap_or_default();
        }
        let a = a.map(|ow| {
            arep.finish(out.n_faces(), attrs.map(|x| x.0).expect("attrs"));
            (ow, arep)
        });
        return Ok((out, a, rep));
    }

    // Multi-component path: allocate budget per component by visible area.
    let mut comp_faces: Vec<Vec<usize>> = vec![Vec::new(); nc];
    for (f, &c) in lab.iter().enumerate() {
        comp_faces[c as usize].push(f);
    }
    // FYM-X2: a component holding a locked vertex or a protected curve is never retired (its floor budget instead).
    let mut comp_has_ctl = vec![false; nc];
    if let Some(c) = params.controls.as_ref().filter(|c| c.protects_vertices()) {
        let mut v_comp = vec![u32::MAX; m.n_verts()];
        for (f, t) in m.triangles.iter().enumerate() {
            for &v in t {
                v_comp[v as usize] = lab[f];
            }
        }
        let curve_vs = c.protected_curves.iter().flat_map(|pc| pc.vertices.iter());
        for &v in c.locked_vertices.iter().chain(curve_vs) {
            if let Some(&k) = v_comp.get(v as usize).filter(|&&k| k != u32::MAX) {
                comp_has_ctl[k as usize] = true;
            }
        }
    }
    // FYM-MP1: the small-part plan (default off): small parts leave the floor-based allocation.
    let mut plan: Vec<Option<PartPlan>> = (0..nc).map(|_| None).collect();
    let mut proxy_spent = 0usize;
    let mut proxy_w: Vec<Option<crate::attrs::WedgeAttrs>> = (0..nc).map(|_| None).collect();
    if params.part_plan_active() {
        let total_vis: f64 = comps.iter().map(|c| c.vis_area).sum();
        let prot = protected_mask(&comps, params.keep_largest);
        let mut order: Vec<usize> = (0..nc).collect();
        order.sort_by(|&a, &b| {
            comps[b].vis_area.total_cmp(&comps[a].vis_area).then(comps[b].area.total_cmp(&comps[a].area)).then(a.cmp(&b))
        });
        let proxy_budget = ((params.proxy_budget_share * params.target_faces as f64).floor() as usize)
            .min(params.target_faces.saturating_sub(params.min_component_tris));
        for c in order {
            let nominal = if total_vis > 0.0 { params.target_faces as f64 * comps[c].vis_area / total_vis } else { 0.0 };
            if prot[c] || comp_has_ctl[c] || nominal >= params.small_part_tris as f64 {
                continue;
            }
            if comps[c].vis_area <= 0.0 {
                plan[c] = Some(PartPlan::Drop("dropped_hidden"));
            } else if params.part_min_px > 0.0 && comps[c].diag_rel * DEFAULT_SCREEN_PX < params.part_min_px {
                plan[c] = Some(PartPlan::Drop("dropped_px"));
            } else if params.part_fallback != PartFallback::None && comps[c].n_faces > params.proxy_max_tris {
                let pts = component_points(&m, &comp_faces[c]);
                let hull = if params.part_fallback == PartFallback::Hull {
                    crate::part_proxy::convex_hull(&pts).filter(|h| h.n_faces() <= params.proxy_max_tris)
                } else {
                    None
                };
                let (mesh, name) = match hull {
                    Some(h) => (Some(h), "hull"),
                    None => (crate::part_proxy::oriented_box(&pts), "box"),
                };
                match mesh {
                    Some(px) if proxy_spent + px.n_faces() <= proxy_budget => {
                        proxy_spent += px.n_faces();
                        if let Some((w, _)) = attrs {
                            proxy_w[c] = Some(am::proxy_attrs(&m, w, &comp_faces[c], &px));
                        }
                        plan[c] = Some(PartPlan::Proxy(px, name));
                    }
                    _ => plan[c] = Some(PartPlan::Drop("dropped_budget")),
                }
            }
        }
    }
    let eff_target = params.target_faces - proxy_spent;
    let mut alloc = if params.part_plan_active() {
        let rest: Vec<usize> = (0..nc).filter(|&c| plan[c].is_none()).collect();
        let rest_infos: Vec<ComponentInfo> = rest.iter().map(|&c| comps[c].clone()).collect();
        let a = allocate_budgets(&rest_infos, eff_target, params.min_component_tris, params.keep_largest);
        let mut full = vec![0usize; nc];
        for (i, &c) in rest.iter().enumerate() {
            full[c] = a[i];
        }
        full
    } else {
        allocate_budgets(&comps, params.target_faces, params.min_component_tris, params.keep_largest)
    };
    for (k, a) in alloc.iter_mut().enumerate() {
        if comp_has_ctl[k] && *a == 0 {
            *a = params.min_component_tris.max(1).min(comps[k].n_faces);
        }
    }
    if params.controls.is_some() {
        rep.controls = Some(crate::decimate_controls::ControlReport { lower_bound_faces: Some(0), ..Default::default() });
    }

    struct CompWork {
        cid: usize,
        tgt: usize,
        mesh: TriMesh,
        weights: Vec<f32>,
        creases: Option<HashSet<(u32, u32)>>,
        controls: Option<crate::decimate_controls::DecimateControls>,
        attrs: Option<crate::attrs::WedgeAttrs>,
    }
    struct CompDone {
        cid: usize,
        tgt: usize,
        mesh: TriMesh,
        pinch: usize,
        stats: Option<(DecimateStats, DecimateDetail)>,
        untouched_ctl: Option<crate::decimate_controls::ControlReport>,
        attrs: Option<crate::attrs::WedgeAttrs>,
        arep: Option<crate::attrs::decimate::AttrDecimateReport>,
    }

    let mut work_items: Vec<CompWork> = Vec::new();
    let mut retired_floor_parts: Vec<usize> = Vec::new();
    for (c, &tgt) in alloc.iter().enumerate() {
        if matches!(plan[c], Some(PartPlan::Proxy(..))) {
            continue;
        }
        if tgt == 0 {
            if plan[c].is_none() {
                retired_floor_parts.push(c);
            }
            rep.retired_components += 1;
            rep.retired_tris += comps[c].n_faces;
            rep.retired_area += comps[c].area;
            continue;
        }
        let ext = extract_component(&m, &comp_faces[c], &face_weights, creases.as_ref(), params.controls.as_ref());
        let sub_w = attrs.map(|(w, _)| am::subset_faces(w, &comp_faces[c]));
        work_items.push(CompWork {
            cid: c,
            tgt,
            mesh: ext.mesh,
            weights: ext.weights,
            creases: ext.creases,
            controls: ext.controls,
            attrs: sub_w,
        });
    }
    // FYM-A12: what the dropped / retired parts took with them (the attribute report only)
    if let Some((w, _)) = attrs {
        let mut keep_face = vec![true; m.n_faces()];
        let mut dropped = 0usize;
        for c in 0..nc {
            let gone = matches!(plan[c], Some(PartPlan::Drop(_))) || (plan[c].is_none() && alloc[c] == 0);
            if gone {
                dropped += 1;
                for &f in &comp_faces[c] {
                    keep_face[f] = false;
                }
            }
        }
        let proxied: Vec<usize> = (0..nc).filter(|&c| matches!(plan[c], Some(PartPlan::Proxy(..)))).collect();
        arep.parts_dropped = am::drop_report(&m, w, &keep_face, dropped, nc - dropped);
        arep.proxies = proxied.len();
        arep.proxy_faces_in = proxied.iter().map(|&c| comps[c].n_faces).sum();
        if !proxied.is_empty() {
            arep.proxy_uv = Some("approximate");
        }
    }

    let run_one_raw = |mut w: CompWork, tgt_override: Option<usize>| -> Result<CompDone> {
        let tgt = tgt_override.unwrap_or(w.tgt);
        if w.mesh.n_faces() <= tgt {
            let untouched_ctl = w
                .controls
                .as_ref()
                .map(|c| crate::decimate_controls::ControlReport::for_untouched(c, &w.mesh));
            return Ok(CompDone { cid: w.cid, tgt, mesh: w.mesh, pinch: 0, stats: None, untouched_ctl, attrs: w.attrs, arep: None });
        }
        let pinch = if w.creases.is_none() && w.controls.is_none() && w.attrs.is_none() { w.mesh.split_pinch_vertices() } else { 0 };
        let dp = build_dp(params, tgt, w.weights, w.creases, w.controls);
        if let (Some(sw), Some((_, ap))) = (w.attrs.as_ref(), attrs) {
            let o = crate::attrs::decimate::decimate_attrs(&w.mesh, sw, &dp, ap)?;
            return Ok(CompDone {
                cid: w.cid,
                tgt,
                mesh: o.mesh,
                pinch,
                stats: Some((o.stats, o.detail)),
                untouched_ctl: None,
                attrs: Some(o.attrs),
                arep: Some(o.report),
            });
        }
        let (out_m, st, det) = try_decimate_detailed(&w.mesh, &dp)?;
        Ok(CompDone { cid: w.cid, tgt, mesh: out_m, pinch, stats: Some((st, det)), untouched_ctl: None, attrs: None, arep: None })
    };

    // FYM-P1: fraction = input faces of the finished components / input faces of all components (the components run
    // in parallel: their own decimate ticks / stages are muted by the nest guard; cancel checkpoints stay)
    crate::progress::stage("multipart");
    let p1_total: usize = work_items.iter().map(|w| w.mesh.n_faces()).sum();
    let p1_done = std::sync::atomic::AtomicUsize::new(0);
    let _p1_nest = crate::progress::nest();
    let run_one = |w: CompWork, tgt_override: Option<usize>| -> Result<CompDone> {
        let n = w.mesh.n_faces();
        let r = run_one_raw(w, tgt_override);
        let d = p1_done.fetch_add(n, std::sync::atomic::Ordering::Relaxed) + n;
        crate::progress::tick_outer(d, p1_total);
        r
    };

    // Reserve the largest-visible-area decimated component as a deterministic budget-balancing anchor so small
    // per-component rounding undershoots (typically -1..-2 tris/component) roll back into the main shell instead of
    // leaving total output under budget.
    let anchor_pos = if work_items.len() >= 2 {
        work_items
            .iter()
            .enumerate()
            .filter(|(_, w)| w.mesh.n_faces() > w.tgt)
            .max_by(|(ia, wa), (ib, wb)| {
                comps[wa.cid]
                    .vis_area
                    .total_cmp(&comps[wb.cid].vis_area)
                    .then(comps[wa.cid].area.total_cmp(&comps[wb.cid].area))
                    .then(wa.mesh.n_faces().cmp(&wb.mesh.n_faces()))
                    .then(ib.cmp(ia))
            })
            .map(|(i, _)| i)
    } else {
        None
    };

    let mut per_comp: Vec<CompDone> = if let Some(apos) = anchor_pos {
        let anchor = work_items.remove(apos);
        let others: Vec<Result<CompDone>> = work_items
            .into_par_iter()
            .map(|w| run_one(w, None))
            .collect::<Vec<Result<CompDone>>>();
        let mut others = first_error_by_index(others)?;
        // FYM-T42: a component the error bound stopped above its budget is not made up for by the anchor
        let other_out: usize = others
            .iter()
            .map(|x| x.mesh.n_faces() - error_bound_overshoot(x.tgt, x.mesh.n_faces(), &x.stats))
            .sum();
        let anchor_floor = params.min_component_tris.min(anchor.mesh.n_faces());
        let anchor_tgt = eff_target
            .saturating_sub(other_out)
            .max(anchor_floor)
            .min(anchor.mesh.n_faces());
        let anchor_done = run_one(anchor, Some(anchor_tgt))?;
        others.insert(apos, anchor_done);
        others
    } else {
        first_error_by_index(work_items.into_par_iter().map(|w| run_one(w, None)).collect::<Vec<Result<CompDone>>>())?
    };

    // If total output faces still slightly exceed `target_faces` (e.g. a stalled component overshot by a few tris),
    // deterministically trim slack from the non-stalled components above their floor by re-decimating from the
    // original component so `face_weights`, `crease_edges`, and `controls` are preserved (GLM-R1 b-10).
    let mut total_out: usize = per_comp.iter().map(|x| x.mesh.n_faces()).sum();
    let guard_overshoot: usize = per_comp.iter().map(|x| error_bound_overshoot(x.tgt, x.mesh.n_faces(), &x.stats)).sum();
    if total_out.saturating_sub(guard_overshoot) > eff_target {
        let excess = total_out - guard_overshoot - eff_target;
        let floor = params.min_component_tris;
        let slack_entries: Vec<(usize, usize)> = per_comp
            .iter()
            .enumerate()
            .filter(|(_, x)| x.mesh.n_faces() <= x.tgt && x.mesh.n_faces() > floor)
            .map(|(idx, x)| (idx, x.mesh.n_faces() - floor))
            .collect();
        let total_slack: usize = slack_entries.iter().map(|&(_, s)| s).sum();
        if total_slack > 0 {
            let mut rem_cut = excess.min(total_slack);
            for (idx, slack) in slack_entries {
                if rem_cut == 0 {
                    break;
                }
                let share = ((excess as f64 * slack as f64 / total_slack as f64).ceil() as usize)
                    .min(slack)
                    .min(rem_cut);
                if share == 0 {
                    continue;
                }
                let old_faces = per_comp[idx].mesh.n_faces();
                let new_tgt = old_faces - share;
                let cid = per_comp[idx].cid;
                let ext = extract_component(&m, &comp_faces[cid], &face_weights, creases.as_ref(), params.controls.as_ref());
                let w = CompWork {
                    cid,
                    tgt: new_tgt,
                    mesh: ext.mesh,
                    weights: ext.weights,
                    creases: ext.creases,
                    controls: ext.controls,
                    attrs: attrs.map(|(w, _)| am::subset_faces(w, &comp_faces[cid])),
                };
                let trimmed = run_one(w, Some(new_tgt))?;
                if trimmed.mesh.n_faces() < old_faces {
                    let saved = old_faces - trimmed.mesh.n_faces();
                    per_comp[idx] = trimmed;
                    rem_cut = rem_cut.saturating_sub(saved);
                }
            }
            total_out = per_comp.iter().map(|x| x.mesh.n_faces()).sum();
        }
    }
    drop(m);

    // FYM-MP1: stand-ins join in canonical component order; the per-part report.
    if params.part_plan_active() {
        let mut faces_out_of = vec![0usize; nc];
        let mut touched = vec![false; nc];
        for d in &per_comp {
            faces_out_of[d.cid] = d.mesh.n_faces();
            touched[d.cid] = d.stats.is_some();
        }
        // hoisted out of the per-component loop (it was recomputed per component: O(nc^2) on meshes of many parts)
        let total_vis_all: f64 = comps.iter().map(|x| x.vis_area).sum();
        let mut is_retired_floor = vec![false; nc];
        for &c in &retired_floor_parts {
            is_retired_floor[c] = true;
        }
        for c in 0..nc {
            let (action, faces_out) = match plan[c].as_ref() {
                Some(PartPlan::Drop(a)) => (*a, 0),
                Some(PartPlan::Proxy(px, a)) => (*a, px.n_faces()),
                None if is_retired_floor[c] => ("retired_floor", 0),
                None if touched[c] => ("decimated", faces_out_of[c]),
                None => ("untouched", faces_out_of[c]),
            };
            rep.parts.push(PartReport {
                component: c,
                faces_in: comps[c].n_faces,
                vis_area_share_of_model: if total_vis_all > 0.0 { comps[c].vis_area / total_vis_all } else { 0.0 },
                action,
                faces_out,
            });
        }
        let had_proxy = plan.iter().any(|p| matches!(p, Some(PartPlan::Proxy(..))));
        for (c, p) in plan.iter_mut().enumerate() {
            if let Some(PartPlan::Proxy(px, _)) = p.take() {
                total_out += px.n_faces();
                per_comp.push(CompDone {
                    cid: c,
                    tgt: px.n_faces(),
                    mesh: px,
                    pinch: 0,
                    stats: None,
                    untouched_ctl: None,
                    attrs: proxy_w[c].take(),
                    arep: None,
                });
            }
        }
        if had_proxy {
            per_comp.sort_by_key(|d| d.cid);
        }
    }

    // Reassemble final mesh in deterministic component order.
    let total_verts: usize = per_comp.iter().map(|x| x.mesh.n_verts()).sum();
    let mut positions = Vec::with_capacity(total_verts);
    let mut triangles = Vec::with_capacity(total_out);
    let mut part_w: Vec<crate::attrs::WedgeAttrs> = Vec::new();
    for done in per_comp {
        rep.pinch_vertices_split += done.pinch;
        if let Some(ar) = &done.arep {
            arep.add_component(ar, done.mesh.n_faces(), done.tgt);
        }
        if let Some(cw) = done.attrs {
            if done.mesh.n_faces() > 0 {
                part_w.push(cw);
            }
        }
        if let Some((st, det)) = done.stats {
            fold_component_stats(&mut rep, &st, &det, done.tgt);
        } else if let Some(c_rep) = &done.untouched_ctl {
            rep.controls.get_or_insert_with(Default::default).add_assign(c_rep);
        }
        if done.mesh.n_faces() == 0 {
            continue;
        }
        rep.components_out += 1;
        let v_off = positions.len() as u32;
        positions.extend_from_slice(&done.mesh.positions);
        for t in done.mesh.triangles {
            triangles.push([t[0] + v_off, t[1] + v_off, t[2] + v_off]);
        }
    }
    let out = TriMesh::new(positions, triangles);
    rep.faces_out = out.n_faces();
    let a = match attrs {
        Some((w, _)) => {
            let refs: Vec<&crate::attrs::WedgeAttrs> = part_w.iter().collect();
            let ow = am::concat(w, &refs);
            ow.validate(out.n_faces())?;
            arep.finish(out.n_faces(), w);
            Some((ow, arep))
        }
        None => None,
    };
    if params.stall_guard.as_ref().and_then(|s| s.resolve()).is_some() {
        rep.budget_reached = Some(rep.faces_out <= params.target_faces);
    }
    if let Some(c) = rep.controls.as_mut() {
        c.budget_reached = rep.faces_out <= params.target_faces;
        if !c.budget_reached {
            c.message = format!(
                "target_faces {} not reached: {} faces remain over {} components; {}live edges blocked by the controls when strict QEM stalled: {} by an \"inf\" edge cost, {} by protected curves",
                params.target_faces,
                rep.faces_out,
                rep.components_out,
                match c.lower_bound_faces {
                    Some(lb) => format!("the locked vertices allow no fewer than {lb} faces in the decimated components; "),
                    None => String::new(),
                },
                c.stalled_edge_inf,
                c.stalled_curve
            );
        }
    }
    Ok((out, a, rep))
}

#[cfg(test)]
mod t43_tests {
    use super::*;

    #[test]
    fn first_error_by_index_returns_the_lowest_failing_component() {
        // several failing components, produced by a parallel map as in the real run: always the lowest index wins
        for _ in 0..50 {
            let r: Vec<Result<usize>> = (0..256usize)
                .into_par_iter()
                .map(|i| if i % 17 == 5 || i % 17 == 9 { Err(Error::Invalid(format!("component {i}"))) } else { Ok(i) })
                .collect();
            let e = first_error_by_index(r).unwrap_err();
            assert!(e.to_string().contains("component 5"), "{e}");
        }
        let ok = first_error_by_index((0..4).map(Ok).collect::<Vec<Result<usize>>>()).unwrap();
        assert_eq!(ok, vec![0, 1, 2, 3]);
    }

    /// POLISH8: many disjoint parts under the small-part plan: one report row per part, shares sum to 1, and all
    /// but the protected part are dropped as sub-pixel (the per-part report no longer re-sums the visible area per part).
    #[test]
    fn part_report_covers_every_part_of_a_many_part_mesh() {
        let n = 30usize;
        let mut positions: Vec<[f64; 3]> = Vec::new();
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        for i in 0..n {
            let x = 10.0 * i as f64;
            let b = positions.len() as u32;
            positions.push([x, 0.0, 0.0]);
            positions.push([x + 1.0, 0.0, 0.0]);
            positions.push([x, 1.0, 0.0]);
            triangles.push([b, b + 1, b + 2]);
        }
        let m = TriMesh::new(positions, triangles);
        let vis = Visibility {
            score: vec![1.0; n],
            outer: vec![1.0; n],
            inner: vec![0.0; n],
            directions: 1,
            views_per_side_max: 1,
            degenerate_faces: 0,
            ground_faces: 0,
            eps: 0.0,
            eps_relative: true,
            ray_slack: 0.0,
        };
        let params = QemMultipartParams { target_faces: 10, min_component_tris: 1, part_min_px: 1.0e6, ..Default::default() };
        let (out, rep) = decimate_multipart(m, &vis, None, &params).unwrap();
        assert_eq!(rep.parts.len(), n);
        let share: f64 = rep.parts.iter().map(|p| p.vis_area_share_of_model).sum();
        assert!((share - 1.0).abs() < 1e-9, "shares sum to {share}");
        assert_eq!(rep.parts.iter().filter(|p| p.action == "dropped_px").count(), n - 1);
        assert_eq!(out.n_faces(), 1);
    }
}
