//! FYM-L1b-2: the `fymesher field` chain (ROUTER_v02 0.1 "features / field"; the design's working name was
//! `field_cli_chain`): [pre-decimate] -> features -> thin bands -> parallel NMS -> cross-field.

#![warn(missing_docs)]

use std::time::Instant;

use crate::decimate::{DecimateParams, DecimateStats};
use crate::features::{FeatureSet, VotingParams};
use crate::field::{CrossField, FieldParams, FieldReport};
use crate::{mesh::TriMesh, Error, Guides, Result};

/// The chain's settings.
#[derive(Clone, Copy, Debug)]
pub struct FieldChain<'a> {
    /// pinch split, then QEM to this many faces when the mesh has more (the work mesh goes to `save_work`)
    pub predecimate: Option<usize>,
    /// `voting` | `dihedral` | `none`; anything else is `Err(Invalid)` (checked where the CLI checked it)
    pub features: &'a str,
    /// dihedral feature angle and pre-decimation crease angle, degrees
    pub feature_angle: f64,
    /// rounds of `features::thin_bands` (0 = off; also off when `FieldParams::cluster_hops` is 0)
    pub thin_bands: usize,
    /// after thinning, feature components with fewer edges are dropped
    pub thin_min_edges: usize,
    /// chain-level parallel suppression radius in mean edge lengths (0 = off)
    pub parallel_nms: f64,
}

/// A value produced on first (and only) use.
pub type Lazy<'a, T> = Box<dyn FnOnce() -> Result<T> + 'a>;
/// A one-shot sink for the work mesh.
pub type SaveWork<'a> = Box<dyn FnOnce(&TriMesh) -> Result<()> + 'a>;

/// Inputs the CLI reads or parses lazily, called at the point where the CLI did (an input with two faults reports
/// the same one first); a caller with ready values passes closures that return them.
pub struct FieldSources<'a> {
    /// writes the work mesh (called only with `predecimate`, after the pre-decimation)
    pub save_work: SaveWork<'a>,
    /// the guides (after the pre-decimation)
    pub guides: Lazy<'a, Option<Guides>>,
    /// the voting detector's params (only for `features == "voting"`)
    pub voting: Lazy<'a, VotingParams>,
    /// the field params (after the feature detection)
    pub params: Lazy<'a, FieldParams>,
}

/// The chain's results (everything the CLI writes or reports).
pub struct FieldOut {
    /// the mesh the field lives on (pre-decimated when that ran; pinch-split whenever `predecimate` was given)
    pub mesh: TriMesh,
    /// the feature set the field was solved with (after thinning and NMS)
    pub features: FeatureSet,
    /// the cross-field
    pub field: CrossField,
    /// the solve report
    pub report: FieldReport,
    /// the field params as used
    pub params: FieldParams,
    /// (pinch vertices split, decimation stats) when the pre-decimation ran
    pub predecimate: Option<(usize, DecimateStats)>,
    /// feature edges as detected
    pub feature_edges_before_thinning: usize,
    /// edges `thin_bands` removed
    pub thin_bands_removed: usize,
    /// edges the parallel NMS dropped
    pub parallel_dropped: usize,
    /// seconds from `t0` to the end of the pre-decimation step
    pub seconds_predecimate: f64,
    /// seconds of guides + features + thinning + NMS
    pub seconds_features: f64,
}

/// Borrowed-input variant of [`FieldOut`]: `work_mesh` is `Some` iff `predecimate` was given (avoiding cloning `m_in`
/// when `predecimate` is `None`).
pub struct FieldRefOut {
    /// the working mesh when `predecimate` was given (`None` when the field was solved directly on `m_in`)
    pub work_mesh: Option<TriMesh>,
    /// the feature set the field was solved with (after thinning and NMS)
    pub features: FeatureSet,
    /// the cross-field
    pub field: CrossField,
    /// the solve report
    pub report: FieldReport,
    /// the field params as used
    pub params: FieldParams,
    /// (pinch vertices split, decimation stats) when the pre-decimation ran
    pub predecimate: Option<(usize, DecimateStats)>,
    /// feature edges as detected
    pub feature_edges_before_thinning: usize,
    /// edges `thin_bands` removed
    pub thin_bands_removed: usize,
    /// edges the parallel NMS dropped
    pub parallel_dropped: usize,
    /// seconds from `t0` to the end of the pre-decimation step
    pub seconds_predecimate: f64,
    /// seconds of guides + features + thinning + NMS
    pub seconds_features: f64,
}

/// Borrowed-input variant of [`field_chain`]: borrows `m_in` with zero `TriMesh` clone when `p.predecimate` is `None`.
pub fn field_chain_ref(m_in: &TriMesh, p: &FieldChain<'_>, t0: Instant, src: FieldSources<'_>) -> Result<FieldRefOut> {
    if p.thin_bands as u64 > crate::bounds::MAX_ITERATIONS {
        return Err(Error::Invalid(format!(
            "--thin-bands {} is above the maximum {} (each round is a pass over the mesh)",
            p.thin_bands,
            crate::bounds::MAX_ITERATIONS
        )));
    }
    if !(p.feature_angle.is_finite() && (0.0..=180.0).contains(&p.feature_angle)) {
        return Err(Error::Invalid(format!("--feature-angle must be a finite number in 0..=180, got '{}'", p.feature_angle)));
    }
    if !p.parallel_nms.is_finite() {
        return Err(Error::Invalid(format!("--parallel-nms must be finite, got '{}'", p.parallel_nms)));
    }
    let mut pre = None;
    let work_mesh = if let Some(n) = p.predecimate {
        // The pinch split runs on a copy (`m_in` is borrowed). A split that adds no vertex leaves the mesh untouched, so
        // then the copy is dropped BEFORE the decimation and `m_in` is decimated directly: the peak holds one mesh less
        // (REV-FYM-L1b4 MUST-1: +10.8 % peak RSS on ds_ico8 with the copy alive through the decimation).
        let mut split = m_in.clone();
        let pinch = split.split_pinch_vertices();
        let split = (pinch > 0).then_some(split);
        let base: &TriMesh = split.as_ref().unwrap_or(m_in);
        let owned = if base.n_faces() > n {
            let (d, st) = crate::decimate::decimate(base, &DecimateParams {
                target_faces: n, crease_deg: p.feature_angle, ..Default::default() });
            pre = Some((pinch, st));
            d
        } else {
            split.unwrap_or_else(|| m_in.clone())
        };
        (src.save_work)(&owned)?;
        Some(owned)
    } else {
        None
    };
    let m: &TriMesh = work_mesh.as_ref().unwrap_or(m_in);
    let t_pre = t0.elapsed().as_secs_f64();
    let g = (src.guides)()?;
    let fs = match p.features {
        "dihedral" => crate::detect_features(m, p.feature_angle),
        "voting" => {
            let vp = (src.voting)()?;
            crate::bounds::check_params("--feature-params", &vp)?;
            crate::features::detect_features_voting(m, &vp, g.as_ref())
        }
        "none" => FeatureSet::default(),
        f => return Err(Error::Invalid(format!("features {f}: voting | dihedral | none"))),
    };
    let fp0 = (src.params)()?;
    crate::bounds::check_params("--params", &fp0)?;
    let feature_edges_raw = fs.edges.len();
    let mut thinned = 0usize;
    let fs = if p.thin_bands > 0 && fp0.cluster_hops > 0 {
        let (t, r) = crate::features::thin_bands(m, &fs, fp0.cluster_hops, p.thin_min_edges, p.thin_bands);
        thinned = r;
        t
    } else {
        fs
    };
    let mut par_dropped = 0usize;
    let fs = if p.parallel_nms > 0.0 {
        let (t, r) = crate::features::suppress_parallel_chains(m, &fs, p.parallel_nms * m.mean_edge_length(), 0.5);
        par_dropped = r;
        t
    } else {
        fs
    };
    let t_feat = t0.elapsed().as_secs_f64() - t_pre;
    let fp = fp0.clone();
    let (cf, rep) = crate::field::cross_field(m, &fs, g.as_ref(), &fp)?;
    Ok(FieldRefOut {
        work_mesh,
        features: fs,
        field: cf,
        report: rep,
        params: fp,
        predecimate: pre,
        feature_edges_before_thinning: feature_edges_raw,
        thin_bands_removed: thinned,
        parallel_dropped: par_dropped,
        seconds_predecimate: t_pre,
        seconds_features: t_feat,
    })
}

/// The `fymesher field` chain on a loaded mesh, moved verbatim from main.rs; `t0` is the caller's start (the CLI
/// starts it before the load, so `seconds_predecimate` includes the load).
pub fn field_chain(mut m: TriMesh, p: &FieldChain<'_>, t0: Instant, src: FieldSources<'_>) -> Result<FieldOut> {
    if p.thin_bands as u64 > crate::bounds::MAX_ITERATIONS {
        return Err(Error::Invalid(format!(
            "--thin-bands {} is above the maximum {} (each round is a pass over the mesh)",
            p.thin_bands,
            crate::bounds::MAX_ITERATIONS
        )));
    }
    if !(p.feature_angle.is_finite() && (0.0..=180.0).contains(&p.feature_angle)) {
        return Err(Error::Invalid(format!("--feature-angle must be a finite number in 0..=180, got '{}'", p.feature_angle)));
    }
    if !p.parallel_nms.is_finite() {
        return Err(Error::Invalid(format!("--parallel-nms must be finite, got '{}'", p.parallel_nms)));
    }
    let mut pre = None;
    if let Some(n) = p.predecimate {
        let pinch = m.split_pinch_vertices();
        if m.n_faces() > n {
            let (d, st) = crate::decimate::decimate(&m, &DecimateParams {
                target_faces: n, crease_deg: p.feature_angle, ..Default::default() });
            m = d;
            pre = Some((pinch, st));
        }
        (src.save_work)(&m)?;
    }
    let t_pre = t0.elapsed().as_secs_f64();
    let g = (src.guides)()?;
    let fs = match p.features {
        "dihedral" => crate::detect_features(&m, p.feature_angle),
        "voting" => {
            let vp = (src.voting)()?;
            crate::bounds::check_params("--feature-params", &vp)?;
            crate::features::detect_features_voting(&m, &vp, g.as_ref())
        }
        "none" => FeatureSet::default(),
        f => return Err(Error::Invalid(format!("features {f}: voting | dihedral | none"))),
    };
    let fp0 = (src.params)()?;
    crate::bounds::check_params("--params", &fp0)?;
    let feature_edges_raw = fs.edges.len();
    let mut thinned = 0usize;
    let fs = if p.thin_bands > 0 && fp0.cluster_hops > 0 {
        let (t, r) = crate::features::thin_bands(&m, &fs, fp0.cluster_hops, p.thin_min_edges, p.thin_bands);
        thinned = r;
        t
    } else {
        fs
    };
    let mut par_dropped = 0usize;
    let fs = if p.parallel_nms > 0.0 {
        let (t, r) = crate::features::suppress_parallel_chains(&m, &fs, p.parallel_nms * m.mean_edge_length(), 0.5);
        par_dropped = r;
        t
    } else {
        fs
    };
    let t_feat = t0.elapsed().as_secs_f64() - t_pre;
    // the CLI parsed --params a second time here; the same string gives the same value
    let fp = fp0.clone();
    let (cf, rep) = crate::field::cross_field(&m, &fs, g.as_ref(), &fp)?;
    Ok(FieldOut {
        mesh: m,
        features: fs,
        field: cf,
        report: rep,
        params: fp,
        predecimate: pre,
        feature_edges_before_thinning: feature_edges_raw,
        thin_bands_removed: thinned,
        parallel_dropped: par_dropped,
        seconds_predecimate: t_pre,
        seconds_features: t_feat,
    })
}
