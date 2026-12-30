//! Regions: the router's per-region state and the solver / fallback data model (ROUTER_v02 1.2, 2.4; FROZEN in
//! FYM-L1b-1; L6, L8, L9, L4b, L10 only read / fill it).
//!
//! `RegionScope.claim` = during `claim()`: `FaceLabels.hint[region.label]` (None if none); during `estimate` /
//! `run_region`: the winning claim's payload (None for the fallback) (SF7).

#![warn(missing_docs)]

use crate::{
    asset::{Hash64, Surface},
    math::V3,
};

/// Global id of a seam vertex: every curve-polyline vertex and every corner has exactly one (stitch joins by it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct SeamVertexId(pub u32);

/// Segmentation PROPOSAL from a `segment.*` module: per-face label, u32::MAX = unassigned. Immutable analysis.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FaceLabels {
    /// per face: its label; u32::MAX = unassigned
    pub labels: Vec<u32>,
    /// per label, optional fitted term
    pub hint: Vec<Option<ClaimPayload>>,
}

/// The fitted form of a boundary curve between two regions (serialisable and hashable, shown in `--explain`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CurveTerm {
    /// straight segment
    Line {
        /// start point
        a: V3,
        /// end point
        b: V3,
    },
    /// circular arc
    Arc {
        /// centre
        c: V3,
        /// normal of the arc's plane
        n: V3,
        /// radius
        r: f64,
        /// start point
        from: V3,
        /// swept angle (radians)
        angle: f64,
    },
    /// full circle
    Circle {
        /// centre
        c: V3,
        /// normal of the circle's plane
        n: V3,
        /// radius
        r: f64,
    },
    /// full ellipse
    Ellipse {
        /// centre
        c: V3,
        /// normal of the ellipse's plane
        n: V3,
        /// direction of the major axis
        major: V3,
        /// semi-axis along `major`
        a: f64,
        /// the other semi-axis
        b: f64,
    },
    /// always-available fallback form (e.g. face-label boundaries)
    Polyline(Vec<V3>),
}

/// Solver-specific fitted data carried from claim() to run_region() (small; canonical JSON: hashable, explainable).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClaimPayload(pub serde_json::Value);

/// Where a region is in the router's resolution (2.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum RegionStatus {
    /// built from the labels, not resolved yet
    Proposed,
    /// a solver's claim won
    Claimed,
    /// no claim: the fallback owns it
    Fallback,
    /// its patch is produced
    Done,
    /// the owner failed; the fallback took over
    FailedToFallback,
    /// merged into another region
    Merged {
        /// the region it was merged into
        into: u32,
    },
}

/// One region of the router state: its boundary loops, owner, winning claim, budget and status.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Region {
    /// index in `Regions.regions`
    pub id: u32,
    /// source label in FaceLabels; None = unassigned component (SF7)
    pub label: Option<u32>,
    /// winning module id; None until resolved; fallback id for fallback
    pub owner: Option<&'static str>,
    /// the winning claim (evidence kept for --explain)
    pub claim: Option<crate::module::Claim>,
    /// (curve id, reversed) per loop; CCW seen from outside; first loop = outer
    pub loops: Vec<Vec<(u32, bool)>>,
    /// set by the router (2.4.4)
    pub tris_budget: Option<usize>,
    /// resolution state
    pub status: RegionStatus,
}

/// A boundary curve between two regions (or a region and the open boundary of the input).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Curve {
    /// index in `Regions.curves`
    pub id: u32,
    /// region ids; u32::MAX = open boundary of the input
    pub left: u32,
    /// the region on the other side; u32::MAX = open boundary of the input
    pub right: u32,
    /// corners; equal for a closed curve (synthetic corner if none)
    pub start: SeamVertexId,
    /// the end corner (= `start` for a closed curve)
    pub end: SeamVertexId,
    /// the fitted form (a `Polyline` when nothing better fits)
    pub term: CurveTerm,
    /// negotiated segment count (2.4.5); None before
    pub count: Option<u32>,
    /// start..=end, filled by the router before any run_region
    pub polyline: Vec<SeamVertexId>,
}

/// The router state (M1): per-face region ids, regions, curves and the global seam vertices. Lives only in
/// `Asset.regions`, built by the executor from a `FaceLabels` proposal (2.4.1), cleared by every surface change.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Regions {
    /// the surface the labels index (validity in memory)
    pub surface_gen: u64,
    /// same, for disk / trace
    pub on_surface: Hash64,
    /// per face -> region id; after resolution EVERY face has a region
    pub face_region: Vec<u32>,
    /// index = id
    pub regions: Vec<Region>,
    /// index = id
    pub curves: Vec<Curve>,
    /// positions by SeamVertexId; copied bit-equal into patches
    pub seam: Vec<V3>,
    /// by SeamVertexId
    pub is_corner: Vec<bool>,
}

/// How a region's patch meets its neighbours (SF8). `Shared` (J01, default): the patch reproduces its curves'
/// polylines and `seam_map` covers them. With `SolidUnion` (J02), a patch is a closed solid, `seam_map` is empty,
/// and the stitcher computes the union.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeamMode {
    /// J01: the patch reproduces its curves' polylines; `seam_map` covers them
    #[default]
    Shared,
    /// J02: the patch is a closed solid, `seam_map` is empty, the stitcher computes the union
    SolidUnion,
}

/// What a solver / fallback works on (M1). Built by the router; immutable for the module.
#[derive(Clone, Debug)]
pub struct RegionScope {
    /// the region id
    pub region: u32,
    /// faces of the analysed surface, sorted
    pub faces: std::sync::Arc<[u32]>,
    /// extra rings for overlap (fallback pull-back, 2.5.4), sorted
    pub margin_faces: std::sync::Arc<[u32]>,
    /// margin in fallback cells (S5: cells, not curve spacings)
    pub margin_cells: f64,
    /// during `claim()`: `FaceLabels.hint[region.label]` (None if none); during `estimate` / `run_region`: the
    /// winning claim's payload (None for the fallback) (SF7)
    pub claim: Option<ClaimPayload>,
    /// how the patch meets its neighbours (SF8)
    pub seam_mode: SeamMode,
}

/// A solver's / fallback's output for one region (M1).
#[derive(Clone, Debug)]
pub struct Patch {
    /// Tri or Poly
    pub surface: Surface,
    /// Patch vertex index -> seam vertex, sorted by patch vertex. Exactly the patch's boundary vertices.
    pub seam_map: Vec<(u32, SeamVertexId)>,
}

/// Error-vs-triangles curve (M2): points (err, tris) with err strictly increasing and tris non-increasing.
/// `err` = predicted max deviation (world units) of the region's output from the region's reference surface.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ErrCurve {
    /// (err, tris), err strictly increasing, tris non-increasing
    pub points: Vec<(f64, usize)>,
    /// the fewest triangles the module can produce for the region
    pub min_tris: usize,
}

impl ErrCurve {
    /// Triangles needed to reach error `err`: step-wise (the point with the largest err <= `err`; below the first
    /// point, the first point's count, the best the module can do), monotone non-increasing in `err`, and never
    /// below `min_tris`. An empty curve or a NaN `err` gives the most conservative answer (first point / min_tris).
    pub fn tris_at(&self, err: f64) -> usize {
        let i = self.points.partition_point(|p| p.0 <= err);
        let t = match i {
            0 => self.points.first().map_or(self.min_tris, |p| p.1),
            i => self.points[i - 1].1,
        };
        t.max(self.min_tris)
    }
}

/// Admissible segment counts a side needs on one curve (S5 count negotiation).
#[derive(Clone, Debug, serde::Serialize)]
pub struct CurveDemand {
    /// the curve id
    pub curve: u32,
    /// same err grid as the ErrCurve
    pub count_at_err: Vec<(f64, u32)>,
    /// 1 = any; quad caps: 4; cylinder grid: n_theta's factor
    pub multiple_of: u32,
    /// curves that must get the SAME count (cylinder rims)
    pub tie: Vec<u32>,
    /// the fewest segments the side accepts
    pub min: u32,
}

/// A solver's / fallback's estimate for one region (M2, S5): its error-vs-triangles curve and its per-curve count
/// demands.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Estimate {
    /// error vs triangles for the region
    pub curve: ErrCurve,
    /// one demand per boundary curve the module constrains
    pub demands: Vec<CurveDemand>,
}
