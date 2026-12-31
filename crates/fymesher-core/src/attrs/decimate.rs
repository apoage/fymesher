//! FYM-A3: attribute carry-through, step 3: QEM decimation that keeps UVs, normals, colours and material ids
//! (docs/design/ATTRIBUTES_v01.md section 4, own decimator, no new crate).
//!
//! 1. **Seams first.** [`seam_edges`] finds every edge whose two faces disagree on UV / normal (beyond a tolerance) /
//!    colour / material at either endpoint (plus edges with more than two faces). [`seam_controls`] traces them into
//!    [`ProtectedCurve`]s for the existing collapse controls (`decimate_controls`): collapses ALONG a seam are allowed
//!    within `curve_tol`, across it refused; seam crossings, seam ends and corners are locked. Open mesh boundaries are
//!    NOT added: the decimator already keeps boundary vertices on their boundary, and a boundary edge is no
//!    attribute discontinuity.
//!    FYM-A7 / FYM-A7v: with opt-in `normal_creases: "cost"`, NORMAL-ONLY creases (UV / colour / material continuous,
//!    only the corner normals differ) are not traced into curves ([`seam_edges_split`]); they are kept by cost (each
//!    side keeps its own wedge, the geometric quadric prices flattening). Default `"lock"` traces them as before.
//! 2. **Wedge update on collapse.** [`AttrState`] lives in the collapse loop. For a candidate collapse `(a, b) -> p`
//!    the corners around `a` and `b` are grouped into wedges (faces joined across an edge incident to `a` / `b`
//!    when their attribute at that vertex agrees; the two shared faces join the `a` wedge to the `b` wedge). Each
//!    wedge gets ONE new value at `p`: the attribute map of the wedge's incident pre-collapse triangle that is
//!    closest to `p` is evaluated at the closest point of that triangle (barycentric, clamped = extrapolation limited
//!    to the triangle). Every surviving corner of the wedge takes it, so a seam keeps one value per side. The collapse
//!    is refused when it flips a UV triangle (signed UV area changes sign or falls below `1e-6` of the old area) or
//!    stretches one: the UV Jacobian anisotropy (s1/s2) may not exceed `max_stretch` times the face's anisotropy
//!    at the start (the baseline per face id, so repeated collapses cannot compound).
//! 3. Normals: interpolated and renormalised per wedge during the collapses. Colours are interpolated, the material
//!    id follows the face. FYM-A6 (audit D7 P3-1): a corner of a surviving face around `a` / `b` may not end with a
//!    normal more than 90 degrees from that face's new winding (`dot < 0`) while it did not before; a corner that
//!    already opposed its face (from the input) does not block a collapse. FYM-A8: with `normal_fix: refuse` such a
//!    collapse is refused (`refused_normal_flip`); with `repair` (default) it is done and the offending corners'
//!    wedges are re-derived from the new geometry ([`AttrState`] `repair_normals`). With opt-in `normals: rederive`
//!    (`carry` default, `FYM-OQ-19`) every output corner normal is re-derived per wedge at the end ([`rederive_normals`]).
//!
//! Stall recovery (D1) is refused with attributes (its passes drop faces and fold topology); tables stay `3 * n_faces`
//! of the INPUT during the run and are compacted to the surviving faces at the end.

use super::WedgeAttrs;
use crate::decimate::{try_decimate_core, DecimateDetail, DecimateParams, DecimateStats};
use crate::decimate_controls::{DecimateControls, ProtectedCurve};
use crate::edges::EdgeTable;
use crate::math::*;
use crate::mesh::TriMesh;
use crate::{Error, Result};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum accepted UV anisotropy stretch multiplier (both pass 1 `max_stretch` and `relax_max_stretch`).
pub const MAX_ATTR_STRETCH: f64 = 100.0;
/// Maximum accepted relative seam curve tolerance (fraction of bounding-box diagonal, both `curve_tol` and
/// `relax_curve_tol`).
pub const MAX_ATTR_CURVE_TOL: f64 = 1.0;
/// Default UV anisotropy ceiling reached by staged relaxation when pass 1 stalls above `target_faces`.
pub const DEFAULT_RELAX_MAX_STRETCH: f64 = 8.0;
/// FYM-A9 / FYM-A9v: default `normal_weight` (`0.0` = byte-identical FYM-A8 outputs; opt-in e.g. `0.03`, default flip
/// = open owner question `FYM-OQ-20`: `0.03` reaches `11W/1T/12L` on the 24 study cells `out/attrs_v09/`, and `6W/5T/7L`
/// [`11/18 < 12/18` W+T] vs weight `0` on the 18 pre-committed held-out cells `out/attrs_v09/validate/`).
pub const DEFAULT_NORMAL_WEIGHT: f64 = 0.0;
/// Default relative seam curve tolerance ceiling reached by staged relaxation when pass 1 stalls above `target_faces`.
pub const DEFAULT_RELAX_CURVE_TOL: f64 = 0.05;

/// Knobs of the attribute-aware decimation (`DecimateParams` stays free of them: this struct goes with the tables
/// to [`decimate_attrs`]).
#[derive(Clone, Debug)]
pub struct AttrDecimateParams {
    /// Protect attribute-discontinuity edges as curves (default `true`; `false` = mutant / study switch).
    pub protect_seams: bool,
    /// UV values within this distance (per component) are equal (default `1e-5`).
    pub uv_eps: f32,
    /// Normals within this angle (degrees, `0..=90`) are equal (default `10`).
    pub normal_seam_deg: f64,
    /// Colour channels within this distance are equal (default `0.01`).
    pub color_eps: f32,
    /// Seam curve deviation tolerance relative to the bounding-box diagonal in pass 1 (`0..=1`, default `0.002`);
    /// an explicit `DecimateControls::curve_tol` wins.
    pub curve_tol: f64,
    /// Refuse a collapse in pass 1 that raises a face's UV anisotropy above this multiple of its initial anisotropy
    /// (`1..=100`, default `1.25`).
    pub max_stretch: f64,
    /// When pass 1 stalls above `target_faces`, run stepwise relaxation passes allowing collapses ALONG seams up to
    /// `relax_curve_tol` and relaxing `max_stretch` stepwise up to `relax_max_stretch` (never allowing UV flips and
    /// never crossing seams; default `true`).
    pub relax_to_budget: bool,
    /// Upper bound on `max_stretch` during staged relaxation (`1..=100`, default `8.0`).
    pub relax_max_stretch: f64,
    /// Upper bound on seam `curve_tol` (relative to bbox diagonal) during staged relaxation (`0..=1`, default `0.05`).
    pub relax_curve_tol: f64,
    /// Refuse collapses that flip a UV triangle (default `true`; `false` = mutant switch).
    pub check_flips: bool,
    /// Update the wedge values at the new position (default `true`; `false` = mutant: kept endpoint's value).
    pub update_wedges: bool,
    /// FYM-A6: refuse collapses that leave a carried corner normal opposed to its face's winding (default `true`;
    /// `false` = mutant / study switch).
    pub check_normals: bool,
    /// FYM-A8: what happens when only the carried normal objects to a collapse (`check_normals` on): `refuse` = the
    /// FYM-A6 refusal; `repair` = do the collapse and re-derive the offending corners' normal wedges from the output
    /// geometry (angle-weighted face normals). Recipe key `attributes.normal_fix: "repair" | "refuse" | "off"`
    /// (`off` = `check_normals: false`).
    pub normal_fix: NormalFix,
    /// FYM-A8 / FYM-A8v: output corner normals: `false` = carried (interpolated per wedge during the collapses, the
    /// default so authored custom / face-weighted / smooth-across-crease normals survive; default flip = `FYM-OQ-19`);
    /// `true` = opt-in re-derived from the output geometry at the end ([`rederive_normals`]: per output wedge, the
    /// angle-weighted average of its face normals; hard edges of the carried normals and sharp output edges stay
    /// split). Recipe key `attributes.normals: "carry" | "rederive"`.
    pub rederive_normals: bool,
    /// FYM-A8 (`normals: "rederive"`): two faces of a vertex share a wedge only when their geometric normals are within
    /// this angle (degrees, `0..=180`, default `30`, Blender's smooth-by-angle default) as well as their carried normals
    /// within `normal_seam_deg`. Recipe key `attributes.normals_crease_deg`.
    pub normals_crease_deg: f64,
    /// FYM-A5: how seams are treated (`locked` = the A3 rules + staged relaxation, the default; `slide` = seam vertices
    /// slide along their seam, one cost-driven pass).
    pub seam_mode: SeamMode,
    /// Retry a stalled slide from the original mesh at its achieved count, with welded but unprotected seams.
    pub slide_retry: bool,
    /// Choose between a carried-normal cost and dropping inferred sharp-edge penalties from the input seam density.
    pub texture_weights: bool,
    /// UV0 preset: slide, light texture weights and a free retry under junction pressure.
    pub textured: bool,
    /// Retain at least one face per input vertex-connected component, including open parts.
    pub keep_parts: bool,
    /// FYM-A5: weight of the attribute (texture) quadric added to the collapse cost (`0..=1e6`; `None` = 0 with
    /// `locked`, 10 with `slide`).
    pub uv_weight: Option<f64>,
    /// FYM-A5 (`slide`): soft per-side UV tolerance of a seam: a slide that moves an original seam vertex's UV
    /// (on either side) further than this from that side's new seam polyline pays the seam penalty (`0..=1`,
    /// default `0.004`, 8 texels of a 2048 texture).
    pub seam_uv_tol: f64,
    /// FYM-A5 (`slide`): hard per-side UV cap: beyond it a slide is refused (`0..=1`, default `0.016`; at least
    /// `seam_uv_tol`).
    pub seam_uv_cap: f64,
    /// FYM-A5 (`slide`): soft 3D seam tolerance relative to the bounding-box diagonal (`0..=1`, default `0.01`; an
    /// explicit `DecimateControls::curve_tol` wins); the hard 3D cap is `relax_curve_tol` (default `0.05`).
    pub slide_curve_tol: f64,
    /// FYM-A5 (`slide`): weight of the cost added per unit of squared relative excess over the soft tolerances
    /// (`0..=1e6`, default `1`: as much as a geometric error of the 3D tolerance; 0 = no penalty).
    pub seam_penalty: f64,
    /// FYM-A5 (`slide`): weight of seam constraint planes added to the geometric quadric (`0..=1e6`, default `0`
    /// = none; `1` = the crease planes' weight).
    pub seam_weight: f64,
    /// FYM-A7 / FYM-A7v: how NORMAL-ONLY creases (edges whose two faces agree in UV, colour and material and differ
    /// only in the corner normal beyond `normal_seam_deg`) are treated: `lock` = traced into protected curves like UV
    /// seams (the default, byte-identical to A3..A6), `cost` = opt-in (pending `FYM-OQ-18`), no topological lock; the
    /// two sides keep separate wedge normals and the geometric quadric (crease planes) prices flattening.
    /// Default `lock`.
    pub normal_creases: NormalCreases,
    /// FYM-A9: weight of the NORMAL-field wedge quadric (Hoppe 1999 attribute quadric over the carried corner normal)
    /// in the collapse cost, `0..=1e3`, default [`DEFAULT_NORMAL_WEIGHT`] (`0` = the bytes of FYM-A8). A unit-vector normal error `|dn|` over an
    /// area `A` costs like a height error of `normal_weight * bbox_diag * |dn|` over `A` in the geometric quadric; with
    /// a weight > 0 the carried normal of a collapsed wedge is the quadric's optimum (renormalised) instead of the
    /// closest-triangle sample. Recipe key `attributes.normal_weight`.
    pub normal_weight: f64,
    /// FYM-SK1: weight of the skin-influence term in the collapse cost (`0..=1e3`, default `0` = position-only
    /// behaviour, byte-identical): a collapse whose endpoints' influences differ by the total-variation distance `D`
    /// costs like a height error of `skin_weight * bbox_diag * D` over the area around both endpoints, so edge loops
    /// across joints survive longer. Recipe key `attributes.skin_weight`. No effect on inputs without a skin.
    pub skin_weight: f64,
    /// FYM-X3b (`seam_mode: "free"` only): a collapse of two junctions joined by a seam edge is `price`d (default:
    /// it pays one unit of the seam penalty, so tiny charts can still vanish) or `refuse`d (Hoppe 1996's rule; the
    /// junction count can then never drop). Recipe key `attributes.junction_rule`.
    pub junction_rule: JunctionRule,
    /// FYM-X3b (`free` only): seam vertices keep their place against off-seam neighbours and two seam vertices
    /// collapse onto an end point (default `true`; `false` = study switch: QEM placement as `protect_seams: false`).
    /// Recipe key `attributes.seam_place`.
    pub seam_place: bool,
    /// FYM-A13 (opt-in, diagnostics only): report the topology the run starts from and stops at
    /// (`floor_in` / `floor_out`, [`super::floor::FloorStats`]: genus, components, topological face floor, UV charts).
    /// Recipe key `attributes.diagnose_floor` (default `false`; the output mesh and tables do not change).
    pub diagnose_floor: bool,
}

/// FYM-X3b: junction-junction collapses along a seam edge in `seam_mode: "free"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JunctionRule {
    /// Allowed at a price of one seam-penalty unit (the default).
    #[default]
    Price,
    /// Refused (Hoppe 1996).
    Refuse,
}

/// FYM-A7 / FYM-A7v: treatment of normal-only creases in the attribute-aware decimation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormalCreases {
    /// Normal-only creases are protected curves (their junctions and ends are locked), the default (byte-identical to
    /// pre-A7 `--attributes`; default flip = open owner question `FYM-OQ-18`).
    #[default]
    Lock,
    /// Opt-in: normal-only creases are kept by cost, not by a lock; their vertices may collapse and each side keeps its
    /// own wedge normal (one wedge per side at the surviving vertex; `out/attrs_v06`).
    Cost,
}

impl NormalCreases {
    /// `"lock"` / `"cost"`.
    pub fn as_str(self) -> &'static str {
        match self {
            NormalCreases::Lock => "lock",
            NormalCreases::Cost => "cost",
        }
    }
}

/// FYM-A8: how a collapse is treated when the geometry and UV checks pass and only a carried corner normal would end
/// opposed to its face (`dot < 0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormalFix {
    /// FYM-A6: refuse the collapse.
    Refuse,
    /// Collapse, then re-derive the normal of every wedge (corners around a vertex joined across an edge when their
    /// normals agree within `normal_seam_deg`) that holds an offending corner: the angle-weighted average of the
    /// wedge's output face normals; when that average would oppose one of the wedge's faces, each offending corner
    /// alone takes its own face's normal (FYM-A8 default: measured 0 normal refusals on the 8-model study).
    #[default]
    Repair,
}

/// FYM-A5: seam handling of the attribute-aware decimation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeamMode {
    /// Seam vertices never move; along-seam collapses only onto an end point; staged relaxation (FYM-A3).
    #[default]
    Locked,
    /// Seam vertices slide along their seam (both sides' UVs interpolated along the collapsed edge with one
    /// parameter); junctions stay; one pass ordered by geometric + texture quadric error.
    Slide,
    /// FYM-X3b (opt-in): seams stay WELDED in 3D (one vertex, one wedge per side, 0 opened seams) but are not traced
    /// into protected curves, so charts may shrink and vanish and the budget is reachable. Rules (Hoppe 1996
    /// progressive meshes, discontinuity curves; meshoptimizer's vertex-kind table): a seam vertex keeps its place when
    /// the other end is not on a seam, a collapse between two seam vertices keeps one end point (half-edge), a collapse
    /// of two junctions (vertices of three or more wedges) along a seam edge is refused; a wedge value that would flip
    /// a UV triangle falls back to the wedge's value at the kept / the removed end; UV stretch above `max_stretch`
    /// is PRICED in the cost (hard cap [`MAX_ATTR_STRETCH`]), UV flips stay refused. One pass, texture quadric on.
    Free,
}

impl SeamMode {
    /// `"locked"` / `"slide"`.
    pub fn as_str(self) -> &'static str {
        match self {
            SeamMode::Locked => "locked",
            SeamMode::Slide => "slide",
            SeamMode::Free => "free",
        }
    }
}

impl Default for AttrDecimateParams {
    fn default() -> Self {
        AttrDecimateParams {
            protect_seams: true,
            uv_eps: 1e-5,
            normal_seam_deg: 10.0,
            color_eps: 0.01,
            curve_tol: 0.002,
            max_stretch: 1.25,
            relax_to_budget: true,
            relax_max_stretch: DEFAULT_RELAX_MAX_STRETCH,
            relax_curve_tol: DEFAULT_RELAX_CURVE_TOL,
            check_flips: true,
            update_wedges: true,
            check_normals: true,
            normal_fix: NormalFix::default(),
            rederive_normals: false,
            normals_crease_deg: 30.0,
            seam_mode: SeamMode::Locked,
            slide_retry: false,
            texture_weights: false,
            textured: false,
            keep_parts: false,
            uv_weight: None,
            seam_uv_tol: 0.004,
            seam_uv_cap: 0.016,
            slide_curve_tol: 0.01,
            seam_penalty: 1.0,
            seam_weight: 0.0,
            normal_creases: NormalCreases::default(),
            normal_weight: DEFAULT_NORMAL_WEIGHT,
            skin_weight: 0.0,
            junction_rule: JunctionRule::default(),
            seam_place: true,
            diagnose_floor: false,
        }
    }
}

impl AttrDecimateParams {
    /// Range checks; errors start with `attributes:`.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::Invalid(format!("attributes: decimate: {m}")));
        if self.slide_retry && (self.seam_mode != SeamMode::Slide || !self.protect_seams) {
            return bad("slide_retry requires seam_mode slide and protect_seams");
        }
        if !(self.uv_eps.is_finite() && self.uv_eps >= 0.0) {
            return bad("uv_eps must be finite and >= 0");
        }
        if !(self.normal_seam_deg.is_finite() && (0.0..=90.0).contains(&self.normal_seam_deg)) {
            return bad("normal_seam_deg must be finite and in 0..=90");
        }
        if !(self.color_eps.is_finite() && self.color_eps >= 0.0) {
            return bad("color_eps must be finite and >= 0");
        }
        if !(self.curve_tol.is_finite() && (0.0..=MAX_ATTR_CURVE_TOL).contains(&self.curve_tol)) {
            return bad("curve_tol must be finite and in 0..=1");
        }
        if !(self.max_stretch.is_finite() && (1.0..=MAX_ATTR_STRETCH).contains(&self.max_stretch)) {
            return bad("max_stretch must be finite and in 1..=100");
        }
        if !(self.relax_max_stretch.is_finite() && (1.0..=MAX_ATTR_STRETCH).contains(&self.relax_max_stretch)) {
            return bad("relax_max_stretch must be finite and in 1..=100");
        }
        if !(self.relax_curve_tol.is_finite() && (0.0..=MAX_ATTR_CURVE_TOL).contains(&self.relax_curve_tol)) {
            return bad("relax_curve_tol must be finite and in 0..=1");
        }
        if let Some(x) = self.uv_weight {
            if !(x.is_finite() && (0.0..=1e6).contains(&x)) {
                return bad("uv_weight must be finite and in 0..=1e6");
            }
        }
        if !(self.seam_uv_tol.is_finite() && (0.0..=1.0).contains(&self.seam_uv_tol)) {
            return bad("seam_uv_tol must be finite and in 0..=1");
        }
        if !(self.seam_uv_cap.is_finite() && (0.0..=1.0).contains(&self.seam_uv_cap)) {
            return bad("seam_uv_cap must be finite and in 0..=1");
        }
        if !(self.seam_penalty.is_finite() && (0.0..=1e6).contains(&self.seam_penalty)) {
            return bad("seam_penalty must be finite and in 0..=1e6");
        }
        if !(self.slide_curve_tol.is_finite() && (0.0..=MAX_ATTR_CURVE_TOL).contains(&self.slide_curve_tol)) {
            return bad("slide_curve_tol must be finite and in 0..=1");
        }
        if !(self.seam_weight.is_finite() && (0.0..=1e6).contains(&self.seam_weight)) {
            return bad("seam_weight must be finite and in 0..=1e6");
        }
        if !(self.normals_crease_deg.is_finite() && (0.0..=180.0).contains(&self.normals_crease_deg)) {
            return bad("normals_crease_deg must be finite and in 0..=180");
        }
        if !(self.normal_weight.is_finite() && (0.0..=1e3).contains(&self.normal_weight)) {
            return bad("normal_weight must be finite and in 0..=1e3");
        }
        if !(self.skin_weight.is_finite() && (0.0..=1e3).contains(&self.skin_weight)) {
            return bad("skin_weight must be finite and in 0..=1e3");
        }
        Ok(())
    }

    /// FYM-A8: `"off"` when `check_normals` is false, else `"refuse"` / `"repair"`.
    pub fn normal_fix_str(&self) -> &'static str {
        match (self.check_normals, self.normal_fix) {
            (false, _) => "off",
            (true, NormalFix::Refuse) => "refuse",
            (true, NormalFix::Repair) => "repair",
        }
    }

    /// The effective texture-quadric weight (`uv_weight`, else 0 with `locked` and 10 with `slide`).
    pub fn effective_uv_weight(&self) -> f64 {
        self.uv_weight.unwrap_or(match self.seam_mode {
            SeamMode::Locked => 0.0,
            SeamMode::Slide | SeamMode::Free => 10.0,
        })
    }

    /// FYM-A9v: the effective normal-quadric weight (`0` when `normals: "rederive"` discards carried normals, else `normal_weight`).
    pub fn effective_normal_weight(&self) -> f64 {
        if self.rederive_normals {
            0.0
        } else {
            self.normal_weight
        }
    }

    /// Stepwise `(max_stretch, curve_tol)` schedule executed AFTER pass 1 if the face budget is not yet reached.
    /// Every rung stays monotonically non-decreasing from `(self.max_stretch, base_curve_tol)` up to
    /// `(self.relax_max_stretch.max(self.max_stretch), self.relax_curve_tol.max(base_curve_tol))`, never disabling
    /// UV-flip refusal and never crossing seams.
    pub fn relax_stages(&self, base_curve_tol: f64) -> Vec<(f64, f64)> {
        if !self.relax_to_budget || self.seam_mode != SeamMode::Locked {
            return Vec::new();
        }
        let cap_s = self.relax_max_stretch.max(self.max_stretch);
        let cap_ct = self.relax_curve_tol.max(base_curve_tol);
        let ladder = [(2.0, 0.005), (4.0, 0.015), (8.0, 0.05), (cap_s, cap_ct)];
        let mut out = Vec::new();
        let (mut prev_s, mut prev_ct) = (self.max_stretch, base_curve_tol);
        for (rs, rct) in ladder {
            let s = rs.clamp(prev_s, cap_s);
            let ct = rct.clamp(prev_ct, cap_ct);
            if s > prev_s + 1e-12 || ct > prev_ct + 1e-12 {
                out.push((s, ct));
                prev_s = s;
                prev_ct = ct;
            }
        }
        out
    }
}

/// Corner equality under the tolerances.
struct Eq3<'a> {
    w: &'a WedgeAttrs,
    p: &'a AttrDecimateParams,
    cos_n: f64,
}

impl<'a> Eq3<'a> {
    fn new(w: &'a WedgeAttrs, p: &'a AttrDecimateParams) -> Self {
        Eq3 { w, p, cos_n: p.normal_seam_deg.to_radians().cos() }
    }
    /// Do corners `ca` (face `fa`) and `cb` (face `fb`) carry the same attribute values (and the faces the same material)?
    fn same(&self, fa: usize, ca: usize, fb: usize, cb: usize) -> bool {
        self.same_k(fa, ca, fb, cb, true)
    }
    /// [`Eq3::same`]; `with_normal = false` ignores the normals (FYM-A7: normal-only crease test).
    fn same_k(&self, fa: usize, ca: usize, fb: usize, cb: usize, with_normal: bool) -> bool {
        let w = self.w;
        if !w.material.is_empty() && w.material[fa] != w.material[fb] {
            return false;
        }
        if !w.uv0.is_empty() {
            let (x, y) = (w.uv0[ca], w.uv0[cb]);
            if (x[0] - y[0]).abs() > self.p.uv_eps || (x[1] - y[1]).abs() > self.p.uv_eps {
                return false;
            }
        }
        // FYM-W1: a discontinuity in ANY carried UV set is a seam (TEXCOORD_1..3 with the same `uv_eps`)
        for t in w.uv_extra.iter().filter(|t| !t.is_empty()) {
            let (x, y) = (t[ca], t[cb]);
            if (x[0] - y[0]).abs() > self.p.uv_eps || (x[1] - y[1]).abs() > self.p.uv_eps {
                return false;
            }
        }
        if with_normal && !w.normal.is_empty() {
            let (x, y) = (w.normal[ca], w.normal[cb]);
            let (x, y) = ([x[0] as f64, x[1] as f64, x[2] as f64], [y[0] as f64, y[1] as f64, y[2] as f64]);
            let (lx, ly) = (norm(x), norm(y));
            if lx > 0.0 && ly > 0.0 && dot(x, y) < self.cos_n * lx * ly {
                return false;
            }
        }
        if !w.color0.is_empty() {
            let (x, y) = (w.color0[ca], w.color0[cb]);
            if (0..4).any(|k| (x[k] - y[k]).abs() > self.p.color_eps) {
                return false;
            }
        }
        true
    }
}

/// An undirected edge as a sorted `(lo, hi)` vertex pair.
pub type Edge = (u32, u32);

/// Sorted `(lo, hi)` vertex pairs of the attribute-discontinuity edges of `m` (see the module doc). With no table in
/// `w` the result is empty (edges with more than two faces still count).
pub fn seam_edges(m: &TriMesh, w: &WedgeAttrs, p: &AttrDecimateParams) -> Vec<(u32, u32)> {
    let (mut hard, crease) = seam_edges_split(m, w, p);
    if !crease.is_empty() {
        hard.extend(crease);
        hard.sort_unstable();
    }
    hard
}

/// FYM-A7: [`seam_edges`] split into `(hard, normal_only)`: `normal_only` = 2-face edges whose faces agree in UV,
/// colour and material at both endpoints and differ only in the corner normal (a hard-shading crease); `hard` = the
/// rest (UV / colour / material seams and edges with more than two faces). Both sorted.
pub fn seam_edges_split(m: &TriMesh, w: &WedgeAttrs, p: &AttrDecimateParams) -> (Vec<Edge>, Vec<Edge>) {
    let (hard, crease, _) = seam_census(m, w, p);
    (hard, crease)
}

fn seam_census(m: &TriMesh, w: &WedgeAttrs, p: &AttrDecimateParams) -> (Vec<Edge>, Vec<Edge>, usize) {
    let et = EdgeTable::build(&m.triangles);
    let eq = Eq3::new(w, p);
    let has_attr = !w.is_empty();
    let slot = |f: usize, v: u32| m.triangles[f].iter().position(|&x| x == v);
    let mut out = Vec::new();
    let mut crease = Vec::new();
    for e in 0..et.len() {
        let s = et.incidences(e);
        let (a, b) = crate::edges::unkey(et.keys[e]);
        if s.len() > 2 {
            out.push((a, b));
            continue;
        }
        if s.len() != 2 || !has_attr {
            continue;
        }
        let (f0, f1) = ((s[0] >> 2) as usize, (s[1] >> 2) as usize);
        let differs = [a, b].iter().any(|&v| match (slot(f0, v), slot(f1, v)) {
            (Some(c0), Some(c1)) => !eq.same(f0, 3 * f0 + c0, f1, 3 * f1 + c1),
            _ => false,
        });
        if differs {
            let normal_only = !w.normal.is_empty()
                && [a, b].iter().all(|&v| match (slot(f0, v), slot(f1, v)) {
                    (Some(c0), Some(c1)) => eq.same_k(f0, 3 * f0 + c0, f1, 3 * f1 + c1, false),
                    _ => true,
                });
            if normal_only {
                crease.push((a, b));
            } else {
                out.push((a, b));
            }
        }
    }
    (out, crease, et.len())
}

/// Total 3D length of the given edges.
pub fn edges_length(m: &TriMesh, edges: &[(u32, u32)]) -> f64 {
    edges.iter().map(|&(a, b)| dist(m.positions[a as usize], m.positions[b as usize])).sum()
}

/// Trace seam edges into polylines: split at vertices whose seam degree is not 2, then the pure cycles. A loop that
/// returns to its junction becomes a closed curve with that junction as a corner.
pub fn trace_curves(seams: &[(u32, u32)]) -> Vec<ProtectedCurve> {
    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(a, b) in seams {
        if a == b {
            continue;
        }
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    for v in adj.values_mut() {
        v.sort_unstable();
        v.dedup();
    }
    let ek = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let mut used: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut curves = Vec::new();
    let junctions: Vec<u32> = adj.iter().filter(|(_, n)| n.len() != 2).map(|(&v, _)| v).collect();
    let walk = |start: u32, first: u32, used: &mut BTreeSet<(u32, u32)>| -> Vec<u32> {
        let mut path = vec![start, first];
        used.insert(ek(start, first));
        loop {
            let cur = *path.last().expect("non-empty");
            let nb = &adj[&cur];
            if nb.len() != 2 {
                break;
            }
            let prev = path[path.len() - 2];
            let next = if nb[0] == prev { nb[1] } else { nb[0] };
            if used.contains(&ek(cur, next)) {
                break;
            }
            used.insert(ek(cur, next));
            path.push(next);
        }
        path
    };
    for &j in &junctions {
        for &n in &adj[&j] {
            if used.contains(&ek(j, n)) {
                continue;
            }
            let mut path = walk(j, n, &mut used);
            if path.len() >= 3 && path[0] == *path.last().expect("non-empty") {
                path.pop();
                curves.push(ProtectedCurve { vertices: path, closed: true, corners: vec![j] });
            } else {
                curves.push(ProtectedCurve { vertices: path, closed: false, corners: Vec::new() });
            }
        }
    }
    for (&v, nb) in &adj {
        if nb.len() != 2 || used.contains(&ek(v, nb[0])) {
            continue;
        }
        let mut path = walk(v, nb[0], &mut used);
        // pure cycle: the walk ends when it meets the used edge back at `v`
        if path.last() == Some(&v) {
            path.pop();
        }
        if path.len() >= 3 {
            curves.push(ProtectedCurve { vertices: path, closed: true, corners: Vec::new() });
        }
    }
    curves
}

/// The seam curves as collapse controls, merged into `base` (the caller's own controls: their curves, locks and edge
/// costs stay; `curve_tol` = theirs when set).
pub fn seam_controls(seams: &[(u32, u32)], curve_tol: f64, base: Option<&DecimateControls>) -> DecimateControls {
    let mut c = base.cloned().unwrap_or(DecimateControls {
        version: 1,
        locked_vertices: Vec::new(),
        edge_cost: Vec::new(),
        protected_curves: Vec::new(),
        curve_tol: None,
        ids: Default::default(),
    });
    c.protected_curves.extend(trace_curves(seams));
    if c.curve_tol.is_none() {
        c.curve_tol = Some(curve_tol);
    }
    c
}

/// New attribute values of one wedge.
#[derive(Clone, Copy, Debug)]
struct Val {
    uv: [f32; 2],
    normal: [f32; 3],
    color: [f32; 4],
    /// FYM-W1: TEXCOORD_1..3 (carried like `uv`)
    uvx: [[f32; 2]; super::MAX_EXTRA_UV_SETS],
    /// FYM-SK1: joint influences (carried by the kept vertex, never interpolated: see `attrs::skin`)
    skin: super::skin::SkinW,
}

/// What [`AttrState::plan`] decided: corner index -> new value; per wedge group its corners and the wedge ids it
/// merges (FYM-A5 texture quadrics).
#[derive(Default)]
pub(crate) struct Plan {
    set: Vec<(usize, Val)>,
    merge: Vec<(Vec<usize>, Vec<u32>)>,
    /// FYM-A8: corners whose normal this collapse re-derives (`normal_fix: repair`).
    repaired: usize,
    /// FYM-A7: 0 = no normal crease touched, 1 = along a crease, 2 = across / onto a crease vertex.
    crease: u8,
    /// FYM-X3b: wedge values that fell back to an end point's value.
    fallbacks: usize,
    /// FYM-X3b: a face went over the soft stretch cap (priced, not refused).
    priced: bool,
}

#[allow(clippy::needless_range_loop)]
fn lerp_val(a: Val, b: Val, t: f64) -> Val {
    if t == 0.0 {
        return a;
    }
    if t == 1.0 {
        return b;
    }
    let l = |x: f32, y: f32| (x as f64 + (y as f64 - x as f64) * t) as f32;
    let mut v = Val { uv: [l(a.uv[0], b.uv[0]), l(a.uv[1], b.uv[1])], normal: [0.0; 3], color: [0.0; 4], uvx: a.uvx, skin: a.skin };
    for (s, x) in v.uvx.iter_mut().enumerate() {
        *x = [l(a.uvx[s][0], b.uvx[s][0]), l(a.uvx[s][1], b.uvx[s][1])];
    }
    for k in 0..3 {
        v.normal[k] = l(a.normal[k], b.normal[k]);
    }
    for k in 0..4 {
        v.color[k] = l(a.color[k], b.color[k]);
    }
    let ln = ((v.normal[0] as f64).powi(2) + (v.normal[1] as f64).powi(2) + (v.normal[2] as f64).powi(2)).sqrt();
    if ln > 1e-12 {
        for x in v.normal.iter_mut() {
            *x = (*x as f64 / ln) as f32;
        }
    } else {
        v.normal = a.normal;
    }
    v
}

/// Per-pass summary of the attribute-aware decimation (pass 1 = strict, pass 2+ = staged relaxation).
#[derive(Clone, Debug, Default, Serialize)]
pub struct AttrRelaxPass {
    /// 1-based pass number (`1` = strict pass, `2+` = staged relaxation passes).
    pub pass: usize,
    /// UV anisotropy stretch bound active during this pass.
    pub max_stretch: f64,
    /// Relative seam curve tolerance (fraction of bbox diagonal) active during this pass.
    pub curve_tol: f64,
    /// Live faces entering this pass.
    pub faces_in: usize,
    /// Live faces leaving this pass.
    pub faces_out: usize,
    /// Faces removed during this pass (`faces_in - faces_out`).
    pub faces_removed: usize,
    /// Collapses refused for UV flip during this pass.
    pub refused_uv_flip: usize,
    /// Collapses refused for UV stretch during this pass.
    pub refused_uv_stretch: usize,
    /// Collapses refused because a carried normal would oppose its face during this pass (FYM-A6).
    pub refused_normal_flip: usize,
}

/// Refusal counters + totals of the attribute path.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AttrDecimateReport {
    /// Face count of the discarded slide, if a free retry replaced it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slide_retry_faces: Option<usize>,
    /// Seam edges of the input.
    pub seam_edges_in: usize,
    /// Seam edges of the output (re-derived from the output tables).
    pub seam_edges_out: usize,
    /// 3D length of the input seam edges.
    pub seam_length_in: f64,
    /// 3D length of the output seam edges.
    pub seam_length_out: f64,
    /// Protected seam curves.
    pub seam_curves: usize,
    /// Collapses that updated wedges.
    pub wedge_updates: usize,
    /// Collapses refused because a UV triangle would flip or degenerate.
    pub refused_uv_flip: usize,
    /// Collapses refused because a UV triangle would stretch beyond `max_stretch`.
    pub refused_uv_stretch: usize,
    /// Collapses refused because a carried corner normal would point more than 90 degrees away from its surviving
    /// face's winding where it did not before (FYM-A6, audit D7 P3-1).
    pub refused_normal_flip: usize,
    /// Corners of the output whose carried normal opposes the face's winding (`dot < 0`), and the same count on the
    /// input: the collapse check keeps `normals_opposed_out` from growing beyond what the input carried.
    pub normals_opposed_in: usize,
    /// See `normals_opposed_in`.
    pub normals_opposed_out: usize,
    /// FYM-A8: `"repair"`, `"refuse"` or `"off"` (`attributes.normal_fix`).
    pub normal_fix: String,
    /// FYM-A8: corners whose normal was re-derived from the output geometry (`normal_fix: "repair"`).
    pub normals_repaired: usize,
    /// FYM-A8: collapses that re-derived at least one corner normal.
    pub normal_repair_collapses: usize,
    /// FYM-A8: `"carry"` or `"rederive"` (`attributes.normals`).
    pub normals: String,
    /// FYM-A8 (`normals: "rederive"`): output corners whose normal changed by more than 1 degree.
    pub normals_rederived: usize,
    /// UV triangles of the output whose signed UV area has the opposite sign of the input's (face by face, only
    /// faces with a non-degenerate input UV triangle): the flip count.
    pub uv_flips_out: usize,
    /// FYM-A10 (GLM-R11 F4): the same count for each carried extra UV set (`uv_flips_out_sets[i]` = `TEXCOORD_{i+1}`);
    /// absent when the input has no extra set. The refusal checks stay on `uv0` only: this counter makes that visible.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub uv_flips_out_sets: Vec<usize>,
    /// P95 of the per-face UV anisotropy ratio (output / initial) over the surviving faces.
    pub stretch_p95: f64,
    /// True when `faces_out <= target_faces`.
    pub budget_reached: bool,
    /// True when at least one staged relaxation pass ran after pass 1.
    pub relaxed: bool,
    /// Per-pass removal counts and active thresholds (`passes[0]` = strict pass 1).
    pub passes: Vec<AttrRelaxPass>,
    /// Empty when `budget_reached`; otherwise explains why the budget could not be reached without UV flips or seam crossings.
    pub budget_message: String,
    /// FYM-E1: whether the error bound (stall guard) was on.
    pub stall_guard: bool,
    /// FYM-E1: why the loop ended with the guard on: `target`, `error_bound` or `no_legal_collapse` (empty when off).
    pub stopped: String,
    /// FYM-A5: `"locked"` or `"slide"`.
    pub seam_mode: String,
    /// FYM-A5: seam edges of the input shared by exactly two faces (the 3D edge both sides use).
    pub seam_edges_shared_in: usize,
    /// FYM-A5: the same count on the output.
    pub seam_edges_shared_out: usize,
    /// FYM-A5: boundary loops (connected chains of edges with one face) of the input.
    pub boundary_loops_in: usize,
    /// FYM-A5: boundary loops of the output.
    pub boundary_loops_out: usize,
    /// FYM-A5 crack check: output seam edges not shared by exactly two faces plus new boundary loops
    /// (`boundary_loops_out - boundary_loops_in` when positive). 0 = no seam opened.
    pub opened_seams: usize,
    /// FYM-A7: `"lock"` or `"cost"` (see [`NormalCreases`]).
    pub normal_creases: String,
    /// FYM-A7: normal-only crease edges of the input (included in `seam_edges_in`).
    pub normal_crease_edges_in: usize,
    /// FYM-A7: normal-only crease edges of the output (included in `seam_edges_out`).
    pub normal_crease_edges_out: usize,
    /// FYM-A7: vertices locked by the protected seam curves of this run (curve ends, corners, crossings).
    pub locked_junctions: usize,
    /// FYM-A7: vertices the curves would lock with `normal_creases: "lock"` (equals `locked_junctions` in that mode).
    pub locked_junctions_lock: usize,
    /// FYM-A7 (`cost`): accepted collapses ALONG a normal crease (the collapsed edge was a normal-only crease edge:
    /// the crease got shorter).
    pub crease_collapses_along: usize,
    /// FYM-A7 (`cost`): accepted collapses that touched a normal crease vertex without running along the crease.
    pub crease_collapses_across: usize,
    /// FYM-A9: `attributes.normal_weight` of the run (omitted when 0, so FYM-A8 reports keep their bytes).
    #[serde(skip_serializing_if = "is_zero")]
    pub normal_weight: f64,
    /// FYM-SK1: `attributes.skin_weight` of the run on a skinned input (omitted when 0).
    #[serde(skip_serializing_if = "is_zero")]
    pub skin_weight: f64,
    /// FYM-X3b (`seam_mode: "free"`): collapses refused because both ends are junctions joined by a seam edge
    /// (Hoppe 1996: the seam network keeps its junctions apart). Omitted when 0.
    #[serde(skip_serializing_if = "is_zero_u")]
    pub refused_junction: usize,
    /// FYM-X3b (`free`, `junction_rule: "price"`): accepted collapses that merged two junctions along a seam edge.
    /// Omitted when 0.
    #[serde(skip_serializing_if = "is_zero_u")]
    pub junction_merges: usize,
    /// FYM-X3b (`free`): collapses refused because a seam vertex met an off-seam boundary vertex (each would have to
    /// keep its place). Omitted when 0.
    #[serde(skip_serializing_if = "is_zero_u")]
    pub refused_seam_place: usize,
    /// FYM-X3b (`free`): wedge values that would have flipped a UV triangle and fell back to the wedge's value at an
    /// end point (accepted collapses only). Omitted when 0.
    #[serde(skip_serializing_if = "is_zero_u")]
    pub flip_fallbacks: usize,
    /// FYM-X3b (`free`): accepted collapses whose UV stretch exceeded `max_stretch` and paid for it in the cost.
    /// Omitted when 0.
    #[serde(skip_serializing_if = "is_zero_u")]
    pub stretch_priced: usize,
    /// FYM-A11 (only when the budget was NOT reached): per-reason counts of the core refusals during the run
    /// (link condition, boundary pinch, degenerate / normal-flip / min-angle, locked, non-manifold edge).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_refusals: Option<crate::decimate::RefusalCounts>,
    /// FYM-A11 (only when the budget was NOT reached): every live edge of the output, classified by the first core
    /// rule that blocks its collapse at the stop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_edges: Option<crate::decimate::RefusalCounts>,
    /// FYM-A11 (with `stall_edges`): live edges of the output that pass every core rule (blocked only by the attribute
    /// rules, the error bound, or not reached), and all live edges.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_edges_core_legal: Option<usize>,
    /// See `stall_edges_core_legal`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_edges_live: Option<usize>,
    /// FYM-A13 (`attributes.diagnose_floor` only): topology of the input of this run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floor_in: Option<super::floor::FloorStats>,
    /// FYM-A13 (`attributes.diagnose_floor` only): topology of the output (where the run stopped).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floor_out: Option<super::floor::FloorStats>,
    /// FYM-A15: why the run stopped above its budget and the UV-layout floor below which only a re-bake reaches the
    /// target (present only when the budget is missed and `uv0` is carried, so reports of reached budgets keep their
    /// bytes).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_uv_floor: Option<KeepUvFloor>,
}

/// FYM-A15: output vertices by the reason they stay (first match in this order).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct LockCensus {
    /// On an edge with three or more faces.
    pub nonmanifold: usize,
    /// On a mesh boundary edge.
    pub boundary: usize,
    /// Between faces of different materials.
    pub material_border: usize,
    /// Chart corner: a UV / colour seam vertex whose seam degree is not 2 (junction or seam end; locked in
    /// `seam_mode: "locked"` and `"slide"`).
    pub chart_corner: usize,
    /// On a UV / colour seam with seam degree 2 (slides along it, never across).
    pub seam_vertex: usize,
    /// On a normal-only crease (no UV seam).
    pub crease_vertex: usize,
    /// None of the above.
    pub interior: usize,
}

/// FYM-A15: the floor of a keep-UV decimation that missed its budget (see `docs/API.md`, FYM-A15).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct KeepUvFloor {
    /// UV charts of the input (faces joined across two-face edges that are no UV / colour / material seam and not
    /// non-manifold).
    pub charts: usize,
    /// Chart corners of the input counted per chart border loop (`max(3, junctions and seam ends on the loop)`).
    pub chart_corners: usize,
    /// Lower bound on the faces of any decimation that keeps every input chart and its corners (sum over charts of
    /// `max(1, corners - 4 + 4 g + 2 h)`, `attrs::floor::patch_floor`): below it the UV layout itself must change
    /// (charts vanish or a re-bake makes a new layout).
    pub layout_floor_faces: usize,
    /// The same bound for this run's own seam set and locks (normal creases included when they are locked).
    pub lock_floor_faces: usize,
    /// Output vertices by the reason they stay.
    pub at_stop: LockCensus,
    /// The dominant reason the run stopped: `uv_layout` (at most 5 % above `lock_floor_faces`), `error_bound`,
    /// `attribute_refusals` (live edges legal for the core blocked by UV flip / stretch / normal checks), or the core
    /// rule that blocks the most live edges (`locked`, `link_condition`, `boundary_pinch`, `degenerate_face`,
    /// `normal_flip`, `min_angle`, `nonmanifold_edge`).
    pub cause: String,
    /// The one line `run --attributes` prints on stderr.
    pub message: String,
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

fn is_zero_u(x: &usize) -> bool {
    *x == 0
}

/// Connected components of the edges with exactly one face (boundary loops) and the edge counts by degree.
fn boundary_loops(m: &TriMesh) -> usize {
    let et = EdgeTable::build(&m.triangles);
    let mut parent: BTreeMap<u32, u32> = BTreeMap::new();
    fn find(p: &mut BTreeMap<u32, u32>, mut x: u32) -> u32 {
        while p[&x] != x {
            let nx = p[&p[&x]];
            p.insert(x, nx);
            x = nx;
        }
        x
    }
    for e in 0..et.len() {
        if et.incidences(e).len() != 1 {
            continue;
        }
        let (a, b) = crate::edges::unkey(et.keys[e]);
        parent.entry(a).or_insert(a);
        parent.entry(b).or_insert(b);
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent.insert(ra.max(rb), ra.min(rb));
        }
    }
    let keys: Vec<u32> = parent.keys().copied().collect();
    keys.into_iter().filter(|&v| find(&mut parent, v) == v).count()
}

/// Seam edges shared by exactly two faces.
fn shared_seams(m: &TriMesh, seams: &[(u32, u32)]) -> usize {
    let et = EdgeTable::build(&m.triangles);
    let mut deg: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::with_capacity(et.len());
    for e in 0..et.len() {
        deg.insert(crate::edges::unkey(et.keys[e]), et.incidences(e).len());
    }
    seams.iter().filter(|&&(a, b)| deg.get(&(a.min(b), a.max(b))) == Some(&2)).count()
}

/// FYM-A5: quadric in `R^5` = (position, `s` * UV) of Garland & Heckbert 1998 ("Simplifying surfaces with color and
/// texture using quadric error metrics", section 4): for a triangle with points `q0, q1, q2` in `R^5` and an
/// orthonormal basis `e1, e2` of its plane, `Q(x) = x^T A x + 2 b^T x + c` with `A = I - e1 e1^T - e2 e2^T`,
/// `b = (q0.e1) e1 + (q0.e2) e2 - q0`, `c = q0.q0 - (q0.e1)^2 - (q0.e2)^2` = the squared distance of `x` to the
/// plane; area weighted. One per WEDGE (Hoppe 1998/1999: a seam vertex carries one per side), so a collapse is costed
/// by how far each side's texture point moves off the surface-and-texture of the faces it came from.
#[derive(Clone, Copy, Default)]
struct Q5 {
    a: [f64; 15],
    b: [f64; 5],
    c: f64,
}

#[inline]
fn ix5(i: usize, j: usize) -> usize {
    let (i, j) = if i <= j { (i, j) } else { (j, i) };
    // row-major upper triangle of a 5x5
    i * 5 - i * (i + 1) / 2 + j
}

#[allow(clippy::needless_range_loop)]
impl Q5 {
    fn from_tri(q: [[f64; 5]; 3], w: f64) -> Option<Q5> {
        let d = |x: [f64; 5], y: [f64; 5]| (0..5).map(|k| x[k] * y[k]).sum::<f64>();
        let sub5 = |x: [f64; 5], y: [f64; 5]| [x[0] - y[0], x[1] - y[1], x[2] - y[2], x[3] - y[3], x[4] - y[4]];
        let mut e1 = sub5(q[1], q[0]);
        let l1 = d(e1, e1).sqrt();
        if l1.is_nan() || l1 <= 0.0 {
            return None;
        }
        e1 = e1.map(|x| x / l1);
        let v = sub5(q[2], q[0]);
        let t = d(v, e1);
        let mut e2 = [0.0; 5];
        for k in 0..5 {
            e2[k] = v[k] - t * e1[k];
        }
        let l2 = d(e2, e2).sqrt();
        if l2.is_nan() || l2 <= 1e-12 * l1 {
            return None;
        }
        e2 = e2.map(|x| x / l2);
        let (p1, p2) = (d(q[0], e1), d(q[0], e2));
        let mut out = Q5::default();
        for i in 0..5 {
            for j in i..5 {
                let id = if i == j { 1.0 } else { 0.0 };
                out.a[ix5(i, j)] = w * (id - e1[i] * e1[j] - e2[i] * e2[j]);
            }
            out.b[i] = w * (p1 * e1[i] + p2 * e2[i] - q[0][i]);
        }
        out.c = w * (d(q[0], q[0]) - p1 * p1 - p2 * p2);
        Some(out)
    }
    fn add(&mut self, o: &Q5) {
        for k in 0..15 {
            self.a[k] += o.a[k];
        }
        for k in 0..5 {
            self.b[k] += o.b[k];
        }
        self.c += o.c;
    }
    fn eval(&self, x: [f64; 5]) -> f64 {
        let mut s = self.c;
        for i in 0..5 {
            s += self.a[ix5(i, i)] * x[i] * x[i] + 2.0 * self.b[i] * x[i];
            for j in (i + 1)..5 {
                s += 2.0 * self.a[ix5(i, j)] * x[i] * x[j];
            }
        }
        s
    }
}

/// FYM-A9: the NORMAL-field quadric of a wedge in Hoppe's form (H. Hoppe, "New quadric metric for simplifying meshes
/// with appearance attributes", IEEE Visualization 1999, section 3): on each face the carried corner normal is
/// interpolated linearly, `n_k(p) = g_k . p + d_k` (`g_k` in the face plane, so a point off the plane takes the value
/// of its projection), and the wedge's error of a new vertex `(p, n)` is `sum_f A_f sum_k (g_k . p + d_k - n_k)^2`.
/// The geometric part of Hoppe's metric is the decimator's own vertex quadric, so only the attribute block is kept:
/// `O(m)` storage (23 floats for the 3 normal components) instead of the `(3 + m)^2 / 2` of the Garland & Heckbert
/// 1998 form, and the normal error is measured on its own (not as a distance in a mixed position-normal space).
/// Positions are taken relative to `origin` (the input's bounding-box centre) so `d_k` stays small.
#[derive(Clone, Copy, Default)]
struct NQ {
    /// `sum A sum_k g_k g_k^T` (upper triangle xx, xy, xz, yy, yz, zz).
    gpp: [f64; 6],
    /// `sum A sum_k d_k g_k`.
    bp: [f64; 3],
    /// Row k = `sum A g_k`.
    gnp: [[f64; 3]; 3],
    /// `sum A d_k`.
    bn: [f64; 3],
    /// `sum A`.
    a: f64,
    /// `sum A sum_k d_k^2`.
    c: f64,
}

impl NQ {
    /// The quadric of one face with points `p` (relative to the origin), corner normals `n` and area `w`; `None` for a
    /// degenerate face.
    #[allow(clippy::needless_range_loop)]
    fn from_tri(p: [V3; 3], n: [[f64; 3]; 3], w: f64) -> Option<NQ> {
        let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let (m11, m12, m22) = (dot(e1, e1), dot(e1, e2), dot(e2, e2));
        let det = m11 * m22 - m12 * m12;
        if !(w.is_finite() && w > 0.0 && det.is_finite() && det > (1e-24 * m11 * m22).max(f64::MIN_POSITIVE)) {
            return None;
        }
        let mut out = NQ { a: w, ..Default::default() };
        for k in 0..3 {
            let (r1, r2) = (n[1][k] - n[0][k], n[2][k] - n[0][k]);
            let al = (m22 * r1 - m12 * r2) / det;
            let be = (m11 * r2 - m12 * r1) / det;
            let g = [al * e1[0] + be * e2[0], al * e1[1] + be * e2[1], al * e1[2] + be * e2[2]];
            let d = n[0][k] - dot(g, p[0]);
            out.gpp[0] += w * g[0] * g[0];
            out.gpp[1] += w * g[0] * g[1];
            out.gpp[2] += w * g[0] * g[2];
            out.gpp[3] += w * g[1] * g[1];
            out.gpp[4] += w * g[1] * g[2];
            out.gpp[5] += w * g[2] * g[2];
            for j in 0..3 {
                out.bp[j] += w * d * g[j];
                out.gnp[k][j] = w * g[j];
            }
            out.bn[k] = w * d;
            out.c += w * d * d;
        }
        if !(out.c.is_finite()
            && out.a.is_finite()
            && out.gpp.iter().all(|x| x.is_finite())
            && out.bp.iter().all(|x| x.is_finite())
            && out.bn.iter().all(|x| x.is_finite())
            && out.gnp.iter().all(|r| r.iter().all(|x| x.is_finite())))
        {
            return None;
        }
        Some(out)
    }
    fn add(&mut self, o: &NQ) {
        for k in 0..6 {
            self.gpp[k] += o.gpp[k];
        }
        for k in 0..3 {
            self.bp[k] += o.bp[k];
            self.bn[k] += o.bn[k];
            for j in 0..3 {
                self.gnp[k][j] += o.gnp[k][j];
            }
        }
        self.a += o.a;
        self.c += o.c;
    }
    /// The interpolated normal the wedge's faces predict at `p`, area averaged (`sum A n(p) / sum A`): the
    /// minimiser over `n` of [`NQ::eval`] at fixed `p` (not renormalised; `None` without area).
    fn optimum(&self, p: V3) -> Option<[f64; 3]> {
        if self.a.is_nan() || self.a <= 0.0 {
            return None;
        }
        Some([0, 1, 2].map(|k| (dot(self.gnp[k], p) + self.bn[k]) / self.a))
    }
    fn eval(&self, p: V3, n: [f64; 3]) -> f64 {
        let g = &self.gpp;
        let (x, y, z) = (p[0], p[1], p[2]);
        let pp = g[0] * x * x + g[3] * y * y + g[5] * z * z + 2.0 * (g[1] * x * y + g[2] * x * z + g[4] * y * z);
        let mut s = self.c + pp + 2.0 * dot(self.bp, p) + self.a * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for k in 0..3 {
            s -= 2.0 * n[k] * (dot(self.gnp[k], p) + self.bn[k]);
        }
        if s.is_finite() && s > 0.0 {
            s
        } else {
            0.0
        }
    }
}

/// FYM-A5: per-corner wedge ids and the wedges' texture quadrics; FYM-A9: and their normal quadrics.
struct WedgeQ {
    wid: Vec<u32>,
    /// Texture quadrics (empty when the texture term is off).
    q: Vec<Q5>,
    /// UV -> surface length scale (`sqrt(sum 3D area / sum UV area)`).
    s: f64,
    weight: f64,
    /// FYM-A9: normal quadrics (empty when `normal_weight` is 0 or the input has no normals).
    nq: Vec<NQ>,
    /// FYM-A9: `(normal_weight * bbox_diag)^2`.
    nweight: f64,
    /// FYM-A9: origin of the normal quadrics' positions.
    origin: V3,
}

/// The wedge groups of a candidate collapse: nodes `(face, slot, side)`, their root, and per root the new value.
struct Groups {
    nodes: Vec<(u32, usize, u8)>,
    roots: Vec<usize>,
    vals: Vec<(usize, Val)>,
    /// FYM-X3b: wedges whose value fell back to an end point's value (a closest-triangle value would flip).
    fallbacks: usize,
}

/// Live per-corner tables during the collapse loop.
pub(crate) struct AttrState {
    pub(crate) w: WedgeAttrs,
    p: AttrDecimateParams,
    eq_cos: f64,
    base_curve_tol: f64,
    relax_stages: Vec<(f64, f64)>,
    aniso0: Vec<f64>,
    uv_area0: Vec<f64>,
    wq: Option<WedgeQ>,
    seam_set: std::collections::HashSet<(u32, u32)>,
    /// FYM-X3b: bounding-box diagonal of the input (scale of the stretch price).
    diag: f64,
    pub(crate) report: AttrDecimateReport,
    /// FYM-SK1: `(skin_weight * bbox_diag)^2` (0 = off or no skin)
    skin_k: f64,
}

fn uv_area(u: [[f32; 2]; 3]) -> f64 {
    let (a, b, c) = (u[0], u[1], u[2]);
    0.5 * (((b[0] - a[0]) as f64) * ((c[1] - a[1]) as f64) - ((b[1] - a[1]) as f64) * ((c[0] - a[0]) as f64))
}

/// Anisotropy s1/s2 of the map from the 3D triangle `p` to the UV triangle `u` (`INF` when either is degenerate).
fn anisotropy(p: [V3; 3], u: [[f32; 2]; 3]) -> f64 {
    let e1 = sub(p[1], p[0]);
    let e2 = sub(p[2], p[0]);
    let l1 = norm(e1);
    if l1 <= 0.0 {
        return f64::INFINITY;
    }
    let x2 = dot(e1, e2) / l1;
    let y2 = norm(cross(e1, e2)) / l1;
    if y2 <= 1e-300 {
        return f64::INFINITY;
    }
    let d1 = [(u[1][0] - u[0][0]) as f64, (u[1][1] - u[0][1]) as f64];
    let d2 = [(u[2][0] - u[0][0]) as f64, (u[2][1] - u[0][1]) as f64];
    // J = [d1 d2] * E^-1, E = [[l1, x2], [0, y2]]
    let j00 = d1[0] / l1;
    let j10 = d1[1] / l1;
    let j01 = (d2[0] - j00 * x2) / y2;
    let j11 = (d2[1] - j10 * x2) / y2;
    let f2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
    let det = (j00 * j11 - j01 * j10).abs();
    if det <= 1e-300 {
        return f64::INFINITY;
    }
    let hi = (f2 + 2.0 * det).sqrt();
    let lo = (f2 - 2.0 * det).max(0.0).sqrt();
    let (s1, s2) = ((hi + lo) / 2.0, (hi - lo) / 2.0);
    if s2 <= 0.0 {
        f64::INFINITY
    } else {
        s1 / s2
    }
}

/// Closest point of triangle `(a, b, c)` to `p` as barycentric weights (Ericson, Real-Time Collision Detection 5.1.5)
/// and the distance squared.
pub(crate) fn closest_bary(p: V3, a: V3, b: V3, c: V3) -> ([f64; 3], f64) {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let w = if d1 <= 0.0 && d2 <= 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        let bp = sub(p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        if d3 >= 0.0 && d4 <= d3 {
            [0.0, 1.0, 0.0]
        } else {
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                let v = d1 / (d1 - d3);
                [1.0 - v, v, 0.0]
            } else {
                let cp = sub(p, c);
                let (d5, d6) = (dot(ab, cp), dot(ac, cp));
                if d6 >= 0.0 && d5 <= d6 {
                    [0.0, 0.0, 1.0]
                } else {
                    let vb = d5 * d2 - d1 * d6;
                    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                        let wv = d2 / (d2 - d6);
                        [1.0 - wv, 0.0, wv]
                    } else {
                        let va = d3 * d6 - d5 * d4;
                        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                            let wv = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                            [0.0, 1.0 - wv, wv]
                        } else {
                            let den = 1.0 / (va + vb + vc);
                            let (v, wv) = (vb * den, vc * den);
                            [1.0 - v - wv, v, wv]
                        }
                    }
                }
            }
        }
    };
    let q = [
        w[0] * a[0] + w[1] * b[0] + w[2] * c[0],
        w[0] * a[1] + w[1] * b[1] + w[2] * c[1],
        w[0] * a[2] + w[1] * b[2] + w[2] * c[2],
    ];
    (w, norm2(sub(p, q)))
}

impl AttrState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        m: &TriMesh,
        w: WedgeAttrs,
        p: AttrDecimateParams,
        base_curve_tol: f64,
        seams: &[(u32, u32)],
        n_curves: usize,
        seam_len: f64,
    ) -> AttrState {
        let n_seams = seams.len();
        let (aniso0, uv_area0) = if w.uv0.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut an = Vec::with_capacity(m.n_faces());
            let mut ua = Vec::with_capacity(m.n_faces());
            for f in 0..m.n_faces() {
                let t = m.triangles[f];
                let u = [w.uv0[3 * f], w.uv0[3 * f + 1], w.uv0[3 * f + 2]];
                an.push(anisotropy(t.map(|v| m.positions[v as usize]), u));
                ua.push(uv_area(u));
            }
            (an, ua)
        };
        let relax_stages = if w.is_empty() { Vec::new() } else { p.relax_stages(base_curve_tol) };
        let weight = p.effective_uv_weight();
        let nw = p.effective_normal_weight();
        let uv_on = weight > 0.0 && !w.uv0.is_empty();
        let n_on = nw > 0.0 && !w.normal.is_empty();
        let report = AttrDecimateReport {
            seam_edges_in: n_seams,
            seam_curves: n_curves,
            seam_length_in: seam_len,
            seam_mode: p.seam_mode.as_str().into(),
            normal_fix: p.normal_fix_str().into(),
            normal_weight: if n_on { nw } else { 0.0 },
            skin_weight: if w.skin.is_empty() { 0.0 } else { p.skin_weight },
            ..Default::default()
        };
        let skin_k = if w.skin.is_empty() || p.skin_weight <= 0.0 { 0.0 } else { (p.skin_weight * m.bbox_diag()).powi(2) };
        let wq = if uv_on || n_on { Some(Self::wedge_quadrics(m, &w, &p, if uv_on { weight } else { 0.0 }, n_on)) } else { None };
        let seam_set = if p.seam_mode == SeamMode::Slide && p.seam_weight > 0.0 { seams.iter().copied().collect() } else { Default::default() };
        AttrState {
            eq_cos: p.normal_seam_deg.to_radians().cos(),
            base_curve_tol,
            relax_stages,
            w,
            p,
            aniso0,
            uv_area0,
            wq,
            seam_set,
            diag: m.bbox_diag(),
            report,
            skin_k,
        }
    }

    /// Initial wedges (corners around a vertex joined across a shared edge when their attributes agree) and their
    /// area-weighted 5D quadrics.
    #[allow(clippy::needless_range_loop)]
    fn wedge_quadrics(m: &TriMesh, w: &WedgeAttrs, p: &AttrDecimateParams, weight: f64, n_on: bool) -> WedgeQ {
        let nf = m.n_faces();
        let uv_on = weight > 0.0;
        let (mut a3, mut a2) = (0.0f64, 0.0f64);
        for f in (0..nf).filter(|_| uv_on) {
            let t = m.triangles[f];
            let pa = t.map(|v| m.positions[v as usize]);
            let ar = 0.5 * norm(cross(sub(pa[1], pa[0]), sub(pa[2], pa[0])));
            let au = uv_area([w.uv0[3 * f], w.uv0[3 * f + 1], w.uv0[3 * f + 2]]).abs();
            if ar > 0.0 && au > 0.0 {
                a3 += ar;
                a2 += au;
            }
        }
        let s = if a2 > 0.0 && a3 > 0.0 { (a3 / a2).sqrt() } else { 1.0 };
        let mut vf: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
        for (f, t) in m.triangles.iter().enumerate() {
            for &v in t {
                vf[v as usize].push(f as u32);
            }
        }
        let eq = Eq3::new(w, p);
        let mut wid = vec![u32::MAX; 3 * nf];
        let mut next = 0u32;
        let mut parent: Vec<usize> = Vec::new();
        for (v, fs) in vf.iter().enumerate() {
            let v = v as u32;
            let n = fs.len();
            parent.clear();
            parent.extend(0..n);
            fn find(p: &mut [usize], mut i: usize) -> usize {
                while p[i] != i {
                    p[i] = p[p[i]];
                    i = p[i];
                }
                i
            }
            let slot = |f: u32| m.triangles[f as usize].iter().position(|&x| x == v).expect("incident");
            for i in 0..n {
                for j in (i + 1)..n {
                    let (fi, fj) = (fs[i], fs[j]);
                    let (ti, tj) = (m.triangles[fi as usize], m.triangles[fj as usize]);
                    if ti.iter().any(|&x| x != v && tj.contains(&x))
                        && eq.same(fi as usize, 3 * fi as usize + slot(fi), fj as usize, 3 * fj as usize + slot(fj))
                    {
                        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                        if ri != rj {
                            parent[ri.max(rj)] = ri.min(rj);
                        }
                    }
                }
            }
            let mut root_id: Vec<u32> = vec![u32::MAX; n];
            for i in 0..n {
                let r = find(&mut parent, i);
                if root_id[r] == u32::MAX {
                    root_id[r] = next;
                    next += 1;
                }
                wid[3 * fs[i] as usize + slot(fs[i])] = root_id[r];
            }
        }
        let mut q = vec![Q5::default(); if uv_on { next as usize } else { 0 }];
        for f in (0..nf).filter(|_| uv_on) {
            let t = m.triangles[f];
            let pa = t.map(|v| m.positions[v as usize]);
            let ar = 0.5 * norm(cross(sub(pa[1], pa[0]), sub(pa[2], pa[0])));
            if ar.is_nan() || ar <= 0.0 {
                continue;
            }
            let pts = [0, 1, 2].map(|k| {
                let u = w.uv0[3 * f + k];
                [pa[k][0], pa[k][1], pa[k][2], s * u[0] as f64, s * u[1] as f64]
            });
            if let Some(qf) = Q5::from_tri(pts, ar) {
                for k in 0..3 {
                    let id = wid[3 * f + k];
                    if id != u32::MAX {
                        q[id as usize].add(&qf);
                    }
                }
            }
        }
        // FYM-A9: the normal quadrics, positions relative to the bounding-box centre
        let (lo, hi) = m.bbox();
        let origin = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let mut nq = vec![NQ::default(); if n_on { next as usize } else { 0 }];
        for f in (0..nf).filter(|_| n_on) {
            let t = m.triangles[f];
            let pa = t.map(|v| sub(m.positions[v as usize], origin));
            let ar = 0.5 * norm(cross(sub(pa[1], pa[0]), sub(pa[2], pa[0])));
            if ar.is_nan() || ar <= 0.0 {
                continue;
            }
            let nn = [0, 1, 2].map(|k| w.normal[3 * f + k].map(f64::from));
            if let Some(qf) = NQ::from_tri(pa, nn, ar) {
                for k in 0..3 {
                    let id = wid[3 * f + k];
                    if id != u32::MAX {
                        nq[id as usize].add(&qf);
                    }
                }
            }
        }
        let nweight = if n_on { (p.effective_normal_weight() * m.bbox_diag()).powi(2) } else { 0.0 };
        WedgeQ { wid, q, s, weight, nq, nweight, origin }
    }

    /// FYM-A5: the texture quadric term is on.
    pub(crate) fn cost_on(&self) -> bool {
        self.wq.is_some() || self.skin_k > 0.0
    }

    pub(crate) fn keep_parts(&self) -> bool {
        self.p.keep_parts
    }

    /// FYM-A5: seam sliding is on.
    pub(crate) fn slide(&self) -> bool {
        self.p.seam_mode == SeamMode::Slide
    }

    /// FYM-X3b: `seam_mode: "free"` (welded seams without protected curves).
    pub(crate) fn free(&self) -> bool {
        self.p.seam_mode == SeamMode::Free
    }

    /// FYM-X3b (`free`): seam placement rule on.
    pub(crate) fn seam_place(&self) -> bool {
        self.free() && self.p.seam_place
    }

    /// FYM-X3b (`free`): junction-junction seam collapses are refused (else priced).
    pub(crate) fn junction_refuse(&self) -> bool {
        self.p.junction_rule == JunctionRule::Refuse
    }

    /// FYM-X3b (`free`): the price of one unit of seam excess for the pair with quadric trace `tr`.
    pub(crate) fn seam_unit_price(&self, tr: f64) -> f64 {
        self.p.seam_penalty * tr * (self.p.slide_curve_tol * self.diag).powi(2)
    }

    /// FYM-X3b: wedge kind of the live vertex `v`: 0 = one wedge (not on a seam), 1 = two wedges (on a seam),
    /// 2 = three or more (a junction). Wedges = corners around `v` joined across a shared edge when equal (as at the
    /// start of the run, [`AttrState::wedge_quadrics`]).
    pub(crate) fn vertex_kind(&self, v: u32, tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool]) -> u8 {
        let fs: Vec<u32> = vt[v as usize].iter().copied().filter(|&f| falive[f as usize]).collect();
        let n = fs.len();
        if n == 0 {
            return 0;
        }
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let slot = |f: u32| tris[f as usize].iter().position(|&x| x == v).expect("incident");
        for i in 0..n {
            for j in (i + 1)..n {
                let (fi, fj) = (fs[i], fs[j]);
                let (ti, tj) = (tris[fi as usize], tris[fj as usize]);
                if ti.iter().any(|&x| x != v && tj.contains(&x))
                    && self.same(fi as usize, 3 * fi as usize + slot(fi), fj as usize, 3 * fj as usize + slot(fj))
                {
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    if ri != rj {
                        parent[ri.max(rj)] = ri.min(rj);
                    }
                }
            }
        }
        let roots = (0..n).filter(|&i| find(&mut parent, i) == i).count();
        (roots.clamp(1, 3) - 1) as u8
    }

    /// FYM-X3b: is the live 2-face edge `a`-`b` (faces `shared`) a seam edge (its faces disagree at `a` or `b`)?
    pub(crate) fn is_seam_edge(&self, a: u32, b: u32, shared: &[u32], tris: &[[u32; 3]]) -> bool {
        let [f0, f1] = shared else { return false };
        let (f0, f1) = (*f0 as usize, *f1 as usize);
        for v in [a, b] {
            let (Some(s0), Some(s1)) = (tris[f0].iter().position(|&x| x == v), tris[f1].iter().position(|&x| x == v)) else {
                return false;
            };
            if !self.same(f0, 3 * f0 + s0, f1, 3 * f1 + s1) {
                return true;
            }
        }
        false
    }

    /// Would giving corner `c` the UV `uv` flip its UV triangle (signed area changes sign against the input, or
    /// collapses below `1e-6` of the current area)?
    fn flips_at(&self, c: usize, uv: [f32; 2]) -> bool {
        let (f, s) = (c / 3, c % 3);
        let old = [self.w.uv0[3 * f], self.w.uv0[3 * f + 1], self.w.uv0[3 * f + 2]];
        let mut new = old;
        new[s] = uv;
        let (a_old, a_new, a0) = (uv_area(old), uv_area(new), self.uv_area0[f]);
        if a0.abs() > 1e-18 {
            a_new * a0 <= 0.0 || a_new.abs() <= 1e-18 || a_new.abs() < 1e-6 * a_old.abs()
        } else {
            a_old.abs() > 1e-18 && (a_new * a_old <= 0.0 || a_new.abs() < 1e-6 * a_old.abs())
        }
    }

    /// FYM-X3b (`free`): summed relative excess of the planned UV anisotropy over `max_stretch` (per surviving face
    /// around `a` / `b` that gets worse than it is now; 0 = no face over the soft cap).
    #[allow(clippy::too_many_arguments)]
    fn stretch_excess(&self, g: &Groups, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], shared: &[u32]) -> f64 {
        if self.w.uv0.is_empty() {
            return 0.0;
        }
        let mut x = 0.0;
        for &(r, val) in &g.vals {
            for (i, &(f, s, _)) in g.nodes.iter().enumerate() {
                if g.roots[i] != r || shared.contains(&f) {
                    continue;
                }
                let f = f as usize;
                let base = self.aniso0[f];
                if !base.is_finite() {
                    continue;
                }
                let old = [self.w.uv0[3 * f], self.w.uv0[3 * f + 1], self.w.uv0[3 * f + 2]];
                let mut new = old;
                new[s] = val.uv;
                let t = tris[f];
                let p3 = [0, 1, 2].map(|k| if t[k] == a || t[k] == b { np } else { pos[t[k] as usize] });
                let an = anisotropy(p3, new);
                let cap = self.p.max_stretch * base.max(1.0);
                if an.is_finite() && an > cap && an > anisotropy([0, 1, 2].map(|k| pos[t[k] as usize]), old) {
                    x += an / cap - 1.0;
                }
            }
        }
        x
    }

    /// FYM-A5: per-component UV equality tolerance (shared with seam classification and wedge grouping).
    pub(crate) fn uv_eps(&self) -> f32 {
        self.p.uv_eps
    }

    /// FYM-A5: per-side soft UV tolerance of seam sliding.
    pub(crate) fn seam_uv_tol(&self) -> f64 {
        self.p.seam_uv_tol
    }

    /// FYM-A5: hard caps of seam sliding: (3D relative to the bbox diagonal, UV).
    pub(crate) fn slide_caps(&self) -> (f64, f64) {
        (self.p.relax_curve_tol.max(self.p.slide_curve_tol), self.p.seam_uv_cap.max(self.p.seam_uv_tol))
    }

    /// FYM-A5: weight of the seam excess penalty.
    pub(crate) fn seam_penalty(&self) -> f64 {
        self.p.seam_penalty
    }

    /// FYM-A5: weight of a seam constraint plane on the edge `(a, b)` (sorted ids), 0 when it is no seam / off.
    pub(crate) fn seam_constraint(&self, a: u32, b: u32) -> f64 {
        if !self.seam_set.is_empty() && self.seam_set.contains(&(a.min(b), a.max(b))) {
            self.p.seam_weight
        } else {
            0.0
        }
    }

    /// FYM-A5: texture-quadric cost of collapsing `b` into `a` at `np` with the planned wedge values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extra_cost(
        &self,
        a: u32,
        b: u32,
        np: V3,
        pos: &[V3],
        tris: &[[u32; 3]],
        vt: &[Vec<u32>],
        falive: &[bool],
        slide_t: Option<f64>,
        tr: f64,
    ) -> f64 {
        let sk = self.skin_cost(a, b, pos, tris, vt, falive);
        if self.free() {
            // FYM-X3b: stretch over the soft cap is priced like a geometric error of `slide_curve_tol` per unit excess
            let shared: Vec<u32> = vt[a as usize].iter().copied().filter(|&f| falive[f as usize] && tris[f as usize].contains(&b)).collect();
            let g = self.groups(a, b, np, pos, tris, vt, falive, &shared, slide_t);
            let x = self.stretch_excess(&g, a, b, np, pos, tris, &shared);
            let price = if x > 0.0 { self.seam_unit_price(tr) * x } else { 0.0 };
            let base = price + self.wedge_cost(&g, np);
            return if sk > 0.0 { base + sk } else { base };
        }
        if self.wq.is_none() {
            return sk;
        }
        let shared: Vec<u32> = vt[a as usize].iter().copied().filter(|&f| falive[f as usize] && tris[f as usize].contains(&b)).collect();
        let g = self.groups(a, b, np, pos, tris, vt, falive, &shared, slide_t);
        let c = self.wedge_cost(&g, np);
        if sk > 0.0 {
            c + sk
        } else {
            c
        }
    }

    /// Texture (and FYM-A9 normal) quadric cost of the planned wedge values `g` at `np` (0 with both terms off).
    fn wedge_cost(&self, g: &Groups, np: V3) -> f64 {
        let Some(wq) = self.wq.as_ref() else { return 0.0 };
        let (mut cost, mut ncost) = (0.0, 0.0);
        let mut ids: Vec<u32> = Vec::new();
        for &(r, val) in &g.vals {
            ids.clear();
            ids.extend(g.nodes.iter().enumerate().filter(|(i, _)| g.roots[*i] == r).map(|(_, &(f, s, _))| wq.wid[3 * f as usize + s]));
            ids.sort_unstable();
            ids.dedup();
            if !wq.q.is_empty() {
                let mut qs = Q5::default();
                for &id in &ids {
                    if id != u32::MAX {
                        qs.add(&wq.q[id as usize]);
                    }
                }
                cost += qs.eval([np[0], np[1], np[2], wq.s * val.uv[0] as f64, wq.s * val.uv[1] as f64]).max(0.0);
            }
            if !wq.nq.is_empty() {
                let mut qn = NQ::default();
                for &id in &ids {
                    if id != u32::MAX {
                        qn.add(&wq.nq[id as usize]);
                    }
                }
                ncost += qn.eval(sub(np, wq.origin), val.normal.map(f64::from)).max(0.0);
            }
        }
        if wq.nq.is_empty() { wq.weight * cost } else { wq.weight * cost + wq.nweight * ncost }
    }

    /// FYM-A9: the normal of the wedge group `r` of `nodes` at `np` from its merged normal quadric (the area-averaged
    /// interpolated normal of the wedge's faces at `np`, renormalised); `None` when the normal term is off or the
    /// optimum degenerates (opposing normals cancel), so the caller keeps its sampled value.
    fn normal_optimum(&self, nodes: &[(u32, usize, u8)], roots: &[usize], r: usize, np: V3) -> Option<[f32; 3]> {
        let wq = self.wq.as_ref().filter(|wq| !wq.nq.is_empty())?;
        let mut ids: Vec<u32> = nodes.iter().enumerate().filter(|(i, _)| roots[*i] == r).map(|(_, &(f, s, _))| wq.wid[3 * f as usize + s]).collect();
        ids.sort_unstable();
        ids.dedup();
        let mut qn = NQ::default();
        for &id in &ids {
            if id != u32::MAX {
                qn.add(&wq.nq[id as usize]);
            }
        }
        let n = qn.optimum(sub(np, wq.origin))?;
        let l = norm(n);
        if !(l.is_finite() && l > 1e-6) {
            return None;
        }
        Some(n.map(|x| (x / l) as f32))
    }

    pub(crate) fn base_params(&self) -> (f64, f64) {
        (self.p.max_stretch, self.base_curve_tol)
    }

    pub(crate) fn relax_stage(&self, idx: usize) -> Option<(f64, f64)> {
        self.relax_stages.get(idx).copied()
    }

    pub(crate) fn set_max_stretch(&mut self, max_stretch: f64) {
        self.p.max_stretch = max_stretch;
    }

    pub(crate) fn refusal_counts(&self) -> (usize, usize, usize) {
        (self.report.refused_uv_flip, self.report.refused_uv_stretch, self.report.refused_normal_flip)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_pass(
        &mut self,
        pass: usize,
        max_stretch: f64,
        curve_tol: f64,
        faces_in: usize,
        faces_out: usize,
        flip_before: usize,
        stretch_before: usize,
        normal_before: usize,
    ) {
        self.report.passes.push(AttrRelaxPass {
            pass,
            max_stretch,
            curve_tol,
            faces_in,
            faces_out,
            faces_removed: faces_in.saturating_sub(faces_out),
            refused_uv_flip: self.report.refused_uv_flip.saturating_sub(flip_before),
            refused_uv_stretch: self.report.refused_uv_stretch.saturating_sub(stretch_before),
            refused_normal_flip: self.report.refused_normal_flip.saturating_sub(normal_before),
        });
    }

    fn corner_val(&self, c: usize) -> Val {
        Val {
            uv: self.w.uv0.get(c).copied().unwrap_or([0.0; 2]),
            normal: self.w.normal.get(c).copied().unwrap_or([0.0; 3]),
            color: self.w.color0.get(c).copied().unwrap_or([0.0; 4]),
            uvx: std::array::from_fn(|s| self.w.uv_extra.get(s).and_then(|t| t.get(c)).copied().unwrap_or([0.0; 2])),
            skin: self.w.skin.get(c).copied().unwrap_or_default(),
        }
    }

    fn same(&self, fa: usize, ca: usize, fb: usize, cb: usize) -> bool {
        Eq3 { w: &self.w, p: &self.p, cos_n: self.eq_cos }.same(fa, ca, fb, cb)
    }

    /// The wedge groups of collapsing `b` into `a` at `np` and one new value per group: the attribute map of the
    /// group's pre-collapse triangle closest to `np`, evaluated at the closest point. `slide_t` (FYM-A5, a seam slide
    /// along `a`-`b` with parameter `t`): a group holding a corner of a shared face takes the values of that face at
    /// `a` and `b` interpolated with `t`, so both sides of the seam use the same parameter.
    #[allow(clippy::too_many_arguments)]
    fn groups(
        &self,
        a: u32,
        b: u32,
        np: V3,
        pos: &[V3],
        tris: &[[u32; 3]],
        vt: &[Vec<u32>],
        falive: &[bool],
        shared: &[u32],
        slide_t: Option<f64>,
    ) -> Groups {
        // nodes: (face, slot, side)
        let mut nodes: Vec<(u32, usize, u8)> = Vec::new();
        for (side, v) in [(0u8, a), (1u8, b)] {
            for &f in &vt[v as usize] {
                if falive[f as usize] {
                    if let Some(s) = tris[f as usize].iter().position(|&x| x == v) {
                        nodes.push((f, s, side));
                    }
                }
            }
        }
        let n = nodes.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let union = |p: &mut Vec<usize>, i: usize, j: usize| {
            let (ri, rj) = (find(p, i), find(p, j));
            if ri != rj {
                let (lo, hi) = (ri.min(rj), ri.max(rj));
                p[hi] = lo;
            }
        };
        for i in 0..n {
            for j in (i + 1)..n {
                let (fi, si, ki) = nodes[i];
                let (fj, sj, kj) = nodes[j];
                if fi == fj {
                    if ki != kj {
                        union(&mut parent, i, j); // a shared face joins its a-wedge and its b-wedge
                    }
                    continue;
                }
                if ki != kj {
                    continue;
                }
                let v = if ki == 0 { a } else { b };
                let (ti, tj) = (tris[fi as usize], tris[fj as usize]);
                let adjacent = ti.iter().any(|&x| x != v && tj.contains(&x));
                if adjacent && self.same(fi as usize, 3 * fi as usize + si, fj as usize, 3 * fj as usize + sj) {
                    union(&mut parent, i, j);
                }
            }
        }
        // value per component
        let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
        let mut uniq = roots.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let keep_a_pos = np.map(f64::to_bits) == pos[a as usize].map(f64::to_bits);
        let mut vals = Vec::with_capacity(uniq.len());
        let mut fallbacks = 0usize;
        for r in uniq {
            if let Some(t) = slide_t {
                // FYM-A5: the shared face of this group (lowest id) at a and b, one parameter for every side
                let sf = nodes
                    .iter()
                    .enumerate()
                    .filter(|(i, x)| roots[*i] == r && shared.contains(&x.0))
                    .map(|(_, x)| x.0)
                    .min();
                if let Some(f) = sf {
                    let t3 = tris[f as usize];
                    let sa = t3.iter().position(|&x| x == a).expect("shared face holds a");
                    let sb = t3.iter().position(|&x| x == b).expect("shared face holds b");
                    let (va, vb) = (self.corner_val(3 * f as usize + sa), self.corner_val(3 * f as usize + sb));
                    let mut val = lerp_val(va, vb, t);
                    if let Some(n) = self.p.update_wedges.then(|| self.normal_optimum(&nodes, &roots, r, np)).flatten() {
                        val.normal = n;
                    }
                    vals.push((r, val));
                    continue;
                }
            }
            // candidate source triangles: the faces of the wedge, closest to np first (ties: lowest face id)
            let mut best: Option<(f64, u32, [f64; 3])> = None;
            let mut fallback: Option<usize> = None;
            let mut any_corner: Option<usize> = None;
            for (i, &(f, s, k)) in nodes.iter().enumerate() {
                if roots[i] != r {
                    continue;
                }
                let cid = 3 * f as usize + s;
                if any_corner.is_none() {
                    any_corner = Some(cid);
                }
                if (k == 0) == (keep_a_pos) && fallback.is_none() {
                    fallback = Some(cid);
                }
                let t = tris[f as usize];
                let (pa, pb, pc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                if norm(cross(sub(pb, pa), sub(pc, pa))) <= 0.0 {
                    continue;
                }
                let (bw, d2) = closest_bary(np, pa, pb, pc);
                if best.as_ref().is_none_or(|x| d2 < x.0 || (d2 == x.0 && f < x.1)) {
                    best = Some((d2, f, bw));
                }
            }
            let val = if !self.p.update_wedges {
                // mutant / study switch: the kept endpoint's value (this wedge's corner at the kept vertex, else any)
                let want = if keep_a_pos { 0 } else { 1 };
                let c = nodes.iter().enumerate().find(|(i, x)| roots[*i] == r && x.2 == want).map(|(_, x)| 3 * x.0 as usize + x.1);
                self.corner_val(c.or(fallback).or(any_corner).expect("a wedge has a corner"))
            } else if let Some((_, f, bw)) = best {
                let c0 = 3 * f as usize;
                let (v0, v1, v2) = (self.corner_val(c0), self.corner_val(c0 + 1), self.corner_val(c0 + 2));
                let mix = |x: f32, y: f32, z: f32| (bw[0] * x as f64 + bw[1] * y as f64 + bw[2] * z as f64) as f32;
                let mut v = Val {
                    uv: [mix(v0.uv[0], v1.uv[0], v2.uv[0]), mix(v0.uv[1], v1.uv[1], v2.uv[1])],
                    normal: [0.0; 3],
                    color: [0.0; 4],
                    uvx: [[0.0; 2]; super::MAX_EXTRA_UV_SETS],
                    skin: v0.skin,
                };
                for (s, x) in v.uvx.iter_mut().enumerate() {
                    *x = [mix(v0.uvx[s][0], v1.uvx[s][0], v2.uvx[s][0]), mix(v0.uvx[s][1], v1.uvx[s][1], v2.uvx[s][1])];
                }
                for (k, x) in v.normal.iter_mut().enumerate() {
                    *x = mix(v0.normal[k], v1.normal[k], v2.normal[k]);
                }
                for (k, x) in v.color.iter_mut().enumerate() {
                    *x = mix(v0.color[k], v1.color[k], v2.color[k]);
                }
                let ln = ((v.normal[0] as f64).powi(2) + (v.normal[1] as f64).powi(2) + (v.normal[2] as f64).powi(2)).sqrt();
                if ln > 1e-12 {
                    for x in v.normal.iter_mut() {
                        *x = (*x as f64 / ln) as f32;
                    }
                } else {
                    v.normal = v0.normal;
                }
                v
            } else {
                self.corner_val(fallback.or(any_corner).expect("a wedge has a corner"))
            };
            // FYM-X3b (`free`): a value that flips one of the wedge's surviving UV triangles falls back to the wedge's
            // own value at the kept end, else at the removed end (a half-edge collapse of that wedge, as in
            // meshoptimizer); when both flip too the plan refuses the collapse
            let val = if self.free() && self.p.update_wedges && self.p.check_flips && !self.w.uv0.is_empty() {
                let bad = |x: &Val| nodes.iter().enumerate().any(|(i, &(f, s, _))| roots[i] == r && !shared.contains(&f) && self.flips_at(3 * f as usize + s, x.uv));
                if bad(&val) {
                    let want = if keep_a_pos { 0u8 } else { 1u8 };
                    let alt = [want, 1 - want].into_iter().find_map(|side| {
                        let c = nodes.iter().enumerate().find(|(i, x)| roots[*i] == r && x.2 == side).map(|(_, x)| 3 * x.0 as usize + x.1)?;
                        let v2 = self.corner_val(c);
                        (!bad(&v2)).then_some(v2)
                    });
                    match alt {
                        Some(v2) => {
                            fallbacks += 1;
                            v2
                        }
                        None => val,
                    }
                } else {
                    val
                }
            } else {
                val
            };
            // FYM-A9: with the normal quadric on, the wedge's normal is the quadric's optimum, not the sample
            let mut val = val;
            if let Some(n) = self.p.update_wedges.then(|| self.normal_optimum(&nodes, &roots, r, np)).flatten() {
                val.normal = n;
            }
            vals.push((r, val));
        }
        // FYM-SK1 (gltfpack / meshoptimizer: the kept vertex carries its influences): the endpoint nearer `np` is the
        // kept one; a group takes its own corner there, else the kept vertex's first live corner
        if !self.w.skin.is_empty() {
            let (da, db) = (norm2(sub(np, pos[a as usize])), norm2(sub(np, pos[b as usize])));
            let side = if da <= db { 0u8 } else { 1u8 };
            let at_kept = nodes.iter().find(|x| x.2 == side).map(|x| 3 * x.0 as usize + x.1);
            for (r, val) in vals.iter_mut() {
                let own = nodes.iter().enumerate().find(|(i, x)| roots[*i] == *r && x.2 == side).map(|(_, x)| 3 * x.0 as usize + x.1);
                if let Some(c) = own.or(at_kept) {
                    val.skin = self.w.skin[c];
                }
            }
        }
        Groups { nodes, roots, vals, fallbacks }
    }

    /// FYM-SK1: the influences of `v` (its first live corner).
    fn vertex_skin(&self, v: u32, tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool]) -> Option<super::skin::SkinW> {
        vt[v as usize].iter().find(|&&f| falive[f as usize]).and_then(|&f| {
            let s = tris[f as usize].iter().position(|&x| x == v)?;
            self.w.skin.get(3 * f as usize + s).copied()
        })
    }

    /// FYM-SK1: `attributes.skin_weight` cost of collapsing `a`-`b` (see [`super::skin::influence_distance`]).
    fn skin_cost(&self, a: u32, b: u32, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool]) -> f64 {
        if self.skin_k <= 0.0 {
            return 0.0;
        }
        let (Some(sa), Some(sb)) = (self.vertex_skin(a, tris, vt, falive), self.vertex_skin(b, tris, vt, falive)) else { return 0.0 };
        let d = super::skin::influence_distance(&sa, &sb);
        if d == 0.0 {
            return 0.0;
        }
        let mut area = 0.0;
        for (v, other) in [(a, None), (b, Some(a))] {
            for &f in &vt[v as usize] {
                let t = tris[f as usize];
                if !falive[f as usize] || other.is_some_and(|o| t.contains(&o)) {
                    continue;
                }
                let pa = t.map(|x| pos[x as usize]);
                let ar = 0.5 * norm(cross(sub(pa[1], pa[0]), sub(pa[2], pa[0])));
                if ar.is_finite() {
                    area += ar;
                }
            }
        }
        self.skin_k * d * d * area
    }

    /// Plan the wedge update for collapsing `b` into `a` at `np`; `Err(true)` = UV flip, `Err(false)` = stretch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan(
        &mut self,
        a: u32,
        b: u32,
        np: V3,
        pos: &[V3],
        tris: &[[u32; 3]],
        vt: &[Vec<u32>],
        falive: &[bool],
        shared: &[u32],
        slide_t: Option<f64>,
    ) -> std::result::Result<Plan, bool> {
        let g = self.groups(a, b, np, pos, tris, vt, falive, shared, slide_t);
        let mut plan = Plan { fallbacks: g.fallbacks, ..Default::default() };
        for &(r, val) in &g.vals {
            for (i, &(f, s, _)) in g.nodes.iter().enumerate() {
                if g.roots[i] == r && !shared.contains(&f) {
                    plan.set.push((3 * f as usize + s, val));
                }
            }
            if let Some(wq) = self.wq.as_ref() {
                let cs: Vec<usize> = g.nodes.iter().enumerate().filter(|(i, _)| g.roots[*i] == r).map(|(_, &(f, s, _))| 3 * f as usize + s).collect();
                let mut ids: Vec<u32> = cs.iter().map(|&c| wq.wid[c]).filter(|&x| x != u32::MAX).collect();
                ids.sort_unstable();
                ids.dedup();
                plan.merge.push((cs, ids));
            }
        }
        // UV checks on the surviving faces
        if !self.w.uv0.is_empty() && (self.p.check_flips || self.p.max_stretch.is_finite()) {
            for &(c, v) in &plan.set {
                let (f, s) = (c / 3, c % 3);
                let old = [self.w.uv0[3 * f], self.w.uv0[3 * f + 1], self.w.uv0[3 * f + 2]];
                let mut new = old;
                new[s] = v.uv;
                let flipped = self.flips_at(c, v.uv);
                if self.p.check_flips && flipped {
                    self.report.refused_uv_flip += 1;
                    return Err(true);
                }
                let t = tris[f];
                let p3 = [0, 1, 2].map(|k| if t[k] == a || t[k] == b { np } else { pos[t[k] as usize] });
                let base = self.aniso0[f];
                if base.is_finite() {
                    let an = anisotropy(p3, new);
                    if an > self.p.max_stretch * base.max(1.0) {
                        // only refuse when the collapse makes the face worse than it is now
                        let cur = anisotropy([0, 1, 2].map(|k| pos[t[k] as usize]), old);
                        if an > cur {
                            // FYM-X3b (`free`): over the soft cap the collapse was priced; refused over the hard cap
                            if !self.free() || an > MAX_ATTR_STRETCH * base.max(1.0) {
                                self.report.refused_uv_stretch += 1;
                                return Err(false);
                            }
                            plan.priced = true;
                        }
                    }
                }
            }
        }
        // FYM-A6 / FYM-A6v (audit D7 P3-1): no surviving face around a / b may end with a corner normal opposed to its
        // new winding that was not opposed before (its corners at other vertices count too: the face itself tilts;
        // checked in both f64 and f32 so f32 GLB position quantization cannot flip a borderline ~90-deg corner).
        // FYM-A8: with `normal_fix: repair` the offending corners' wedges are re-derived instead (`repair_normals`).
        if !self.w.normal.is_empty() && self.p.check_normals {
            let repair = self.p.normal_fix == NormalFix::Repair;
            let bad = self.opposing_corners(a, b, np, pos, tris, vt, falive, shared, &plan.set, None, !repair);
            if !bad.is_empty() {
                if !repair {
                    self.report.refused_normal_flip += 1;
                    return Err(true);
                }
                match self.repair_normals(a, b, np, pos, tris, vt, falive, shared, &bad, &mut plan) {
                    Some(n) => plan.repaired = n,
                    None => {
                        self.report.refused_normal_flip += 1;
                        return Err(true);
                    }
                }
            }
        }
        if self.p.normal_creases == NormalCreases::Cost && !self.w.normal.is_empty() {
            plan.crease = self.crease_kind(a, b, tris, vt, falive, shared);
        }
        Ok(plan)
    }

    /// FYM-A7 / FYM-A7v: is the 2-face edge `(u, v)` shared by `f0` and `f1` a normal-only crease (same criterion as
    /// [`seam_edges_split`]: UV, colour and material agree at both ends, and corner normals differ at either end)?
    fn is_normal_crease_edge(&self, u: u32, v: u32, f0: usize, f1: usize, tris: &[[u32; 3]]) -> bool {
        let eq = Eq3 { w: &self.w, p: &self.p, cos_n: self.eq_cos };
        let (t0, t1) = (tris[f0], tris[f1]);
        let mut normal_diff = false;
        for x in [u, v] {
            let (Some(s0), Some(s1)) = (t0.iter().position(|&z| z == x), t1.iter().position(|&z| z == x)) else {
                return false;
            };
            let (c0, c1) = (3 * f0 + s0, 3 * f1 + s1);
            if !eq.same_k(f0, c0, f1, c1, false) {
                return false;
            }
            if !eq.same_k(f0, c0, f1, c1, true) {
                normal_diff = true;
            }
        }
        normal_diff
    }

    /// FYM-A7 / FYM-A7v: is `v` on a live 2-face normal-only crease edge?
    fn on_crease(&self, v: u32, tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool]) -> bool {
        let fs: Vec<u32> = vt[v as usize].iter().copied().filter(|&f| falive[f as usize]).collect();
        for (i, &fi) in fs.iter().enumerate() {
            for &fj in &fs[i + 1..] {
                let (ti, tj) = (tris[fi as usize], tris[fj as usize]);
                for &u in &ti {
                    if u == v || !tj.contains(&u) {
                        continue;
                    }
                    let deg = fs.iter().filter(|&&fk| tris[fk as usize].contains(&u)).count();
                    if deg == 2 && self.is_normal_crease_edge(v, u, fi as usize, fj as usize, tris) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// FYM-A7: classify a collapse of `a`-`b` against the live normal creases (see [`Plan`]`::crease`).
    fn crease_kind(&self, a: u32, b: u32, tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], shared: &[u32]) -> u8 {
        if let [f0, f1] = shared {
            if self.is_normal_crease_edge(a, b, *f0 as usize, *f1 as usize, tris) {
                return 1;
            }
        }
        if self.on_crease(a, tris, vt, falive) || self.on_crease(b, tris, vt, falive) {
            2
        } else {
            0
        }
    }

    pub(crate) fn apply(&mut self, plan: Plan) {
        match plan.crease {
            1 => self.report.crease_collapses_along += 1,
            2 => self.report.crease_collapses_across += 1,
            _ => {}
        }
        debug_assert!(self.w.uv0.is_empty() || self.w.uv0.len().is_multiple_of(3));
        if let Some(wq) = self.wq.as_mut() {
            for (cs, ids) in &plan.merge {
                let Some(&keep) = ids.first() else { continue };
                for &id in &ids[1..] {
                    if !wq.q.is_empty() {
                        let qx = wq.q[id as usize];
                        wq.q[keep as usize].add(&qx);
                    }
                    if !wq.nq.is_empty() {
                        let nx = wq.nq[id as usize];
                        wq.nq[keep as usize].add(&nx);
                    }
                }
                for &c in cs {
                    wq.wid[c] = keep;
                }
            }
        }
        for (c, v) in plan.set {
            if !self.w.uv0.is_empty() {
                self.w.uv0[c] = v.uv;
            }
            if !self.w.normal.is_empty() {
                self.w.normal[c] = v.normal;
            }
            if !self.w.color0.is_empty() {
                self.w.color0[c] = v.color;
            }
            for (s, t) in self.w.uv_extra.iter_mut().enumerate().filter(|(_, t)| !t.is_empty()) {
                t[c] = v.uvx[s];
            }
            if !self.w.skin.is_empty() {
                self.w.skin[c] = v.skin;
            }
        }
        self.report.wedge_updates += 1;
        self.report.flip_fallbacks += plan.fallbacks;
        if plan.priced {
            self.report.stretch_priced += 1;
        }
        if plan.repaired > 0 {
            self.report.normals_repaired += plan.repaired;
            self.report.normal_repair_collapses += 1;
        }
    }

    /// Corners `(face, slot)` of the surviving faces around `a` / `b` whose normal (planned value from `set`, else
    /// `over`, else carried) opposes the face's new winding while the carried one did not oppose the old winding
    /// (f64 and f32 positions). `first_only` stops at the first.
    #[allow(clippy::too_many_arguments)]
    fn opposing_corners(
        &self,
        a: u32,
        b: u32,
        np: V3,
        pos: &[V3],
        tris: &[[u32; 3]],
        vt: &[Vec<u32>],
        falive: &[bool],
        shared: &[u32],
        set: &[(usize, Val)],
        over: Option<&BTreeMap<usize, [f32; 3]>>,
        first_only: bool,
    ) -> Vec<(u32, usize)> {
        let as_f32 = |pts: [V3; 3]| pts.map(|p| p.map(|x| f64::from(x as f32)));
        let mut out = Vec::new();
        for v in [a, b] {
            for &f in &vt[v as usize] {
                let fu = f as usize;
                if !falive[fu] || shared.contains(&f) || out.iter().any(|x: &(u32, usize)| x.0 == f) {
                    continue;
                }
                let t = tris[fu];
                let old_pts = [0, 1, 2].map(|k| pos[t[k] as usize]);
                let new_pts = [0, 1, 2].map(|k| if t[k] == a || t[k] == b { np } else { pos[t[k] as usize] });
                let g_old = cross(sub(old_pts[1], old_pts[0]), sub(old_pts[2], old_pts[0]));
                let g_new = cross(sub(new_pts[1], new_pts[0]), sub(new_pts[2], new_pts[0]));
                let (old32, new32) = (as_f32(old_pts), as_f32(new_pts));
                let g_old32 = cross(sub(old32[1], old32[0]), sub(old32[2], old32[0]));
                let g_new32 = cross(sub(new32[1], new32[0]), sub(new32[2], new32[0]));
                for k in 0..3 {
                    let c = 3 * fu + k;
                    let n_old = self.w.normal[c].map(f64::from);
                    let n_new = match over.and_then(|o| o.get(&c)) {
                        Some(n) => n.map(f64::from),
                        None => set.iter().find(|x| x.0 == c).map_or(n_old, |x| x.1.normal.map(f64::from)),
                    };
                    let opp64 = dot(g_new, n_new) < 0.0 && dot(g_old, n_old) >= 0.0;
                    let opp32 = dot(g_new32, n_new) < 0.0 && dot(g_old32, n_old) >= 0.0;
                    if opp64 || opp32 {
                        out.push((f, k));
                        if first_only {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }

    /// FYM-A8 (`normal_fix: repair`): for every offending corner `(face, slot)` re-derive the normal of its wedge in
    /// the collapsed mesh (the faces around that corner's vertex joined across a shared edge when their current
    /// normals agree within `normal_seam_deg`, so a hard edge keeps two wedges) as the angle-weighted average of the
    /// wedge's new face normals; every corner of the wedge takes it (no new crease inside a smooth wedge). `None` when
    /// a re-derived normal is degenerate or still opposes one of its wedge's faces, or any corner around `a` / `b`
    /// still opposes afterwards; else the planned values carry the new normals and the result is the corner count.
    #[allow(clippy::too_many_arguments)]
    fn repair_normals(
        &self,
        a: u32,
        b: u32,
        np: V3,
        pos: &[V3],
        tris: &[[u32; 3]],
        vt: &[Vec<u32>],
        falive: &[bool],
        shared: &[u32],
        bad: &[(u32, usize)],
        plan: &mut Plan,
    ) -> Option<usize> {
        let rn = |x: u32| if x == b { a } else { x };
        let at = |x: u32| if x == a || x == b { np } else { pos[x as usize] };
        let as_f32 = |p: V3| p.map(|x| f64::from(x as f32));
        let cur = |c: usize, over: &BTreeMap<usize, [f32; 3]>| -> [f32; 3] {
            over.get(&c).copied().or_else(|| plan.set.iter().find(|x| x.0 == c).map(|x| x.1.normal)).unwrap_or(self.w.normal[c])
        };
        let mut over: BTreeMap<usize, [f32; 3]> = BTreeMap::new();
        let mut done: BTreeSet<usize> = BTreeSet::new();
        for &(f0, k0) in bad {
            let c0 = 3 * f0 as usize + k0;
            if done.contains(&c0) {
                continue;
            }
            let v = rn(tris[f0 as usize][k0]);
            // faces around v after the collapse
            let mut fs: Vec<u32> = vt[v as usize].clone();
            if v == a {
                fs.extend_from_slice(&vt[b as usize]);
            }
            fs.retain(|&f| falive[f as usize] && !shared.contains(&f));
            fs.sort_unstable();
            fs.dedup();
            let slot = |f: u32| tris[f as usize].iter().position(|&x| rn(x) == v);
            let n = fs.len();
            let mut parent: Vec<usize> = (0..n).collect();
            fn find(p: &mut [usize], mut i: usize) -> usize {
                while p[i] != i {
                    p[i] = p[p[i]];
                    i = p[i];
                }
                i
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    let (ti, tj) = (tris[fs[i] as usize].map(rn), tris[fs[j] as usize].map(rn));
                    if !ti.iter().any(|&x| x != v && tj.contains(&x)) {
                        continue;
                    }
                    let (Some(si), Some(sj)) = (slot(fs[i]), slot(fs[j])) else { continue };
                    let x = cur(3 * fs[i] as usize + si, &over).map(f64::from);
                    let y = cur(3 * fs[j] as usize + sj, &over).map(f64::from);
                    let (lx, ly) = (norm(x), norm(y));
                    if lx > 0.0 && ly > 0.0 && dot(x, y) >= self.eq_cos * lx * ly {
                        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                        if ri != rj {
                            parent[ri.max(rj)] = ri.min(rj);
                        }
                    }
                }
            }
            let i0 = fs.iter().position(|&f| f == f0)?;
            let r0 = find(&mut parent, i0);
            let wedge: Vec<(u32, usize)> = (0..n)
                .filter(|&i| find(&mut parent, i) == r0)
                .filter_map(|i| slot(fs[i]).map(|s| (fs[i], s)))
                .collect();
            let mut sum = [0.0f64; 3];
            for &(f, s) in &wedge {
                let p3 = tris[f as usize].map(at);
                let g = cross(sub(p3[1], p3[0]), sub(p3[2], p3[0]));
                let lg = norm(g);
                let (e1, e2) = (sub(p3[(s + 1) % 3], p3[s]), sub(p3[(s + 2) % 3], p3[s]));
                let (l1, l2) = (norm(e1), norm(e2));
                if lg <= 0.0 || l1 <= 0.0 || l2 <= 0.0 {
                    continue;
                }
                let ang = (dot(e1, e2) / (l1 * l2)).clamp(-1.0, 1.0).acos();
                for (x, gk) in sum.iter_mut().zip(g) {
                    *x += ang * gk / lg;
                }
            }
            // the face normal of (f, s) and whether `n` faces it (f64 and f32 positions)
            let faces_it = |f: u32, n: [f64; 3]| {
                let p3 = tris[f as usize].map(at);
                let q3 = p3.map(as_f32);
                let g = cross(sub(p3[1], p3[0]), sub(p3[2], p3[0]));
                let g32 = cross(sub(q3[1], q3[0]), sub(q3[2], q3[0]));
                dot(g, n) >= 0.0 && dot(g32, n) >= 0.0
            };
            let ls = norm(sum);
            let nn = sum.map(|x| (x / ls) as f32);
            if ls > 1e-12 && wedge.iter().all(|&(f, _)| faces_it(f, nn.map(f64::from))) {
                for &(f, s) in &wedge {
                    let c = 3 * f as usize + s;
                    over.insert(c, nn);
                    done.insert(c);
                }
                continue;
            }
            // sub-wedge split (FYM-A8v): when the smooth wedge spans more than a half-space (e.g. a collapsed thin
            // rim), split along sharp output edges (`> normals_crease_deg`) so smooth `< normals_crease_deg` sides
            // stay smooth instead of getting a per-corner seam; fall back to per-corner face normals only when a
            // smooth sub-wedge itself wraps > 180 degrees.
            let cos_g = self.p.normals_crease_deg.to_radians().cos();
            let wn = wedge.len();
            let mut sparent: Vec<usize> = (0..wn).collect();
            let wfg: Vec<V3> = wedge
                .iter()
                .map(|&(f, _)| {
                    let p3 = tris[f as usize].map(at);
                    cross(sub(p3[1], p3[0]), sub(p3[2], p3[0]))
                })
                .collect();
            for i in 0..wn {
                for j in (i + 1)..wn {
                    let (ti, tj) = (tris[wedge[i].0 as usize].map(rn), tris[wedge[j].0 as usize].map(rn));
                    if !ti.iter().any(|&x| x != v && tj.contains(&x)) {
                        continue;
                    }
                    let (lgi, lgj) = (norm(wfg[i]), norm(wfg[j]));
                    if lgi > 0.0 && lgj > 0.0 && dot(wfg[i], wfg[j]) >= cos_g * lgi * lgj {
                        let (ri, rj) = (find(&mut sparent, i), find(&mut sparent, j));
                        if ri != rj {
                            sparent[ri.max(rj)] = ri.min(rj);
                        }
                    }
                }
            }
            let sroots: Vec<usize> = (0..wn).map(|i| find(&mut sparent, i)).collect();
            for sr in 0..wn {
                if sroots[sr] != sr {
                    continue;
                }
                let sub_ix: Vec<usize> = (0..wn).filter(|&i| sroots[i] == sr).collect();
                let has_bad = sub_ix.iter().any(|&i| {
                    let c = 3 * wedge[i].0 as usize + wedge[i].1;
                    !done.contains(&c) && bad.iter().any(|&(bf, bk)| 3 * bf as usize + bk == c)
                });
                if !has_bad {
                    continue;
                }
                let mut ssum = [0.0f64; 3];
                for &i in &sub_ix {
                    let (f, s) = wedge[i];
                    let p3 = tris[f as usize].map(at);
                    let lg = norm(wfg[i]);
                    let (e1, e2) = (sub(p3[(s + 1) % 3], p3[s]), sub(p3[(s + 2) % 3], p3[s]));
                    let (l1, l2) = (norm(e1), norm(e2));
                    if lg <= 0.0 || l1 <= 0.0 || l2 <= 0.0 {
                        continue;
                    }
                    let ang = (dot(e1, e2) / (l1 * l2)).clamp(-1.0, 1.0).acos();
                    for (x, gk) in ssum.iter_mut().zip(wfg[i]) {
                        *x += ang * gk / lg;
                    }
                }
                let sls = norm(ssum);
                let snn = ssum.map(|x| (x / sls) as f32);
                if sls > 1e-12 && sub_ix.iter().all(|&i| faces_it(wedge[i].0, snn.map(f64::from))) {
                    for &i in &sub_ix {
                        let c = 3 * wedge[i].0 as usize + wedge[i].1;
                        over.insert(c, snn);
                        done.insert(c);
                    }
                    continue;
                }
                // final fallback (a smooth sub-wedge itself spans more than a half-space): each offending corner of
                // this sub-wedge alone takes its own face's normal; the other corners keep theirs
                for &i in &sub_ix {
                    let (f, s) = wedge[i];
                    let c = 3 * f as usize + s;
                    if !bad.iter().any(|&(bf, bk)| 3 * bf as usize + bk == c) {
                        continue;
                    }
                    let g = wfg[i];
                    let lg = norm(g);
                    if lg.is_nan() || lg <= 0.0 {
                        return None;
                    }
                    let n1 = g.map(|x| (x / lg) as f32);
                    if !faces_it(f, n1.map(f64::from)) {
                        return None;
                    }
                    over.insert(c, n1);
                    done.insert(c);
                }
            }
        }
        if !self.opposing_corners(a, b, np, pos, tris, vt, falive, shared, &plan.set, Some(&over), true).is_empty() {
            return None;
        }
        let n = over.len();
        for (c, nn) in over {
            if let Some(x) = plan.set.iter_mut().find(|x| x.0 == c) {
                x.1.normal = nn;
            } else {
                let mut v = self.corner_val(c);
                v.normal = nn;
                plan.set.push((c, v));
            }
        }
        Some(n)
    }
}

/// Corners whose carried normal points more than 90 degrees away from the face's geometric normal (`dot < 0`;
/// `normal` = `3 * n_faces` of `m`). FYM-A6.
pub fn opposed_normal_corners(m: &TriMesh, normal: &[[f32; 3]]) -> usize {
    let mut n = 0;
    for (f, t) in m.triangles.iter().enumerate() {
        let [p0, p1, p2] = t.map(|v| m.positions[v as usize]);
        let g = cross(sub(p1, p0), sub(p2, p0));
        n += (0..3).filter(|&k| normal.get(3 * f + k).is_some_and(|x| dot(g, x.map(f64::from)) < 0.0)).count();
    }
    n
}

/// FYM-A8: corner normals of `m` re-derived from its geometry. Per vertex the corners are grouped into wedges (faces
/// joined across a shared edge when their CURRENT normals `normal` (`3 * n_faces`) at that vertex agree within
/// `normal_seam_deg` AND their geometric normals within `crease_deg`, so a hard edge of the carried normals and a
/// sharp edge of the output geometry both keep two wedges; carried normals alone are not enough: after a bevel strip
/// collapses, the corners on both sides carry the bevel's tilted normal and agree across a 90-degree edge); each wedge takes the angle-weighted average of its unit face
/// normals (Thuermer & Wuethrich 1998: independent of how the fan is triangulated, which after decimation varies a
/// lot; Blender's vertex normals use the same weighting). A wedge whose average would oppose one of its faces (f64 or
/// f32 positions) keeps per-corner face normals; a corner of a degenerate face keeps its normal. Returns the normals
/// and the number of corners that changed by more than 1 degree.
pub fn rederive_normals(m: &TriMesh, normal: &[[f32; 3]], normal_seam_deg: f64, crease_deg: f64) -> (Vec<[f32; 3]>, usize) {
    let nf = m.n_faces();
    let mut out = normal.to_vec();
    if normal.len() != 3 * nf {
        return (out, 0);
    }
    let cos_n = normal_seam_deg.to_radians().cos();
    let cos_g = crease_deg.to_radians().cos();
    let gface: Vec<V3> = m.triangles.iter().map(|t| {
        let p = t.map(|v| m.positions[v as usize]);
        cross(sub(p[1], p[0]), sub(p[2], p[0]))
    }).collect();
    let gface32: Vec<V3> = m.triangles.iter().map(|t| {
        let p = t.map(|v| m.positions[v as usize].map(|x| f64::from(x as f32)));
        cross(sub(p[1], p[0]), sub(p[2], p[0]))
    }).collect();
    let mut vf: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for (f, t) in m.triangles.iter().enumerate() {
        for &v in t {
            vf[v as usize].push(f as u32);
        }
    }
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut parent: Vec<usize> = Vec::new();
    for (v, fs) in vf.iter().enumerate() {
        let v = v as u32;
        let n = fs.len();
        let slot = |f: u32| m.triangles[f as usize].iter().position(|&x| x == v).expect("incident");
        parent.clear();
        parent.extend(0..n);
        for i in 0..n {
            for j in (i + 1)..n {
                let (ti, tj) = (m.triangles[fs[i] as usize], m.triangles[fs[j] as usize]);
                if !ti.iter().any(|&x| x != v && tj.contains(&x)) {
                    continue;
                }
                let x = normal[3 * fs[i] as usize + slot(fs[i])].map(f64::from);
                let y = normal[3 * fs[j] as usize + slot(fs[j])].map(f64::from);
                let (lx, ly) = (norm(x), norm(y));
                let (gi, gj) = (gface[fs[i] as usize], gface[fs[j] as usize]);
                let (lgi, lgj) = (norm(gi), norm(gj));
                let geo_ok = lgi > 0.0 && lgj > 0.0 && dot(gi, gj) >= cos_g * lgi * lgj;
                if geo_ok && lx > 0.0 && ly > 0.0 && dot(x, y) >= cos_n * lx * ly {
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    if ri != rj {
                        parent[ri.max(rj)] = ri.min(rj);
                    }
                }
            }
        }
        let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
        for r in 0..n {
            if roots[r] != r {
                continue;
            }
            let members: Vec<usize> = (0..n).filter(|&i| roots[i] == r).collect();
            let mut sum = [0.0f64; 3];
            for &i in &members {
                let f = fs[i] as usize;
                let s = slot(fs[i]);
                let t = m.triangles[f];
                let p = t.map(|x| m.positions[x as usize]);
                let (e1, e2) = (sub(p[(s + 1) % 3], p[s]), sub(p[(s + 2) % 3], p[s]));
                let (l1, l2, lg) = (norm(e1), norm(e2), norm(gface[f]));
                if l1 <= 0.0 || l2 <= 0.0 || lg <= 0.0 {
                    continue;
                }
                let ang = (dot(e1, e2) / (l1 * l2)).clamp(-1.0, 1.0).acos();
                for (x, g) in sum.iter_mut().zip(gface[f]) {
                    *x += ang * g / lg;
                }
            }
            let ls = norm(sum);
            let nn = sum.map(|x| (x / ls) as f32);
            let ok = ls > 1e-12
                && members.iter().all(|&i| {
                    let f = fs[i] as usize;
                    let n64 = nn.map(f64::from);
                    dot(gface[f], n64) >= 0.0 && dot(gface32[f], n64) >= 0.0
                });
            for &i in &members {
                let f = fs[i] as usize;
                let c = 3 * f + slot(fs[i]);
                if ok {
                    out[c] = nn;
                } else {
                    let lg = norm(gface[f]);
                    let n1 = gface[f].map(|x| (x / lg) as f32);
                    if lg > 0.0 && dot(gface32[f], n1.map(f64::from)) >= 0.0 {
                        out[c] = n1;
                    }
                }
            }
        }
    }
    let cos1 = 1.0f64.to_radians().cos();
    let changed = (0..out.len())
        .filter(|&c| {
            let (x, y) = (normal[c].map(f64::from), out[c].map(f64::from));
            let (lx, ly) = (norm(x), norm(y));
            !(lx > 0.0 && ly > 0.0 && dot(x, y) >= cos1 * lx * ly)
        })
        .count();
    (out, changed)
}

/// FYM-A15: [`KeepUvFloor`] of a run that stopped above `dp.target_faces` (input `m` / `w`, output `mesh` / `out`).
#[allow(clippy::too_many_arguments)]
fn keep_uv_floor(
    m: &TriMesh,
    hard: &[Edge],
    protected: &[Edge],
    mesh: &TriMesh,
    out: &WedgeAttrs,
    ap: &AttrDecimateParams,
    dp: &DecimateParams,
    detail: &DecimateDetail,
    report: &AttrDecimateReport,
) -> KeepUvFloor {
    let mask = |e: &[Edge], nv: usize| -> Vec<bool> {
        if e.is_empty() {
            Vec::new()
        } else {
            seam_controls(e, ap.curve_tol, None).locked_mask(nv)
        }
    };
    let layout = super::floor::patch_floor(m, hard, &mask(hard, m.n_verts()));
    // this run's locks: `free` traces no curves (no locks); `locked` / `slide` lock the protected curves' ends + junctions
    let lock = if ap.seam_mode == SeamMode::Free || !ap.protect_seams {
        super::floor::patch_floor(m, protected, &[])
    } else {
        super::floor::patch_floor(m, protected, &mask(protected, m.n_verts()))
    };
    // census of the output vertices
    let nv = mesh.n_verts();
    let et = EdgeTable::build(&mesh.triangles);
    let (hard_o, crease_o) = seam_edges_split(mesh, out, ap);
    let (mut nm, mut bnd, mut mat, mut deg, mut crs) = (vec![false; nv], vec![false; nv], vec![false; nv], vec![0u32; nv], vec![false; nv]);
    for e in 0..et.len() {
        let inc = et.incidences(e);
        let (a, b) = crate::edges::unkey(et.keys[e]);
        let (a, b) = (a as usize, b as usize);
        match inc.len() {
            1 => (bnd[a], bnd[b]) = (true, true),
            2 => {
                let (f, g) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
                if !out.material.is_empty() && out.material[f] != out.material[g] {
                    (mat[a], mat[b]) = (true, true);
                }
            }
            _ => (nm[a], nm[b]) = (true, true),
        }
    }
    for &(a, b) in &hard_o {
        deg[a as usize] += 1;
        deg[b as usize] += 1;
    }
    for &(a, b) in &crease_o {
        (crs[a as usize], crs[b as usize]) = (true, true);
    }
    let mut used = vec![false; nv];
    for t in &mesh.triangles {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let mut c = LockCensus::default();
    for v in (0..nv).filter(|&v| used[v]) {
        if nm[v] {
            c.nonmanifold += 1;
        } else if bnd[v] {
            c.boundary += 1;
        } else if mat[v] {
            c.material_border += 1;
        } else if deg[v] > 0 && deg[v] != 2 {
            c.chart_corner += 1;
        } else if deg[v] == 2 {
            c.seam_vertex += 1;
        } else if crs[v] {
            c.crease_vertex += 1;
        } else {
            c.interior += 1;
        }
    }
    let faces = mesh.n_faces();
    let cause = if (faces as f64) <= 1.05 * lock.floor_faces as f64 {
        "uv_layout".to_string()
    } else if report.slide_retry_faces.is_some() {
        "slide_retry".to_string()
    } else if report.stopped == "error_bound" {
        "error_bound".to_string()
    } else {
        let r = &detail.stalled_edges;
        let live = et.len();
        let legal = live.saturating_sub(r.total());
        let mut best = ("attribute_refusals", legal);
        for (k, n) in [
            ("locked", r.locked),
            ("link_condition", r.link_condition),
            ("boundary_pinch", r.boundary_pinch),
            ("degenerate_face", r.degenerate_face),
            ("normal_flip", r.normal_flip),
            ("min_angle", r.min_angle),
            ("nonmanifold_edge", r.nonmanifold_edge),
        ] {
            if n > best.1 {
                best = (k, n);
            }
        }
        best.0.to_string()
    };
    let message = format!(
        "decimate: keep-UV floor: stopped at {faces} faces (target {}), cause {cause}; UV layout floor {} faces ({} charts, {} chart corners): below it only a re-bake (new UV layout) reaches the target",
        dp.target_faces, layout.floor_faces, layout.patches, layout.corners
    );
    KeepUvFloor {
        charts: layout.patches,
        chart_corners: layout.corners,
        layout_floor_faces: layout.floor_faces,
        lock_floor_faces: lock.floor_faces,
        at_stop: c,
        cause,
        message,
    }
}

/// Result of [`decimate_attrs`].
pub struct AttrDecimateOut {
    /// Decimated mesh.
    pub mesh: TriMesh,
    /// Per-corner tables of `mesh` (`3 * n_faces`).
    pub attrs: WedgeAttrs,
    /// The decimator's stats.
    pub stats: DecimateStats,
    /// The decimator's detail (controls report incl. seam curve counters).
    pub detail: DecimateDetail,
    /// The attribute path's report.
    pub report: AttrDecimateReport,
}

/// QEM decimation that carries `w` (tables of `m`, `3 * n_faces`). Seams become protected curves, wedges are updated per
/// collapse, flips / stretch refuse collapses (module doc). `dp.stall_recovery` must be off. Without tables in `w`
/// this is plain decimation.
pub fn decimate_attrs(m: &TriMesh, w: &WedgeAttrs, dp: &DecimateParams, ap: &AttrDecimateParams) -> Result<AttrDecimateOut> {
    ap.validate()?;
    w.validate(m.n_faces())?;
    let preset;
    let ap = if ap.textured {
        if w.uv0.is_empty() {
            return Err(Error::Invalid("decimate: textured requires texture coordinates (UV0 / TEXCOORD_0)".into()));
        }
        preset = AttrDecimateParams { seam_mode: SeamMode::Slide, slide_retry: true, texture_weights: true, ..ap.clone() };
        preset.validate()?;
        &preset
    } else {
        ap
    };
    if dp.stall_recovery {
        return Err(Error::Invalid(
            "attributes: decimate: stall_recovery is not supported with attributes (its passes drop faces and fold topology); turn it off".into(),
        ));
    }
    let first = decimate_attrs_once(m, w, dp, ap, None)?;
    let count = first.mesh.n_faces();
    // A slide can spend most of its remaining vertices on fixed chart junctions even just
    // before stalling. Compare pins to *achieved* faces so crossing the target isn't a cliff.
    let crowded = ap.textured && first.report.locked_junctions > count / 16;
    if !ap.slide_retry || (first.report.budget_reached && !crowded) || count == m.n_faces() || first.stats.volume_floor.is_some()
        || w.uv0.is_empty() || first.report.seam_edges_in == 0
    {
        return Ok(first);
    }
    // Continuing from the crushed mesh cannot recover the faces spent on small locked charts.
    // Reallocate the same budget from scratch; do not grind free down to its own legality floor.
    let free = AttrDecimateParams { seam_mode: SeamMode::Free, slide_retry: false, ..ap.clone() };
    let mut retry = decimate_attrs_once(m, w, dp, &free, Some(count))?;
    if retry.mesh.n_faces() > count || retry.report.opened_seams > 0 || retry.report.uv_flips_out > 0
        || retry.report.uv_flips_out_sets.iter().any(|&n| n > 0)
    {
        return Ok(first);
    }
    retry.stats.seconds += first.stats.seconds;
    Ok(retry)
}

fn decimate_attrs_once(m: &TriMesh, w: &WedgeAttrs, dp: &DecimateParams, ap: &AttrDecimateParams, retry_faces: Option<usize>) -> Result<AttrDecimateOut> {
    let (hard, creases, edges) = seam_census(m, w, ap);
    let mut seams = hard.clone();
    seams.extend(creases.iter().copied());
    seams.sort_unstable();
    let seam_len = edges_length(m, &seams);
    // FYM-A7: the edges traced into protected curves (all seams with `lock`; only UV / colour / material seams and
    // non-manifold edges with `cost`)
    let cost_creases = ap.normal_creases == NormalCreases::Cost;
    let protected: &[(u32, u32)] = if cost_creases { &hard } else { &seams };
    let mut dp2 = dp.clone();
    let slide = ap.seam_mode == SeamMode::Slide;
    // FYM-X3b: `free` traces no curves (seams stay welded, charts may vanish) and prices stretch above the soft cap
    let free = ap.seam_mode == SeamMode::Free;
    // FYM-A5: `slide` runs ONE pass with the 3D seam tolerance `slide_curve_tol` and the stretch cap of the relaxation
    let own_tol = if slide || free { ap.slide_curve_tol } else { ap.curve_tol };
    let mut ap2 = ap.clone();
    if ap.texture_weights && !w.uv0.is_empty() && !w.normal.is_empty() && !ap.rederive_normals {
        // Dense charts already constrain placement. Without separate hard shading edges, avoid also
        // spending the budget on inferred creases. Keep boundary planes and explicit crease sets.
        if creases.is_empty() && hard.len() > edges / 20 {
            dp2.crease_deg = 180.0;
        } else if ap.normal_weight == 0.0 {
            ap2.normal_weight = if ap.textured { 0.01 } else { 0.03 };
        }
    }
    if slide || free {
        ap2.max_stretch = ap.relax_max_stretch.max(ap.max_stretch);
    }
    let base_curve_tol = dp.controls.as_ref().and_then(|c| c.curve_tol).unwrap_or(own_tol);
    let n_curves;
    let curve_locks = |e: &[(u32, u32)]| -> usize {
        if e.is_empty() {
            0
        } else {
            seam_controls(e, own_tol, None).locked_mask(m.n_verts()).iter().filter(|&&x| x).count()
        }
    };
    let (mut locked_junctions, mut locked_junctions_lock) = (0, 0);
    if ap.protect_seams && !free && !protected.is_empty() {
        let c = seam_controls(protected, own_tol, dp.controls.as_ref());
        n_curves = trace_curves(protected).len();
        dp2.controls = Some(c);
    } else {
        n_curves = 0;
    }
    if ap.protect_seams && !free {
        locked_junctions_lock = curve_locks(&seams);
        locked_junctions = if cost_creases { curve_locks(protected) } else { locked_junctions_lock };
    }
    let mut st = AttrState::new(m, w.clone(), ap2, base_curve_tol, &seams, n_curves, seam_len);
    dp2.target_faces = retry_faces.unwrap_or(dp.target_faces);
    let (mesh, mut stats, detail) = try_decimate_core(std::borrow::Cow::Borrowed(m), &dp2, Some(&mut st))?;
    if retry_faces.is_some() && stats.target_faces.is_some() {
        stats.target_faces = Some(dp.target_faces);
        stats.budget_reached = Some(stats.faces_out <= dp.target_faces);
        if stats.faces_out > dp.target_faces && stats.stopped.as_deref() == Some("target") {
            stats.stopped = Some("slide_retry".into());
        }
    }
    let keep: Vec<usize> = (0..m.n_faces()).filter(|&f| detail.face_alive[f]).collect();
    let mut out = st.w.meta_only();
    let gather3 = |len: usize| len != 0;
    if gather3(st.w.uv0.len()) {
        out.uv0 = keep.iter().flat_map(|&f| [st.w.uv0[3 * f], st.w.uv0[3 * f + 1], st.w.uv0[3 * f + 2]]).collect();
    }
    if gather3(st.w.normal.len()) {
        out.normal = keep.iter().flat_map(|&f| [st.w.normal[3 * f], st.w.normal[3 * f + 1], st.w.normal[3 * f + 2]]).collect();
    }
    if gather3(st.w.color0.len()) {
        out.color0 = keep.iter().flat_map(|&f| [st.w.color0[3 * f], st.w.color0[3 * f + 1], st.w.color0[3 * f + 2]]).collect();
    }
    out.uv_extra = st
        .w
        .uv_extra
        .iter()
        .map(|t| if t.is_empty() { Vec::new() } else { keep.iter().flat_map(|&f| [t[3 * f], t[3 * f + 1], t[3 * f + 2]]).collect() })
        .collect();
    if !st.w.material.is_empty() {
        out.material = keep.iter().map(|&f| st.w.material[f]).collect();
    }
    if !st.w.skin.is_empty() {
        out.skin = keep.iter().flat_map(|&f| [st.w.skin[3 * f], st.w.skin[3 * f + 1], st.w.skin[3 * f + 2]]).collect();
    }
    out.validate(mesh.n_faces())?; // 3 x n_faces after the run
    let mut report = st.report;
    report.slide_retry_faces = retry_faces;
    report.normal_creases = ap.normal_creases.as_str().into();
    report.normal_crease_edges_in = creases.len();
    report.locked_junctions = locked_junctions;
    report.locked_junctions_lock = locked_junctions_lock;
    report.normals = if ap.rederive_normals { "rederive" } else { "carry" }.into();
    if !w.normal.is_empty() && ap.rederive_normals {
        let (n, changed) = rederive_normals(&mesh, &out.normal, ap.normal_seam_deg, ap.normals_crease_deg);
        out.normal = n;
        report.normals_rederived = changed;
    }
    let (mut seams_out, creases_out) = seam_edges_split(&mesh, &out, ap);
    report.normal_crease_edges_out = creases_out.len();
    seams_out.extend(creases_out);
    seams_out.sort_unstable();
    report.seam_edges_out = seams_out.len();
    report.seam_length_out = edges_length(&mesh, &seams_out);
    report.seam_edges_shared_in = shared_seams(m, &seams);
    report.seam_edges_shared_out = shared_seams(&mesh, &seams_out);
    if stats.faces_out > dp.target_faces {
        // FYM-A11: the stall histogram (diagnostics only; absent when the budget is reached, so those reports keep their bytes)
        let live = EdgeTable::build(&mesh.triangles).len();
        report.stall_refusals = Some(detail.refusals);
        report.stall_edges = Some(detail.stalled_edges);
        report.stall_edges_core_legal = Some(live.saturating_sub(detail.stalled_edges.total()));
        report.stall_edges_live = Some(live);
    }
    if ap.diagnose_floor {
        report.floor_in = Some(super::floor::floor_stats(m, &w.uv0, ap.uv_eps));
        report.floor_out = Some(super::floor::floor_stats(&mesh, &out.uv0, ap.uv_eps));
    }
    report.boundary_loops_in = boundary_loops(m);
    report.boundary_loops_out = boundary_loops(&mesh);
    report.opened_seams = (seams_out.len() - report.seam_edges_shared_out).saturating_sub(seams.len() - report.seam_edges_shared_in)
        + report.boundary_loops_out.saturating_sub(report.boundary_loops_in);
    if !w.uv0.is_empty() {
        let mut ratios = Vec::new();
        for (k, &f) in keep.iter().enumerate() {
            let uin = [w.uv0[3 * f], w.uv0[3 * f + 1], w.uv0[3 * f + 2]];
            let uout = [out.uv0[3 * k], out.uv0[3 * k + 1], out.uv0[3 * k + 2]];
            let (ai, ao) = (uv_area(uin), uv_area(uout));
            if ai.abs() > 1e-18 && ai * ao <= 0.0 {
                report.uv_flips_out += 1;
            }
            let t = mesh.triangles[k];
            let a1 = anisotropy(t.map(|v| mesh.positions[v as usize]), uout);
            let a0 = st.aniso0[f];
            if a1.is_finite() && a0.is_finite() {
                ratios.push(a1 / a0.max(1.0));
            }
        }
        report.uv_flips_out_sets = out
            .uv_extra
            .iter()
            .zip(&w.uv_extra)
            .map(|(uo, ui)| {
                if uo.is_empty() || ui.is_empty() {
                    return 0;
                }
                keep.iter()
                    .enumerate()
                    .filter(|&(k, &f)| {
                        let (ai, ao) = (uv_area([ui[3 * f], ui[3 * f + 1], ui[3 * f + 2]]), uv_area([uo[3 * k], uo[3 * k + 1], uo[3 * k + 2]]));
                        ai.abs() > 1e-18 && ai * ao <= 0.0
                    })
                    .count()
            })
            .collect();
        ratios.sort_by(|x, y| x.total_cmp(y));
        report.stretch_p95 = ratios.get(((ratios.len() as f64) * 0.95) as usize).or(ratios.last()).copied().unwrap_or(1.0);
    }
    if !w.normal.is_empty() {
        report.normals_opposed_in = opposed_normal_corners(m, &w.normal);
        report.normals_opposed_out = opposed_normal_corners(&mesh, &out.normal);
    }
    report.budget_reached = mesh.n_faces() <= dp.target_faces;
    report.relaxed = report.passes.len() > 1;
    report.stall_guard = dp.stall_guard.is_some();
    report.stopped = stats.stopped.clone().unwrap_or_default();
    if !report.budget_reached && !w.uv0.is_empty() {
        report.keep_uv_floor = Some(keep_uv_floor(m, &hard, protected, &mesh, &out, ap, dp, &detail, &report));
    }
    if !w.is_empty() {
        let pass_summary = |passes: &[AttrRelaxPass]| -> String {
            passes
                .iter()
                .map(|p| format!("p{}: -{} (stretch<={}, curve_tol={})", p.pass, p.faces_removed, p.max_stretch, p.curve_tol))
                .collect::<Vec<_>>()
                .join(", ")
        };
        if report.relaxed && report.budget_reached {
            out.notes.push(format!(
                "decimate: staged relaxation reached target {} faces ({} -> {}) without UV flips or seam crossings [{}]; final stretch_p95={:.3}",
                dp.target_faces,
                m.n_faces(),
                mesh.n_faces(),
                pass_summary(&report.passes),
                report.stretch_p95
            ));
        } else if !report.budget_reached {
            let ctl_part = detail.controls.as_ref().map(|c| {
                let lb = c
                    .lower_bound_faces
                    .map(|v| format!(", lock lower bound {v} faces"))
                    .unwrap_or_default();
                format!(
                    "locked={}, curve={}, curve_tol={}{lb}",
                    c.stalled_locked, c.stalled_curve, c.refused_curve_tol
                )
            });
            let detail_part = match ctl_part {
                Some(s) => format!(
                    "{s}, uv_flip={}, uv_stretch={}, normal_flip={}",
                    report.refused_uv_flip, report.refused_uv_stretch, report.refused_normal_flip
                ),
                None => format!(
                    "uv_flip={}, uv_stretch={}, normal_flip={}",
                    report.refused_uv_flip, report.refused_uv_stretch, report.refused_normal_flip
                ),
            };
            let relax_state = if ap.relax_to_budget {
                format!("after {} passes [{}]", report.passes.len(), pass_summary(&report.passes))
            } else {
                "with relax_to_budget=false (pass 1 only)".into()
            };
            let relax_state = if retry_faces.is_some() {
                "at the slide stop count, reallocated with free seams".into()
            } else if stats.stopped.as_deref() == Some("error_bound") {
                format!(
                    "by the error bound (collapse cost {:.3e} > k x median {:.3e} of the previous accepted collapses, error {:.2e} x bbox diag) {relax_state}",
                    stats.stop_cost.unwrap_or(0.0),
                    stats.stop_median_cost.unwrap_or(0.0),
                    stats.stop_error.unwrap_or(0.0)
                )
            } else {
                relax_state
            };
            let crossings = if retry_faces.is_some() { "" } else { "0 seam crossings, " };
            let msg = format!(
                "budget {} not reached (stopped at {} faces {relax_state}; {crossings}{} UV flips, stretch_p95={:.3}; {detail_part})",
                dp.target_faces,
                mesh.n_faces(),
                report.uv_flips_out,
                report.stretch_p95
            );
            report.budget_message = msg.clone();
            out.notes.push(format!("decimate: {msg}"));
        }
    }
    Ok(AttrDecimateOut { mesh, attrs: out, stats, detail, report })
}

/// FYM-A12: the `"attributes"` object of a step (`decimate.qem`, `decimate.qem_multipart`) as [`AttrDecimateParams`];
/// errors name the step's module `who`.
pub fn attr_params_from_json(who: &str, a: &serde_json::Value) -> Result<AttrDecimateParams> {
    let mut ap = AttrDecimateParams::default();
    let o = a.as_object().ok_or_else(|| Error::Invalid(format!("{who}: params: attributes must be an object")))?;
    for (k, x) in o {
        let bad = || Error::Invalid(format!("{who}: params: attributes.{k} has the wrong type"));
        match k.as_str() {
            "protect_seams" => ap.protect_seams = x.as_bool().ok_or_else(bad)?,
            "uv_eps" => ap.uv_eps = x.as_f64().ok_or_else(bad)? as f32,
            "normal_seam_deg" => ap.normal_seam_deg = x.as_f64().ok_or_else(bad)?,
            "color_eps" => ap.color_eps = x.as_f64().ok_or_else(bad)? as f32,
            "curve_tol" => ap.curve_tol = x.as_f64().ok_or_else(bad)?,
            "max_stretch" => ap.max_stretch = x.as_f64().ok_or_else(bad)?,
            "relax_to_budget" => ap.relax_to_budget = x.as_bool().ok_or_else(bad)?,
            "relax_max_stretch" => ap.relax_max_stretch = x.as_f64().ok_or_else(bad)?,
            "relax_curve_tol" => ap.relax_curve_tol = x.as_f64().ok_or_else(bad)?,
            "seam_mode" => {
                ap.seam_mode = match x.as_str() {
                    Some("locked") => SeamMode::Locked,
                    Some("slide") => SeamMode::Slide,
                    Some("free") => SeamMode::Free,
                    _ => {
                        return Err(Error::Invalid(
                            format!("{who}: params: attributes.seam_mode must be \"locked\", \"slide\" or \"free\""),
                        ))
                    }
                }
            }
            "uv_weight" => ap.uv_weight = Some(x.as_f64().ok_or_else(bad)?),
            "seam_uv_tol" => ap.seam_uv_tol = x.as_f64().ok_or_else(bad)?,
            "seam_uv_cap" => ap.seam_uv_cap = x.as_f64().ok_or_else(bad)?,
            "seam_penalty" => ap.seam_penalty = x.as_f64().ok_or_else(bad)?,
            "slide_curve_tol" => ap.slide_curve_tol = x.as_f64().ok_or_else(bad)?,
            "seam_weight" => ap.seam_weight = x.as_f64().ok_or_else(bad)?,
            "normal_creases" => {
                ap.normal_creases = match x.as_str() {
                    Some("lock") => NormalCreases::Lock,
                    Some("cost") => NormalCreases::Cost,
                    _ => {
                        return Err(Error::Invalid(
                            format!("{who}: params: attributes.normal_creases must be \"lock\" or \"cost\""),
                        ))
                    }
                }
            }
            "normals" => match x.as_str() {
                Some("carry") => ap.rederive_normals = false,
                Some("rederive") => ap.rederive_normals = true,
                _ => {
                    return Err(Error::Invalid(
                        format!("{who}: params: attributes.normals must be \"carry\" or \"rederive\""),
                    ))
                }
            },
            "normals_crease_deg" => ap.normals_crease_deg = x.as_f64().ok_or_else(bad)?,
            "normal_weight" => ap.normal_weight = x.as_f64().ok_or_else(bad)?,
            "skin_weight" => ap.skin_weight = x.as_f64().ok_or_else(bad)?,
            "junction_rule" => {
                ap.junction_rule = match x.as_str() {
                    Some("price") => JunctionRule::Price,
                    Some("refuse") => JunctionRule::Refuse,
                    _ => {
                        return Err(Error::Invalid(
                            format!("{who}: params: attributes.junction_rule must be \"price\" or \"refuse\""),
                        ))
                    }
                }
            }
            "seam_place" => ap.seam_place = x.as_bool().ok_or_else(bad)?,
            "slide_retry" => ap.slide_retry = x.as_bool().ok_or_else(bad)?,
            "texture_weights" => ap.texture_weights = x.as_bool().ok_or_else(bad)?,
            "textured" => ap.textured = x.as_bool().ok_or_else(bad)?,
            "keep_parts" => ap.keep_parts = x.as_bool().ok_or_else(bad)?,
            "diagnose_floor" => ap.diagnose_floor = x.as_bool().ok_or_else(bad)?,
            "normal_fix" => match x.as_str() {
                Some("repair") => (ap.check_normals, ap.normal_fix) = (true, NormalFix::Repair),
                Some("refuse") => (ap.check_normals, ap.normal_fix) = (true, NormalFix::Refuse),
                Some("off") => ap.check_normals = false,
                _ => {
                    return Err(Error::Invalid(
                        format!("{who}: params: attributes.normal_fix must be \"repair\", \"refuse\" or \"off\""),
                    ))
                }
            },
            _ => {
                return Err(Error::Invalid(format!(
                    "{who}: params: unknown attributes key '{k}' (protect_seams, uv_eps, normal_seam_deg, color_eps, curve_tol, max_stretch, relax_to_budget, relax_max_stretch, relax_curve_tol, seam_mode, slide_retry, texture_weights, textured, keep_parts, uv_weight, seam_uv_tol, seam_uv_cap, slide_curve_tol, seam_penalty, seam_weight, normal_creases, normal_fix, normals, normals_crease_deg, normal_weight, skin_weight, junction_rule, seam_place, diagnose_floor)"
                )))
            }
        }
    }
    Ok(ap)
}

/// The `decimate.qem` params of a recipe step plus the optional `"attributes"` object (`protect_seams`, `uv_eps`,
/// `normal_seam_deg`, `color_eps`, `curve_tol`, `max_stretch`, `relax_to_budget`, `relax_max_stretch`,
/// `relax_curve_tol`; unknown keys are an error). The QEM part is parsed and validated by the module itself; no
/// pinch-vertex split runs (the `clean.t210` before it makes the mesh manifold).
pub fn decimate_params_from_json(v: &serde_json::Value) -> Result<(DecimateParams, AttrDecimateParams)> {
    use crate::module::Module;
    let mut v = v.clone();
    let mut ap = AttrDecimateParams::default();
    if let Some(obj) = v.as_object_mut() {
        if let Some(a) = obj.remove("attributes") {
            ap = attr_params_from_json("decimate.qem", &a)?;
        }
    }
    ap.validate()?;
    let p = crate::modules::decimate::DECIMATE_QEM.parse_params(&v)?;
    let q = p.get::<crate::modules::decimate::QemParams>()?.clone();
    let dp = DecimateParams {
        target_faces: q.target_faces,
        crease_deg: q.crease_deg,
        crease_weight: q.crease_weight,
        max_normal_turn_deg: q.max_normal_turn_deg,
        min_edge: q.min_edge,
        min_angle_deg: q.min_angle_deg,
        controls: q.controls,
        // FYM-E1: with attributes the error bound is ON unless the step says `"stall_guard": false`
        stall_guard: match &q.stall_guard {
            None => Some(crate::decimate::StallGuard::default()),
            Some(s) => s.resolve(),
        },
        ..Default::default()
    };
    Ok((dp, ap))
}
