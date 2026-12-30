//! FYM-UV1: automatic UV unwrapping (charts + parameterisation + packing), no baking. Design and sources:
//! docs/design/UV_UNWRAP_v01.md. Every stage follows a published method (named in the stage files):
//!
//! 1. [`charts`]: region growing with xatlas' cost terms, farthest-point seeds, disk enforcement.
//! 2. [`param`]: LSCM (Lévy et al. 2002), Tutte/Floater start when LSCM flips, ARAP local/global refinement
//!    (Liu et al. 2008) with an injective line search (Smith and Schaefer 2015); a chart that flips, overlaps itself
//!    or exceeds the stretch bound (Sander et al. 2001 L2) is split and redone. Neighbouring charts are then merged
//!    while the union still flattens cleanly (farthing's `merge_charts`, MIT-0).
//! 3. [`pack`]: min-area rectangle rotation, xatlas-style bitmap packing with a texel margin, scale search.
//! 4. [`check`]: 0 flipped, 0 overlapping triangle pairs (exact), every UV in [0, 1]^2, checked on the f32 output;
//!    a failing chart is split and the atlas re-packed (bounded), else [`crate::Error::Uv`].
//!
//! Output: one UV per triangle corner (`3*f + c`), V up (OpenGL / OBJ convention; the glTF writer of the CLI flips V).
//! Positions and triangles are never changed: seams only become UV wedges. Deterministic: no hashing order and no
//! thread-count dependence (charts are solved in parallel and collected in order).

// `!(x > 0.0)` on purpose throughout: it also catches NaN
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod borders;
pub mod charts;
mod check;
pub mod dev;
pub mod pack;
mod param;
pub mod quadloop;
pub mod stack;
mod topo;
pub mod wrap;

pub use borders::BorderParams;
pub use charts::SegParams;
pub use dev::DevParams;
pub use pack::PackParams;
pub use quadloop::QuadParams;
pub use stack::StackParams;
pub use wrap::WrapParams;

fn is_default<T: Default + PartialEq>(x: &T) -> bool {
    *x == T::default()
}

/// FYM-UV4 item 3a: chart orientation before packing.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OrientParams {
    /// turn every chart (in quarter turns after the minimum-area rectangle, so its axes stay snapped to 0 / 90
    /// degrees) so that the world `up` direction points to +V, and pack without turning charts
    pub upright: bool,
    /// the world up direction (default +Y, the glTF convention)
    pub up: [f64; 3],
}

impl Default for OrientParams {
    fn default() -> Self {
        OrientParams { upright: false, up: [0.0, 1.0, 0.0] }
    }
}

use crate::mesh::TriMesh;
use crate::{Error, Result};
use param::{ChartMesh, P2};
use rayon::prelude::*;
use topo::{Topo, NONE};

/// Unwrapper parameters (CLI flags and the `uv.unwrap` router module's JSON).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UvParams {
    /// atlas side in texels (16..=16384)
    pub texture_size: u32,
    /// gap between charts in texels (0..=64)
    pub margin_px: u32,
    /// a chart whose Sander L2 stretch exceeds this is split (>= 1)
    pub max_stretch: f64,
    /// a chart whose worst triangle stretch (Sander Linf) exceeds this is split, and a merge that would exceed it is
    /// refused (0 = off; else >= 1; FYM-UV2)
    pub max_stretch_linf: f64,
    /// merge neighbouring charts while the union stays below this L2 stretch (>= 1; <= max_stretch is used)
    pub merge_stretch: f64,
    /// soft cap on the chart count: past it, merging continues up to `max_stretch` (0 = off)
    pub max_charts: usize,
    /// ARAP iterations per chart (0 = LSCM / Tutte only)
    pub arap_iters: usize,
    /// merge passes (0 = no merging)
    pub merge_passes: usize,
    /// chart segmentation (stage 1)
    pub seg: SegParams,
    /// chart border straightening (FYM-UV2)
    pub border: BorderParams,
    /// packing (FYM-UV2)
    pub pack: PackParams,
    /// FYM-UV4: developable charts (opt-in)
    #[serde(skip_serializing_if = "is_default")]
    pub dev: DevParams,
    /// FYM-UV4: grid charts along the edge loops of quad inputs (opt-in)
    #[serde(skip_serializing_if = "is_default")]
    pub quad: QuadParams,
    /// FYM-UV4: upright chart orientation (opt-in)
    #[serde(skip_serializing_if = "is_default")]
    pub orient: OrientParams,
    /// FYM-UV4: mirror-symmetric stacking (opt-in; breaks unique baking)
    #[serde(skip_serializing_if = "is_default")]
    pub stack: StackParams,
    /// FYM-UV6: proper-wrap charts (opt-in)
    #[serde(skip_serializing_if = "is_default")]
    pub wrap: WrapParams,
}

impl Default for UvParams {
    fn default() -> Self {
        UvParams {
            texture_size: 1024,
            margin_px: 4,
            max_stretch: 1.10,
            max_stretch_linf: 1.1,
            merge_stretch: 1.02,
            max_charts: 0,
            arap_iters: 12,
            merge_passes: 12,
            seg: SegParams::default(),
            border: BorderParams::default(),
            pack: PackParams::default(),
            dev: DevParams::default(),
            quad: QuadParams::default(),
            orient: OrientParams::default(),
            stack: StackParams::default(),
            wrap: WrapParams::default(),
        }
    }
}

impl UvParams {
    /// Range checks (error names the field).
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Invalid(format!("uv: {m}")));
        if !(16..=16384).contains(&self.texture_size) {
            return bad(format!("texture_size {} outside 16..=16384", self.texture_size));
        }
        if self.margin_px > 64 || 2 * self.margin_px + 4 >= self.texture_size {
            return bad(format!("margin_px {} outside 0..=64 or too large for texture_size {}", self.margin_px, self.texture_size));
        }
        if !(self.max_stretch.is_finite() && self.max_stretch >= 1.0) {
            return bad(format!("max_stretch {} must be finite and >= 1", self.max_stretch));
        }
        if !(self.max_stretch_linf == 0.0 || (self.max_stretch_linf.is_finite() && self.max_stretch_linf >= 1.0)) {
            return bad(format!("max_stretch_linf {} must be 0 (off) or finite and >= 1", self.max_stretch_linf));
        }
        if !(self.merge_stretch.is_finite() && self.merge_stretch >= 1.0) {
            return bad(format!("merge_stretch {} must be finite and >= 1", self.merge_stretch));
        }
        if self.arap_iters > 1000 || self.merge_passes > 1000 {
            return bad("arap_iters and merge_passes must be <= 1000".into());
        }
        let s = &self.seg;
        for (n, v) in [
            ("seg.max_cost", s.max_cost),
            ("seg.normal_deviation_weight", s.normal_deviation_weight),
            ("seg.roundness_weight", s.roundness_weight),
            ("seg.straightness_weight", s.straightness_weight),
            ("seg.normal_seam_weight", s.normal_seam_weight),
        ] {
            if !(v.is_finite() && (0.0..=1e6).contains(&v)) {
                return bad(format!("{n} {v} outside 0..=1e6"));
            }
        }
        if !(s.seam_deg.is_finite() && (0.0..=180.0).contains(&s.seam_deg)) || !(s.max_normal_deg.is_finite() && (0.0..=180.0).contains(&s.max_normal_deg)) {
            return bad("seg.seam_deg and seg.max_normal_deg must be in 0..=180".into());
        }
        if !(s.max_chart_area.is_finite() && (0.0..=1.0).contains(&s.max_chart_area)) {
            return bad(format!("seg.max_chart_area {} outside 0..=1", s.max_chart_area));
        }
        if !matches!(self.pack.rotations, 2 | 4) {
            return bad(format!("pack.rotations {} must be 2 or 4", self.pack.rotations));
        }
        let b = &self.border;
        if b.band_rings > 64 || b.passes > 100 {
            return bad("border.band_rings must be <= 64 and border.passes <= 100".into());
        }
        for (n, v) in [("border.feature_weight", b.feature_weight), ("border.merge_straightness_weight", b.merge_straightness_weight)] {
            if !(v.is_finite() && (0.0..=1e6).contains(&v)) {
                return bad(format!("{n} {v} outside 0..=1e6"));
            }
        }
        self.dev.validate().or_else(bad)?;
        self.quad.validate().or_else(bad)?;
        self.stack.validate().or_else(bad)?;
        self.wrap.validate().or_else(bad)?;
        let u = self.orient.up;
        if !(u.iter().all(|x| x.is_finite()) && crate::math::norm(u) > 0.0) {
            return bad(format!("orient.up {u:?} must be a finite non-zero vector"));
        }
        Ok(())
    }
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// What the unwrapper did and the guarantees it checked.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct UvReport {
    pub faces: usize,
    pub charts: usize,
    pub single_tri_charts: usize,
    /// charts after segmentation + disk enforcement (before split / merge)
    pub charts_segmented: usize,
    pub splits: usize,
    pub merges: usize,
    /// chart borders re-routed by the FYM-UV2 straightening (omitted when 0)
    #[serde(skip_serializing_if = "is_zero")]
    pub reroutes: usize,
    /// charts whose final map started from LSCM / from Tutte / single triangles
    pub lscm_charts: usize,
    pub tutte_charts: usize,
    /// area-weighted Sander L2 / max Linf over the atlas (texel density is uniform, so this is the atlas stretch)
    pub stretch_l2: f64,
    pub stretch_linf: f64,
    /// UV area / atlas area
    pub utilisation: f64,
    /// texels per mesh unit
    pub texels_per_unit: f64,
    pub texture_size: u32,
    pub margin_px: u32,
    pub pack_tries: usize,
    /// guarantee re-pack rounds (0 = the first atlas passed)
    pub repair_rounds: usize,
    /// checked on the written values (FYM-F1 + FYM-UV5v: counts of the WRITTEN atlas, always 0 on Ok; failed repair
    /// rounds accumulate into the `*_repaired` fields)
    pub flipped: usize,
    pub overlapping: usize,
    pub out_of_bounds: usize,
    /// FYM-F1: what the failed repair rounds found and subsequent re-pack / fallback rounds fixed (summed over failed
    /// rounds; omitted when 0)
    #[serde(skip_serializing_if = "is_zero")]
    pub flipped_repaired: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub overlapping_repaired: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub out_of_bounds_repaired: usize,
    /// FYM-F1: faces of zero 3D area (area <= 1e-12 x the bounding-box diagonal squared; omitted when 0). Under
    /// FYM-UV5's exact final check their written UV signed area is still guaranteed >= 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub degenerate_faces: usize,
    /// max_charts was set and the count is still above it
    pub max_charts_missed: bool,
    /// FYM-UV5: faces the guarantee fallback took out of their charts and laid out as single, axis-aligned triangles
    /// (a sliver or zero-area triangle whose written UV flipped or overlapped; omitted when 0)
    #[serde(skip_serializing_if = "is_zero")]
    pub guarantee_fallback_faces: usize,
    /// FYM-UV5: guarantee fallback rounds after the split-and-re-pack rounds (omitted when 0)
    #[serde(skip_serializing_if = "is_zero")]
    pub guarantee_fallback_rounds: usize,
    /// FYM-UV4 developable charts (present only when `dev.on`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dev: Option<dev::DevReport>,
    /// FYM-UV4 quad-loop grid charts (present only when `quad.on`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quad: Option<quadloop::QuadReport>,
    /// FYM-UV4 upright orientation: charts turned by a quarter turn or more (present only when `orient.upright`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upright_turned: Option<usize>,
    /// FYM-UV4 mirror stacking (present only when `stack.symmetric`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stack: Option<stack::StackReport>,
    /// FYM-UV6 proper-wrap charts (present only when `wrap.on`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrap: Option<wrap::WrapReport>,
}

/// Unwrap result: per-corner UVs (`3*f + c`), the chart of every face, the report.
#[derive(Clone, Debug)]
pub struct UvOut {
    pub uv: Vec<[f32; 2]>,
    pub chart_of_face: Vec<u32>,
    pub report: UvReport,
    /// wall seconds per stage (segment, solve, merge, pack + check); not part of the report (not deterministic)
    pub seconds: StageSeconds,
}

/// Wall seconds per stage.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct StageSeconds {
    pub segment: f64,
    pub solve: f64,
    pub merge: f64,
    pub pack: f64,
}

/// A solved chart.
struct Solved {
    cm: ChartMesh,
    uv: Vec<P2>,
    l2: f64,
    linf: f64,
    /// 0 single, 1 lscm, 2 tutte, 3 developable unroll (FYM-UV4), 4 quad grid (FYM-UV4)
    method: u8,
    fill: f64,
    /// FYM-UV4: built by the developable / quad-loop stage: never merged or re-routed
    frozen: bool,
    /// FYM-UV4: axis-aligned by construction (quad grid): packed without the minimum-area rotation
    axis: bool,
}

fn fill_of(cm: &ChartMesh, uv: &[P2]) -> f64 {
    let (c, s) = pack::min_area_rotation(uv);
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for p in uv {
        let x = c * p[0] - s * p[1];
        let y = s * p[0] + c * p[1];
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    let a: f64 = cm.tris.iter().map(|t| param::uv_area(uv, t).abs()).sum();
    let r = (x1 - x0) * (y1 - y0);
    if r > 0.0 {
        a / r
    } else {
        1.0
    }
}

/// Sum of the absolute UV areas of a chart's triangles.
fn uv_area_of(cm: &ChartMesh, uv: &[P2]) -> f64 {
    cm.tris.iter().map(|t| param::uv_area(uv, t).abs()).sum()
}

/// Valid chart map: every non-degenerate triangle strictly positive, degenerate ones not negative, no two
/// triangles' interiors overlapping.
fn valid(cm: &ChartMesh, uv: &[P2]) -> bool {
    if uv.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return false;
    }
    let ok_sign = cm.tris.iter().zip(&cm.area3).all(|(t, &a3)| {
        let a = param::uv_area(uv, t);
        if a3 > 0.0 {
            a > 0.0
        } else {
            a >= 0.0
        }
    });
    if !ok_sign {
        return false;
    }
    let tris: Vec<[P2; 3]> = cm.tris.iter().map(|t| t.map(|v| uv[v as usize])).collect();
    let ext = uv.iter().fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs())).max(1e-300);
    check::overlaps(&tris, 1e-9 * ext).is_empty()
}

/// FYM-DG1: the stage-4 overlap check ([`check::overlaps`]) on any UV triangles (diagnose's input UV set): indices of
/// triangles whose interior meets another's, `eps` as there.
pub(crate) fn overlap_faces(tris: &[[[f64; 2]; 3]], eps: f64) -> Vec<usize> {
    check::overlaps(tris, eps)
}

/// Parameterises one disk chart; None = invalid or above the stretch bound (caller splits).
fn solve_chart(t: &Topo, faces: &[u32], p: &UvParams, bound: f64) -> Option<Solved> {
    let cm = ChartMesh::new(t, faces);
    if faces.len() == 1 {
        let uv = param::single(&cm);
        let (l2, linf) = param::stretch(&cm, &uv);
        let fill = fill_of(&cm, &uv);
        return Some(Solved { cm, uv, l2, linf, method: 0, fill, frozen: false, axis: false });
    }
    let mut start = None;
    if let Some(mut uv) = param::lscm(t, &cm) {
        param::normalize_area(&cm, &mut uv);
        if valid(&cm, &uv) {
            start = Some((uv, 1u8));
        }
    }
    if start.is_none() {
        if let Some(mut uv) = param::tutte(t, &cm) {
            param::normalize_area(&cm, &mut uv);
            if valid(&cm, &uv) {
                start = Some((uv, 2u8));
            }
        }
    }
    let (start, method) = start?;
    let s_st = param::stretch(&cm, &start);
    // FYM-UV2: with a Linf bound, a map within both bounds is preferred over a lower-L2 map that breaks Linf
    let lim = p.max_stretch_linf;
    let ok_inf = |linf: f64| lim == 0.0 || linf <= lim;
    let mut best = (start.clone(), s_st);
    if p.arap_iters > 0 {
        let mut r = param::arap(&cm, &start, p.arap_iters);
        param::normalize_area(&cm, &mut r);
        let s_r = param::stretch(&cm, &r);
        let better = if ok_inf(s_r.1) == ok_inf(s_st.1) { s_r.0 < s_st.0 } else { ok_inf(s_r.1) };
        if better && valid(&cm, &r) {
            best = (r, s_r);
        }
    }
    let (uv, (l2, linf)) = best;
    if !(l2 <= bound) || !ok_inf(linf) {
        return None;
    }
    let fill = fill_of(&cm, &uv);
    Some(Solved { cm, uv, l2, linf, method, fill, frozen: false, axis: false })
}

/// FYM-UV8b (`border.final_band`): the map of chart `old` after a border re-route gave it the faces `faces`: the
/// vertices it had keep their UV (also those on the old border, now inside), the new ones are placed by LSCM with
/// all kept vertices pinned ([`param::lscm_pinned`]; Sander et al. 2003 section 4). When the chart only lost faces,
/// its old map restricted to them. Only the chart's own old map pins (the other chart's UV frame is unrelated).
/// None = no valid map within the bounds (the re-route is refused).
fn band_resolve(t: &Topo, old: &Solved, faces: &[u32], p: &UvParams) -> Option<Solved> {
    let cm = ChartMesh::new(t, faces);
    if faces.len() == 1 {
        return solve_chart(t, faces, p, p.max_stretch);
    }
    let pins: Vec<Option<P2>> = cm.verts.iter().map(|v| old.cm.verts.binary_search(v).ok().map(|i| old.uv[i])).collect();
    let mut uv = if pins.iter().all(|q| q.is_some()) {
        pins.iter().map(|q| q.expect("pinned")).collect()
    } else {
        param::lscm_pinned(&cm, &pins)?
    };
    param::normalize_area(&cm, &mut uv);
    if !valid(&cm, &uv) {
        return None;
    }
    let (l2, linf) = param::stretch(&cm, &uv);
    let lim = p.max_stretch_linf;
    if !(l2 <= p.max_stretch) || !(lim == 0.0 || linf <= lim) {
        return None;
    }
    let fill = fill_of(&cm, &uv);
    Some(Solved { cm, uv, l2, linf, method: old.method, fill, frozen: false, axis: false })
}

/// Solves every chart, splitting failures until all are valid (a single triangle always is).
fn solve_all(t: &Topo, charts: Vec<Vec<u32>>, p: &UvParams, splits: &mut usize) -> Vec<Solved> {
    let mut local = vec![NONE; t.n_faces()];
    let mut inset = vec![false; t.n_faces()];
    let mut todo = charts;
    let mut done: Vec<(Vec<u32>, Solved)> = Vec::new();
    // FYM-P1: fraction = faces in solved charts / faces (a failed chart is split and solved again)
    let solved_faces = std::sync::atomic::AtomicUsize::new(0);
    let nf_all = t.n_faces();
    // each round splits every failure in two; parts shrink, so at most ~log2(n) + n rounds; bounded explicitly
    for _round in 0..(2 * t.n_faces() + 8) {
        if todo.is_empty() {
            break;
        }
        let res: Vec<Option<Solved>> = todo
            .par_iter()
            .map(|c| {
                let r = solve_chart(t, c, p, p.max_stretch);
                if r.is_some() {
                    let n = solved_faces.fetch_add(c.len(), std::sync::atomic::Ordering::Relaxed) + c.len();
                    crate::progress::tick(n, nf_all);
                } else {
                    crate::progress::checkpoint();
                }
                r
            })
            .collect();
        let mut next = Vec::new();
        for (c, r) in todo.into_iter().zip(res) {
            match r {
                Some(s) => done.push((c, s)),
                None => {
                    crate::progress::checkpoint();
                    *splits += 1;
                    let (a, b) = charts::split2(t, &c, &mut local);
                    for mut part in [a, b] {
                        part.sort_unstable();
                        // a Voronoi part is connected but may not be a disk
                        if part.len() > 1 && !charts::is_disk(t, &part, &mut inset) {
                            next.extend(charts::make_disks(t, vec![part]));
                        } else {
                            next.push(part);
                        }
                    }
                }
            }
        }
        todo = next;
    }
    assert!(todo.is_empty(), "uv: split rounds exhausted");
    done.sort_by_key(|(c, _)| c[0]);
    done.into_iter().map(|(_, s)| s).collect()
}

/// farthing `merge_charts` (MIT-0), re-written: neighbouring charts ranked by shared border length over the smaller
/// perimeter, merged in matched batches while the union is a disk, flattens validly within `bound` stretch and fills
/// its rectangle at least as well as the worse part (or `fill_floor`).
#[allow(clippy::too_many_arguments)]
fn merge(t: &Topo, mut slots: Vec<Option<Solved>>, p: &UvParams, passes: usize, bound: f64, min_score: f64, fill_floor: f64, target: usize, merges: &mut usize) -> Vec<Option<Solved>> {
    let nf = t.n_faces();
    let mut owner = vec![NONE; nf];
    for (c, s) in slots.iter().enumerate() {
        for &f in &s.as_ref().expect("live slot").cm.faces {
            owner[f as usize] = c as u32;
        }
    }
    let mut failed: std::collections::BTreeSet<(u32, u32)> = std::collections::BTreeSet::new();
    let mut inset = vec![false; nf];
    for _ in 0..passes {
        crate::progress::checkpoint();
        let live = slots.iter().filter(|s| s.is_some()).count();
        if target > 0 && live <= target {
            break;
        }
        let mut perim = vec![0.0f64; slots.len()];
        let mut shared: Vec<((u32, u32), f64, [u32; 2])> = Vec::new();
        for f in 0..nf {
            let cf = owner[f];
            for k in 0..3 {
                let g = t.adj[f][k];
                let l = t.elen[f][k];
                if g == NONE || owner[g as usize] != cf {
                    perim[cf as usize] += l;
                }
                if g != NONE && owner[g as usize] != cf && (f as u32) < g {
                    let cg = owner[g as usize];
                    let tv = t.vid[f];
                    shared.push(((cf.min(cg), cf.max(cg)), l, [tv[k], tv[(k + 1) % 3]]));
                }
            }
        }
        shared.sort_by_key(|a| a.0);
        let mut pairs: Vec<(f64, u32, u32)> = Vec::new();
        let mut i = 0;
        while i < shared.len() {
            let mut j = i;
            let mut len = 0.0;
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            while j < shared.len() && shared[j].0 == shared[i].0 {
                len += shared[j].1;
                for v in shared[j].2 {
                    let q = t.pos[v as usize];
                    for d in 0..3 {
                        lo[d] = lo[d].min(q[d]);
                        hi[d] = hi[d].max(q[d]);
                    }
                }
                j += 1;
            }
            let (a, b) = shared[i].0;
            let mut score = len / perim[a as usize].min(perim[b as usize]).max(1e-300);
            if p.border.merge_straightness_weight > 0.0 {
                score *= 1.0 + p.border.merge_straightness_weight * borders::crookedness(len, lo, hi);
            }
            let frozen = |c: u32| slots[c as usize].as_ref().is_some_and(|s| s.frozen);
            if score >= min_score && !failed.contains(&(a, b)) && !frozen(a) && !frozen(b) {
                pairs.push((score, a, b));
            }
            i = j;
        }
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        let mut used = vec![false; slots.len()];
        let mut batch = Vec::new();
        for &(_, a, b) in &pairs {
            if !used[a as usize] && !used[b as usize] {
                used[a as usize] = true;
                used[b as usize] = true;
                batch.push((a, b));
            }
        }
        if batch.is_empty() {
            break;
        }
        let unions: Vec<Vec<u32>> = batch
            .iter()
            .map(|&(a, b)| {
                let mut u: Vec<u32> = slots[a as usize].as_ref().unwrap().cm.faces.iter().chain(&slots[b as usize].as_ref().unwrap().cm.faces).copied().collect();
                u.sort_unstable();
                u
            })
            .collect();
        let disk: Vec<bool> = unions.iter().map(|u| charts::is_disk(t, u, &mut inset)).collect();
        let res: Vec<Option<Solved>> = batch
            .par_iter()
            .zip(unions.par_iter())
            .zip(disk.par_iter())
            .map(|((&(a, b), u), &is_d)| {
                crate::progress::checkpoint();
                if !is_d {
                    return None;
                }
                let s = solve_chart(t, u, p, bound)?;
                let (fa, fb) = (slots[a as usize].as_ref().unwrap().fill, slots[b as usize].as_ref().unwrap().fill);
                (s.fill >= fa.min(fb).min(fill_floor)).then_some(s)
            })
            .collect();
        let mut any = false;
        // a batch can hold more pairs than are left to the target: apply in score order and stop on reaching it
        let mut left = live;
        for (&(a, b), r) in batch.iter().zip(res) {
            if target > 0 && left <= target {
                break;
            }
            match r {
                Some(s) => {
                    for &f in &slots[b as usize].as_ref().unwrap().cm.faces {
                        owner[f as usize] = a;
                    }
                    slots[a as usize] = Some(s);
                    slots[b as usize] = None;
                    failed.retain(|&(x, y)| x != a && y != a && x != b && y != b);
                    *merges += 1;
                    left -= 1;
                    any = true;
                }
                None => {
                    failed.insert((a, b));
                }
            }
        }
        if !any && batch.len() == pairs.len() {
            break;
        }
    }
    slots
}

/// FYM-UV4: quarter turns (counter-clockwise, 0..=3) that bring the world `up` direction closest to +V for a chart
/// laid out as `r` (the area-weighted gradient of the height `up . x` in UV; 0 when the chart has no height change).
fn upright_turns(t: &Topo, s: &Solved, r: &[P2], up: [f64; 3]) -> usize {
    let (mut gx, mut gy) = (0.0, 0.0);
    for tr in &s.cm.tris {
        let [a, b, c] = tr.map(|v| r[v as usize]);
        let h = tr.map(|v| crate::math::dot(t.pos[s.cm.verts[v as usize] as usize], up));
        let (e1, e2) = ([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]);
        let det = e1[0] * e2[1] - e1[1] * e2[0];
        if !(det.abs() > 0.0) {
            continue;
        }
        let (d1, d2) = (h[1] - h[0], h[2] - h[0]);
        // G . e1 = d1, G . e2 = d2; weighted by the UV area (|det| / 2)
        let g = [(d1 * e2[1] - d2 * e1[1]) / det, (e1[0] * d2 - e2[0] * d1) / det];
        let w = det.abs();
        gx += w * g[0];
        gy += w * g[1];
    }
    if !(gx * gx + gy * gy > 0.0) {
        return 0;
    }
    // after k quarter turns the gradient angle is phi + k * 90 deg; pick k closest to +V (90 deg)
    let phi = gy.atan2(gx);
    (0..4)
        .min_by(|&a: &usize, &b: &usize| {
            let d = |k: usize| {
                let x = phi + k as f64 * std::f64::consts::FRAC_PI_2 - std::f64::consts::FRAC_PI_2;
                x.sin().atan2(x.cos()).abs()
            };
            d(a).total_cmp(&d(b)).then(a.cmp(&b))
        })
        .unwrap_or(0)
}

/// UVs are snapped to multiples of 2^-24 in [0, 1]: such a value and `1 - value` are both exact in f32, so the
/// checks below hold for the V-up values and for the glTF (`1 - v`) values the writer stores.
fn snap(x: f64) -> f32 {
    const G: f64 = (1u64 << 24) as f64;
    ((x.clamp(0.0, 1.0) * G).round() / G) as f32
}

pub(super) fn count_degenerate_faces(pos: &[[f64; 3]], areas: &[f64]) -> usize {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for q in pos {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let d2 = (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>();
    let tol = if d2.is_finite() { 1e-12 * d2 } else { 0.0 };
    areas.iter().filter(|&&a| a <= tol).count()
}

/// Unwraps `m`: new UVs for every corner, positions and triangles untouched.
pub fn unwrap(m: &TriMesh, p: &UvParams) -> Result<UvOut> {
    unwrap_with_repair_limits(m, p, 6, 24)
}

pub(super) fn unwrap_with_repair_limits(
    m: &TriMesh,
    p: &UvParams,
    repair_rounds: usize,
    fallback_rounds: usize,
) -> Result<UvOut> {
    // FYM-UV7: `wrap.cap_default`: the wrap result is returned only when it has no more charts (islands) than the
    // default unwrap of the same model; otherwise (or when the wrap fails its guarantee) the default result is
    // returned and the wrap report says so
    if p.wrap.on && p.wrap.cap_default && !p.stack.symmetric {
        p.validate()?;
        let mut q = p.clone();
        q.wrap.on = false;
        // FYM-UV8b: the two arms are independent (no shared state; each is byte-identical at any thread count), so
        // they run side by side; a 1-thread pool runs them one after the other (the oracle, tests_uv8b.rs)
        let (w, d) = rayon::join(
            || unwrap_core(m, p, repair_rounds, fallback_rounds, ""),
            || unwrap_core(m, &q, repair_rounds, fallback_rounds, DEFAULT_ARM_PREFIX),
        );
        let tiny = |o: &UvOut| {
            let mut n = vec![0usize; o.report.charts];
            for &c in &o.chart_of_face {
                n[c as usize] += 1;
            }
            n.iter().filter(|&&k| k <= 2).count()
        };
        return match (w, d) {
            (Ok(mut w), Ok(d)) if w.report.charts <= d.report.charts => {
                if let Some(r) = w.report.wrap.as_mut() {
                    r.default_charts = d.report.charts;
                }
                Ok(w)
            }
            (Ok(w), Err(_)) => Ok(w),
            (w, Ok(mut d)) => {
                let mut r = w.ok().and_then(|w| w.report.wrap).unwrap_or_default();
                r.kept_default = true;
                r.default_charts = d.report.charts;
                r.wrapped_area_share = 0.0;
                r.tiny_merged = 0;
                r.tiny_islands = tiny(&d);
                d.report.wrap = Some(r);
                Ok(d)
            }
            (Err(e), Err(_)) => Err(e),
        };
    }
    unwrap_core(m, p, repair_rounds, fallback_rounds, "")
}

/// FYM-UV8b: a progress stage of one unwrap; `pre` is empty except for the default arm of `wrap.cap_default`, which runs
/// beside the wrap arm (`rayon::join`) and names its stages `uv.default:<stage>` so the two interleaved streams stay apart.
/// A prefixed name is never a plan stage, so it never moves `stage_index`: it is a sub-stage of the wrap arm's stage.
fn stage_as(pre: &str, name: &str) {
    if pre.is_empty() {
        crate::progress::stage(name);
    } else {
        crate::progress::stage(&format!("{pre}{name}"));
    }
}

/// Stage prefix of the default arm of `wrap.cap_default` (see [`stage_as`]).
pub(crate) const DEFAULT_ARM_PREFIX: &str = "uv.default:";

fn unwrap_core(m: &TriMesh, p: &UvParams, repair_rounds: usize, fallback_rounds: usize, pre: &str) -> Result<UvOut> {
    p.validate()?;
    let nf = m.n_faces();
    if nf == 0 {
        return Err(Error::Uv("mesh has no triangles".into()));
    }
    if m.triangles.iter().flatten().any(|&v| v as usize >= m.positions.len()) {
        return Err(Error::Uv("a face references a missing vertex".into()));
    }
    if m.positions.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error::Uv("positions contain NaN/inf".into()));
    }
    if p.stack.symmetric {
        return stack::unwrap_stacked(m, p);
    }
    let mut t = Topo::build(m);
    // FYM-UV7: wrap only: faces across singular edges joined pairwise
    let singular_pairs = if p.wrap.on && p.wrap.pair_singular { t.pair_singular() } else { 0 };
    let t = t;
    let mut rep = UvReport {
        faces: nf,
        texture_size: p.texture_size,
        margin_px: p.margin_px,
        degenerate_faces: count_degenerate_faces(&t.pos, &t.area),
        ..Default::default()
    };
    let mut secs = StageSeconds::default();
    let clock = std::time::Instant::now();
    // FYM-UV4: grid charts on quad inputs, then developable charts; the rest goes through the default pipeline
    let mut free = vec![true; nf];
    let mut special: Vec<Solved> = Vec::new();
    stage_as(pre, "uv.charts");
    if p.quad.on {
        stage_as(pre, "uv.charts.quadloops");
        let mut qr = quadloop::QuadReport::default();
        special.extend(quadloop::quad_charts(&t, p, &mut free, &mut qr));
        rep.quad = Some(qr);
    }
    if p.dev.on {
        stage_as(pre, "uv.charts.developable");
        let mut dr = dev::DevReport::default();
        special.extend(dev::dev_charts(&t, p, &mut free, &mut dr));
        rep.dev = Some(dr);
    }
    if p.wrap.on {
        stage_as(pre, "uv.charts.wrap");
        let vis = if p.wrap.visibility_weight > 0.0 {
            Some(crate::visibility::face_visibility(m, &crate::visibility::VisParams::default())?.score)
        } else {
            None
        };
        let mut wr = wrap::WrapReport { singular_pairs, ..Default::default() };
        special.extend(wrap::wrap_charts(&t, p, &mut free, vis.as_deref(), &mut wr));
        rep.wrap = Some(wr);
    }
    if p.quad.on || p.dev.on || p.wrap.on {
        stage_as(pre, "uv.charts.segment");
    }
    let mut segs = if free.iter().all(|&x| x) {
        charts::make_disks(&t, charts::segment(&t, &p.seg))
    } else if free.iter().any(|&x| x) {
        // the default segmentation, restricted to the faces left: connected parts, made disks
        let mut local = vec![NONE; nf];
        let mut parts = Vec::new();
        for c in charts::segment(&t, &p.seg) {
            let rest: Vec<u32> = c.into_iter().filter(|&f| free[f as usize]).collect();
            if !rest.is_empty() {
                parts.extend(charts::components(&t, &rest, &mut local));
            }
        }
        charts::make_disks(&t, parts)
    } else {
        Vec::new()
    };
    let n_reg = segs.len() as u32;
    if p.border.reroute && p.border.on_segments {
        crate::progress::working();
        stage_as(pre, "uv.borders");
        // FYM-UV4 charts take part as fixed neighbours only (never re-routed)
        segs.extend(special.iter().map(|s| s.cm.faces.clone()));
        rep.reroutes += borders::straighten(&t, &mut segs, &p.border, p.seg.seam_deg, &mut (), &|_, a, _, b, _| (a < n_reg && b < n_reg).then_some(()), &mut |_, _, _, _| {});
        segs.truncate(n_reg as usize);
        segs.retain(|c| !c.is_empty());
    }
    secs.segment = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    rep.charts_segmented = segs.len() + special.len();
    stage_as(pre, "uv.param");
    let mut splits = 0;
    let mut solved = solve_all(&t, segs, p, &mut splits);
    rep.splits = splits;
    if !special.is_empty() {
        solved.extend(special);
        solved.sort_by_key(|s| s.cm.faces[0]);
    }
    secs.solve = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let mut merges = 0;
    let mut slots: Vec<Option<Solved>> = solved.into_iter().map(Some).collect();
    if p.merge_passes > 0 {
        slots = merge(&t, slots, p, p.merge_passes, p.merge_stretch.min(p.max_stretch), 0.08, 0.7, 0, &mut merges);
        let live = slots.iter().filter(|s| s.is_some()).count();
        if p.max_charts > 0 && live > p.max_charts {
            let compact: Vec<Option<Solved>> = slots.into_iter().flatten().map(Some).collect();
            slots = merge(&t, compact, p, p.merge_passes.max(64), p.max_stretch, 0.0, 0.0, p.max_charts, &mut merges);
        }
    }
    rep.merges = merges;
    let mut sol: Vec<Solved> = slots.into_iter().flatten().collect();
    sol.sort_by_key(|s| s.cm.faces[0]);
    if p.border.reroute && p.border.on_final {
        crate::progress::working();
        stage_as(pre, "uv.borders.final");
        // second straightening pass on the final charts (split borders are Voronoi staircases); a re-route is
        // kept only when both charts re-flatten validly within the stretch bound
        let mut fl: Vec<Vec<u32>> = sol.iter().map(|s| s.cm.faces.clone()).collect();
        let mut slots2: Vec<Option<Solved>> = sol.into_iter().map(Some).collect();
        let accept = |slots2: &Vec<Option<Solved>>, a: u32, fa: &[u32], b: u32, fb: &[u32]| -> Option<(Solved, Solved)> {
            if slots2[a as usize].as_ref().is_some_and(|s| s.frozen) || slots2[b as usize].as_ref().is_some_and(|s| s.frozen) {
                #[cfg(test)]
                shadow_uv9m::note_frozen(); // FYM-UV9mf
                return None;
            }
            // the pair's stretch may not grow (area-weighted L2, and the worst triangle)
            let l2sq = |x: &Solved| x.l2 * x.l2 * x.cm.total_area();
            let (oa, ob) = (slots2[a as usize].as_ref().expect("live"), slots2[b as usize].as_ref().expect("live"));
            let (old_l2, old_inf, old_area) = (l2sq(oa) + l2sq(ob), oa.linf.max(ob.linf), oa.cm.total_area() + ob.cm.total_area());
            let passes = |pair: (Option<Solved>, Option<Solved>)| -> Option<(Solved, Solved)> {
                match pair {
                    (Some(sa), Some(sb))
                        if (l2sq(&sa) + l2sq(&sb)) <= old_l2 * (1.0 + 1e-9) + 1e-300 * old_area && sa.linf.max(sb.linf) <= old_inf * (1.0 + 1e-9) =>
                    {
                        Some((sa, sb))
                    }
                    _ => None,
                }
            };
            if p.border.final_band {
                // FYM-UV8b: the band re-flatten decides first (cheap); its maps are kept, or (final_band_resolve) the
                // pair is re-solved in full and must pass the same test again
                let band = passes(rayon::join(|| band_resolve(&t, oa, fa, p), || band_resolve(&t, ob, fb, p)))?;
                if !p.border.final_band_resolve {
                    return Some(band);
                }
            }
            #[cfg(test)]
            shadow_uv9m::add_solves(2); // FYM-UV9m: the two solve_chart calls below
            passes(rayon::join(|| solve_chart(&t, fa, p, p.max_stretch), || solve_chart(&t, fb, p, p.max_stretch)))
        };
        #[cfg(test)]
        shadow_uv9m::label_final(p.wrap.on, pre); // FYM-UV9m: the only labelled (observed) call
        rep.reroutes += borders::straighten(&t, &mut fl, &p.border, p.seg.seam_deg, &mut slots2, &accept, &mut |slots2, a, b, (sa, sb)| {
            slots2[a as usize] = Some(sa);
            slots2[b as usize] = Some(sb);
        });
        sol = slots2.into_iter().flatten().collect();
        sol.sort_by_key(|s| s.cm.faces[0]);
    }
    if p.wrap.on {
        // FYM-UV7: islands of <= wrap.tiny_faces triangles join a neighbour within the stretch bound
        let n = wrap::absorb_tiny(&t, p, &mut sol);
        sol.sort_by_key(|s| s.cm.faces[0]);
        if let Some(w) = rep.wrap.as_mut() {
            w.tiny_merged = n;
        }
    }
    secs.merge = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let size = p.texture_size as usize;
    let margin = p.margin_px as usize;
    let mut local = vec![NONE; nf];
    stage_as(pre, "uv.pack");
    let mut pack_p = p.pack.clone();
    if p.orient.upright {
        pack_p.rotations = 1;
    }
    let up = crate::math::normalize(p.orient.up);
    // FYM-UV5 + FYM-UV5v: the split-and-re-pack repair (rounds 0..repair_rounds) can chase: every re-pack moves and
    // re-scales every chart, so the f32 snap of a sliver / zero-area triangle elsewhere can flip. Only AFTER the
    // `repair_rounds` normal splits fail (or earlier when only single triangles offend) does the guarantee fallback
    // extract offending faces as single triangles laid out with edge 0-1 on the U axis and packed without rotation:
    // their written area is >= 0 for any placement (monotone per-axis map + snap), so every fallback round takes >= 1
    // face out of a multi-face chart (whole failing charts after FALLBACK_WHOLE fallback rounds). Evaluating
    // `0..=repair_rounds + fallback_rounds` ensures every allowed repair and fallback round is packed and checked.
    const FALLBACK_WHOLE: usize = 8;
    let mut in_fallback = false;
    let mut fb_rounds = 0usize;
    for round in 0..=repair_rounds + fallback_rounds {
        if round > 0 {
            crate::progress::working();
            stage_as(pre, &format!("uv.pack.{round}"));
        }
        let axis_singles = in_fallback;
        // orient + pack
        let mut turned = 0usize;
        let pcs: Vec<pack::PackChart> = sol
            .iter()
            .map(|s| {
                let flat = s.cm.area3.iter().all(|&a| a <= 0.0);
                let (c, sn) = if flat || s.axis || (axis_singles && s.cm.faces.len() == 1) { (1.0, 0.0) } else { pack::min_area_rotation(&s.uv) };
                let mut r: Vec<P2> = s.uv.iter().map(|q| [c * q[0] - sn * q[1], sn * q[0] + c * q[1]]).collect();
                if p.orient.upright {
                    let k = upright_turns(&t, s, &r, up);
                    turned += (k != 0) as usize;
                    for _ in 0..k {
                        r.iter_mut().for_each(|q| *q = [-q[1], q[0]]);
                    }
                }
                let x0 = r.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min);
                let y0 = r.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min);
                let r: Vec<P2> = r.iter().map(|q| [q[0] - x0, q[1] - y0]).collect();
                let ext = [r.iter().map(|q| q[0]).fold(0.0, f64::max), r.iter().map(|q| q[1]).fold(0.0, f64::max)];
                pack::PackChart { tris: s.cm.tris.iter().map(|tr| tr.map(|v| r[v as usize])).collect(), ext }
            })
            .collect();
        let packed = pack::pack(&pcs, size, margin, &pack_p).ok_or_else(|| Error::Uv(format!("charts do not fit a {size} px atlas with a {margin} px margin")))?;
        rep.pack_tries += packed.tries;
        let mut uv = vec![[0.0f32; 2]; 3 * nf];
        let mut chart_of_face = vec![0u32; nf];
        let mut tri_chart: Vec<u32> = vec![0; nf];
        for (ci, (s, pc)) in sol.iter().zip(&pcs).enumerate() {
            for (k, &f) in s.cm.faces.iter().enumerate() {
                chart_of_face[f as usize] = ci as u32;
                tri_chart[f as usize] = ci as u32;
                for c in 0..3 {
                    let q = pack::to_atlas(pc, pc.tris[k][c], &packed.places[ci], packed.scale, margin, size);
                    uv[3 * f as usize + c] = [snap(q[0]), snap(q[1])];
                }
            }
        }
        // guarantees on the written values
        let tris: Vec<[P2; 3]> = (0..nf).map(|f| std::array::from_fn(|c| [uv[3 * f + c][0] as f64, uv[3 * f + c][1] as f64])).collect();
        // FYM-UV5: exact (the values are on the 2^-24 grid, so the signed area is computed without rounding): a
        // zero-area 3D triangle whose snapped UV area is a few 2^-48 below zero is flipped, as an exact checker sees it
        let fl = check::flipped(&tris, 0.0);
        // FYM-UV5 + FYM-UV5v: exact 6-edge SAT on the grid (any interior overlap of non-zero-UV-area triangles counts)
        let ov = check::overlaps_exact_grid(&tris);
        let oob: Vec<usize> = (0..nf).filter(|&f| tris[f].iter().any(|q| !(0.0..=1.0).contains(&q[0]) || !(0.0..=1.0).contains(&q[1]))).collect();
        if fl.is_empty() && ov.is_empty() && oob.is_empty() {
            (rep.flipped, rep.overlapping, rep.out_of_bounds) = (0, 0, 0);
            rep.repair_rounds = round;
            rep.charts = sol.len();
            rep.single_tri_charts = sol.iter().filter(|s| s.cm.faces.len() == 1).count();
            rep.lscm_charts = sol.iter().filter(|s| s.method == 1).count();
            rep.tutte_charts = sol.iter().filter(|s| s.method == 2).count();
            let a3: f64 = sol.iter().map(|s| s.cm.total_area()).sum();
            rep.stretch_l2 = if a3 > 0.0 { (sol.iter().map(|s| s.l2 * s.l2 * s.cm.total_area()).sum::<f64>() / a3).sqrt() } else { 1.0 };
            rep.stretch_linf = sol.iter().map(|s| s.linf).fold(1.0, f64::max);
            rep.utilisation = tris.iter().map(|t| check::signed(t).abs()).sum::<f64>();
            rep.texels_per_unit = packed.scale;
            rep.max_charts_missed = p.max_charts > 0 && sol.len() > p.max_charts;
            if p.orient.upright {
                rep.upright_turned = Some(turned);
            }
            rep.guarantee_fallback_rounds = fb_rounds;
            if let Some(w) = rep.wrap.as_mut() {
                // FYM-UV7: measured on the written atlas's charts (a repair split leaves the wrap charts). Both sums
                // run over the faces in face order (one left fold each), so a fully wrapped model reports exactly 1.0
                // (summing chart by chart rounded to 1 + 1 ulp on quadwild300-impeller: FYM-UV7v)
                let frozen: Vec<bool> = sol.iter().map(|s| s.frozen).collect();
                let mut wa = 0.0f64;
                for (f, &c) in chart_of_face.iter().enumerate() {
                    if frozen[c as usize] {
                        wa += t.area[f];
                    }
                }
                w.wrapped_area_share = wrap::area_share(wa, t.area.iter().sum());
                w.tiny_islands = sol.iter().filter(|s| s.cm.faces.len() <= 2).count();
            }
            secs.pack = clock.elapsed().as_secs_f64();
            return Ok(UvOut { uv, chart_of_face, report: rep, seconds: secs });
        }
        rep.flipped = fl.len();
        rep.overlapping = ov.len();
        rep.out_of_bounds = oob.len();
        if round == repair_rounds + fallback_rounds {
            break;
        }
        rep.flipped_repaired += fl.len();
        rep.overlapping_repaired += ov.len();
        rep.out_of_bounds_repaired += oob.len();
        // repair: split every offending chart (single triangles are already final; their slivers are laid flat)
        let mut bad: Vec<u32> = fl.iter().chain(&ov).chain(&oob).map(|&f| tri_chart[f]).collect();
        bad.sort_unstable();
        bad.dedup();
        if !in_fallback && round < repair_rounds {
            let mut keep = Vec::with_capacity(sol.len());
            let mut redo: Vec<Vec<u32>> = Vec::new();
            let mut any_split = false;
            for (ci, s) in sol.into_iter().enumerate() {
                if bad.binary_search(&(ci as u32)).is_ok() && s.cm.faces.len() > 1 {
                    let (a, b) = charts::split2(&t, &s.cm.faces, &mut local);
                    redo.extend(charts::make_disks(&t, vec![a, b].into_iter().map(|mut x| {
                        x.sort_unstable();
                        x
                    }).collect()));
                    any_split = true;
                } else {
                    keep.push(s);
                }
            }
            if any_split {
                rep.splits += 1;
                let mut extra = 0;
                crate::progress::working();
                stage_as(pre, &format!("uv.repair.{}", round + 1));
                keep.extend(solve_all(&t, redo, p, &mut extra));
                rep.splits += extra;
                keep.sort_by_key(|s| s.cm.faces[0]);
                sol = keep;
                continue;
            }
            // Only single triangles offend before repair_rounds: enter fallback immediately if fallback_rounds > 0
            sol = keep;
            if fallback_rounds == 0 {
                break;
            }
            in_fallback = true;
        } else {
            if fallback_rounds == 0 {
                break;
            }
            in_fallback = true;
        }
        // FYM-UV5 fallback: offending faces out of their charts as single triangles (whole charts after
        // FALLBACK_WHOLE fallback rounds); the rest of such a chart is re-solved as its connected disks
        let mut off = vec![false; nf];
        for &f in fl.iter().chain(&ov).chain(&oob) {
            off[f] = true;
        }
        let whole = fb_rounds >= FALLBACK_WHOLE;
        let mut keep = Vec::with_capacity(sol.len());
        let mut redo: Vec<Vec<u32>> = Vec::new();
        for (ci, s) in sol.into_iter().enumerate() {
            // a single triangle of the developable / quad stages (method != 0) is laid out again by `single`
            if bad.binary_search(&(ci as u32)).is_ok() && (s.cm.faces.len() > 1 || s.method != 0) {
                let (out, rest): (Vec<u32>, Vec<u32>) = s.cm.faces.iter().partition(|&&f| whole || off[f as usize]);
                rep.guarantee_fallback_faces += out.len();
                redo.extend(out.into_iter().map(|f| vec![f]));
                if !rest.is_empty() {
                    redo.extend(charts::make_disks(&t, charts::components(&t, &rest, &mut local)));
                }
            } else {
                keep.push(s);
            }
        }
        fb_rounds += 1;
        if redo.is_empty() {
            if axis_singles {
                // every offending face was already packed as an axis-aligned single triangle: cannot happen
                break;
            }
            sol = keep;
            continue;
        }
        crate::progress::working();
        stage_as(pre, &format!("uv.repair.{}", round + 1));
        let mut extra = 0;
        keep.extend(solve_all(&t, redo, p, &mut extra));
        rep.splits += extra;
        keep.sort_by_key(|s| s.cm.faces[0]);
        sol = keep;
    }
    Err(Error::Uv(format!(
        "guarantee failed after repair rounds: {} flipped, {} overlapping, {} out of [0,1]",
        rep.flipped, rep.overlapping, rep.out_of_bounds
    )))
}

/// Where the new UVs go and in which V convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VConvention {
    /// V up, origin bottom-left (OBJ `vt`, OpenGL)
    Up,
    /// V down, origin top-left (glTF `TEXCOORD_n`): v' = 1 - v
    Gltf,
}

impl VConvention {
    /// The convention of the writer for an output path (`.glb` / `.gltf`: glTF; anything else: V up).
    pub fn for_path(p: &std::path::Path) -> VConvention {
        match p.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
            Some("glb") | Some("gltf") => VConvention::Gltf,
            _ => VConvention::Up,
        }
    }
}

/// Puts `uv` (V up, as [`unwrap`] returns it) into UV set `set` of `w` (0 = `uv0` / TEXCOORD_0, 1..=3 =
/// `uv_extra[set-1]`); every other set, the normals, colours and materials stay as they are. A set above 0 needs
/// every lower set present (glTF sets are contiguous).
pub fn write_set(w: &mut crate::attrs::WedgeAttrs, uv: &[[f32; 2]], set: usize, conv: VConvention) -> Result<()> {
    let n = uv.len();
    let conv_uv: Vec<[f32; 2]> = match conv {
        VConvention::Up => uv.to_vec(),
        VConvention::Gltf => uv.iter().map(|q| [q[0], 1.0 - q[1]]).collect(),
    };
    match set {
        0 => w.uv0 = conv_uv,
        s if s <= crate::attrs::MAX_EXTRA_UV_SETS => {
            if w.uv0.len() != n {
                return Err(Error::Invalid(format!("uv: set {s} needs UV set 0 in the input (glTF UV sets are contiguous); use set 0")));
            }
            for i in 0..s - 1 {
                if w.uv_extra.get(i).is_none_or(|t| t.len() != n) {
                    return Err(Error::Invalid(format!("uv: set {s} needs UV set {} in the input (glTF UV sets are contiguous)", i + 1)));
                }
            }
            if w.uv_extra.len() < s {
                w.uv_extra.resize(s, Vec::new());
            }
            w.uv_extra[s - 1] = conv_uv;
        }
        s => return Err(Error::Invalid(format!("uv: set {s} outside 0..={}", crate::attrs::MAX_EXTRA_UV_SETS))),
    }
    Ok(())
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_uv2;
#[cfg(test)]
mod tests_uv4;
#[cfg(test)]
mod tests_uv5;
#[cfg(test)]
mod tests_uv6;
#[cfg(test)]
mod tests_uv7;
#[cfg(test)]
mod tests_uv7v;
#[cfg(test)]
mod tests_uv8;
#[cfg(test)]
mod tests_uv8b;
#[cfg(test)]
mod tests_uv9rot;
#[cfg(test)]
mod tests_int313;
#[cfg(test)]
mod shadow_uv9m; // FYM-UV9m (test-only shadow counter; disposable)
#[cfg(test)]
mod tests_uv9m; // FYM-UV9m
