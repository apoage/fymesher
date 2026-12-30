//! FYM-DG2: LAYERS - tell a generated DOUBLE SHELL (a second layer that follows the first at a near-constant small
//! gap) from a deliberate INNER PART (a closed part inside another whose shape is not an offset of it) and from a
//! CAVITY (an inward-facing closed shell inside a body), from geometry only.
//!
//! Measure: for (a deterministic stride sample of) every face, one ray along +normal and one along -normal from the
//! face centroid; the first face hit that shares no vertex with the source face gives the GAP to the next layer on
//! that side and the normal relation (|dot| >= [`ALIGN_COS`] = parallel / anti-parallel). This is the single central
//! ray of the shape-diameter function (Shapira, Shamir, Cohen-Or 2008, "Consistent mesh partitioning and
//! skeletonisation using the shape diameter function", The Visual Computer 24(4):249-259, doi 10.1007/s00371-007-0197-5;
//! verified 2026-12-15): a cone of rays along the inward
//! normal, the ray length = local thickness), taken on both sides so the layer in front of a face is seen as well as
//! the one behind it. Samples are aggregated per component pair (area-weighted): the gap distribution's mean and
//! coefficient of variation (an offset surface has a near-constant gap; this offset criterion is FYM-DG2's own, no
//! published test is claimed), coverage (the share of each side's area that sees the
//! other as its next layer), area ratio (an offset at a small gap has nearly the same area) and nesting (bbox
//! containment of the smaller closed component; inside-ness of the part and the sign of its enclosed volume).
//! Single components are measured as a SELF pair: the share of their area whose nearer next layer (one sample per
//! face) is the same component within the thin-gap bound, normals aligned within 45 degrees (a sheet folded back onto itself / a back-to-back skin).
//!
//! Verdict per pair, in this order (constants below, round numbers; the FYM-DG2 hand-back says which were chosen on
//! the tune half of its pre-registered set and gives the margins on the held-out half):
//! - `offset_shell`: coverage of the smaller side >= [`OFFSET_MIN_COVERAGE`], share aligned within 45 degrees >=
//!   [`OFFSET_MIN_ALIGNED`], robust gap spread (p90 - p10) / p50 <= [`OFFSET_MAX_SPREAD`], median gap <=
//!   [`OFFSET_MAX_REL_GAP`] x the larger side's bbox diagonal, area ratio >= [`OFFSET_MIN_AREA_RATIO`] (self pairs:
//!   coverage of the component's own area >= [`SELF_MIN_COVERAGE`] and the spread bound).
//! - `cavity`: the smaller side is closed, its bbox lies inside the larger's, and its enclosed volume is negative
//!   (inward-facing shell) while the larger's is positive.
//! - `inner_part`: the smaller side is closed, its bbox lies inside the larger's, positive volume.
//! - `unclear`: everything else that is listed (side-by-side parts, partial overlaps).
//!
//! Known limit (stated, not hidden): a deliberately modelled THIN closed wall (a sheet with thickness below
//! OFFSET_MAX_REL_GAP x diag) has the same geometry as a back-to-back doubled skin and is reported `offset_shell`;
//! the rows carry `gap_per_edge` (gap / mean edge length) as evidence for the reader.

use crate::bvh::Bvh;
use crate::math::*;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// At most this many faces are cast (stride sample over face ids; all faces below it).
pub const LAYER_SAMPLES_MAX: usize = 2_000_000;
/// Ray reach, relative to the mesh bbox diagonal.
pub const LAYER_REACH_REL: f64 = 1.0;
/// |dot| of the two normals at or above which the layers are reported aligned (`aligned_share`, `parallel_share`).
pub const ALIGN_COS: f64 = 0.9;
/// |dot| at or above which a sample counts as aligned for the VERDICT (45 degrees: generated surfaces are noisy;
/// `aligned_share_45`).
pub const LOOSE_COS: f64 = 0.7;
/// Offset shell: the smaller side sees the other as its next layer over at least this share of its area.
pub const OFFSET_MIN_COVERAGE: f64 = 0.8;
/// Offset shell: at least this share of the pair's samples are aligned within 45 degrees.
pub const OFFSET_MIN_ALIGNED: f64 = 0.7;
/// Offset shell: robust gap spread (p90 - p10) / p50 at most this (narrow gap distribution; quantiles from a
/// quarter-octave histogram of the gap). The mean-based `gap_cv` is reported too but not used (one stray far hit
/// dominates it).
pub const OFFSET_MAX_SPREAD: f64 = 1.5;
/// Gap histogram: quarter-octave bins of gap / diag from 2^-24 to 1.
const HBINS: usize = 96;
/// Offset shell / thin self layer: gap mean at most this share of the (larger) component's bbox diagonal.
pub const OFFSET_MAX_REL_GAP: f64 = 0.02;
/// Offset shell: smaller area / larger area at least this.
pub const OFFSET_MIN_AREA_RATIO: f64 = 0.5;
/// Self pair: at least this share of the component's area is a thin aligned layer of itself.
pub const SELF_MIN_COVERAGE: f64 = 0.5;
/// A pair is listed when its covered area is at least this share of the total area (nested pairs always).
pub const PAIR_MIN_AREA_SHARE: f64 = 1e-4;

/// Per-component facts the layer pass needs (from the components stage).
pub struct CompFacts<'a> {
    pub label: &'a [u32],
    pub area: &'a [f64],
    pub volume: &'a [f64],
    pub sign: &'a [&'static str],
    pub closed: &'a [bool],
    pub lo: &'a [V3],
    pub hi: &'a [V3],
    pub debris: &'a [bool],
}

#[derive(Clone, Default, Debug)]
struct Acc {
    w: f64,
    wt: f64,
    wt2: f64,
    aligned: f64,
    loose: f64,
    parallel: f64,
    edge: f64,
    hist: Vec<f64>,
}

fn hbin(rel: f64) -> usize {
    if rel <= 0.0 {
        return 0;
    }
    let b = ((rel.log2() + 24.0) * 4.0).floor();
    if b.is_nan() || b < 0.0 {
        0
    } else {
        (b as usize).min(HBINS - 1)
    }
}

impl Acc {
    fn add(&mut self, o: &Acc) {
        self.w += o.w;
        self.wt += o.wt;
        self.wt2 += o.wt2;
        self.aligned += o.aligned;
        self.loose += o.loose;
        self.parallel += o.parallel;
        self.edge += o.edge;
        if !o.hist.is_empty() {
            if self.hist.is_empty() {
                self.hist = vec![0.0; HBINS];
            }
            for (a, b) in self.hist.iter_mut().zip(&o.hist) {
                *a += b;
            }
        }
    }
    fn sample(&mut self, w: f64, gap: f64, dt: f64, edge: f64, diag: f64) {
        self.w += w;
        self.wt += w * gap;
        self.wt2 += w * gap * gap;
        if dt.abs() >= ALIGN_COS {
            self.aligned += w;
        }
        if dt.abs() >= LOOSE_COS {
            self.loose += w;
        }
        if dt >= ALIGN_COS {
            self.parallel += w;
        }
        self.edge += w * edge;
        if self.hist.is_empty() {
            self.hist = vec![0.0; HBINS];
        }
        self.hist[hbin(gap / diag)] += w;
    }
    /// Gap quantile q (bin centre, geometric), in mesh units.
    fn quantile(&self, q: f64, diag: f64) -> f64 {
        let tot: f64 = self.hist.iter().sum();
        if tot <= 0.0 {
            return 0.0;
        }
        let mut c = 0.0;
        for (i, h) in self.hist.iter().enumerate() {
            c += h;
            if c >= q * tot {
                return if i == 0 { 0.0 } else { diag * 2f64.powf((i as f64 + 0.5) / 4.0 - 24.0) };
            }
        }
        diag
    }
}

/// FYM-GM3: the two rays of one face (along +normal, then -normal, from the centroid): the first face hit that shares
/// no vertex with the source face, as (prim, gap >= 0, dot of the unit normals). Shared by [`layers`] and the
/// `skin.self_shell` step (which needs the per-face answer, not the per-pair aggregate). `None` for a zero-area or
/// non-finite face.
pub(crate) struct FaceHits {
    pub area: f64,
    pub hits: [Option<SideHit>; 2],
}

/// One side's first hit (see [`FaceHits`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SideHit {
    pub prim: u32,
    pub gap: f64,
    pub dt: f64,
}

pub(crate) fn face_side_hits(bvh: &Bvh, f: usize, reach: f64, diag: f64) -> Option<FaceHits> {
    let (pos, tris) = (bvh.positions(), bvh.tris());
    let t = tris[f];
    let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
    let nr = tri_normal_raw(a, b, c);
    let area = 0.5 * norm(nr);
    if area <= 0.0 || !area.is_finite() {
        return None;
    }
    let n = normalize(nr);
    let o = scale(add(add(a, b), c), 1.0 / 3.0);
    let accept = |j: u32| j as usize != f && !tris[j as usize].iter().any(|v| t.contains(v));
    let tmin = -1e-12 * diag;
    let mut hits: [Option<SideHit>; 2] = [None, None];
    for (k, d) in [n, scale(n, -1.0)].into_iter().enumerate() {
        let Some(h) = bvh.first_hit_filter(o, d, tmin, reach, &accept) else { continue };
        let tj = tris[h.prim as usize];
        let nj = normalize(tri_normal_raw(pos[tj[0] as usize], pos[tj[1] as usize], pos[tj[2] as usize]));
        hits[k] = Some(SideHit { prim: h.prim, gap: h.t.max(0.0), dt: dot(n, nj) });
    }
    Some(FaceHits { area, hits })
}

/// The layers measure's THIN SELF LAYER test of one hit on the same component: within
/// [`OFFSET_MAX_REL_GAP`] x the component's bbox diagonal and aligned within 45 degrees ([`LOOSE_COS`]).
pub(crate) fn thin_self(gap: f64, dt: f64, comp_diag: f64) -> bool {
    gap <= OFFSET_MAX_REL_GAP * comp_diag && dt.abs() >= LOOSE_COS
}

type ChunkAcc = (BTreeMap<(u32, u32), Acc>, Vec<f64>);

/// Result of the layer pass: the JSON section, the route signals and the per-component offset flag.
pub struct Layers {
    pub json: Value,
    pub signals: Value,
    /// FYM-DG3: per component, whether a row lists it as the smaller side of an `inner_part` pair and it is not
    /// debris-sized (the components `route_signals.inner_parts` counts). `clean`'s `keep_inner_parts` reads this.
    pub inner_part: Vec<bool>,
    /// FYM-DG3: the double-shell area share from PAIR rows only (two components, one an offset of the other); the
    /// self rows (one component whose two sides are a thin wall / a sheet folded back) are left out.
    pub pair_double_shell_area_share: f64,
}

fn r6(x: f64) -> f64 {
    super::r6(x)
}

/// The layer pass over the BVH of the welded mesh. `total_area` = mesh area; `diag` = mesh bbox diagonal.
pub fn layers(bvh: &Bvh, cf: &CompFacts, diag: f64, total_area: f64, max_list: usize) -> Layers {
    let (pos, tris) = (bvh.positions(), bvh.tris());
    let nf = tris.len();
    let nc = cf.area.len();
    let stride = nf.div_ceil(LAYER_SAMPLES_MAX).max(1);
    let reach = LAYER_REACH_REL * diag;
    let comp_diag: Vec<f64> = (0..nc).map(|c| if cf.lo[c][0].is_finite() { dist(cf.lo[c], cf.hi[c]) } else { 0.0 }).collect();
    // fixed chunks, merged in order: the float sums do not depend on the thread count
    const CHUNK: usize = 1 << 14;
    let samples: Vec<usize> = (0..nf).step_by(stride).collect();
    let chunks: Vec<ChunkAcc> = samples
        .par_chunks(CHUNK)
        .map(|ch| {
            let mut m: BTreeMap<(u32, u32), Acc> = BTreeMap::new();
            let mut sampled: Vec<(u32, f64)> = Vec::new();
            for &f in ch {
                let Some(fh) = face_side_hits(bvh, f, reach, diag) else { continue };
                let t = tris[f];
                let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                let w = fh.area * stride as f64;
                let edge = (dist(a, b) + dist(b, c) + dist(c, a)) / 3.0;
                let cf_ = cf.label[f];
                sampled.push((cf_, w));
                // a self layer counts only when thin and aligned (else it is the solid's own far side), and only the
                // nearer of the two sides (one self sample per face)
                let mut self_hit: Option<(f64, f64)> = None;
                for h in fh.hits.iter().flatten() {
                    let cj = cf.label[h.prim as usize];
                    let (gap, dt) = (h.gap, h.dt);
                    if cj == cf_ {
                        if thin_self(gap, dt, comp_diag[cf_ as usize]) && self_hit.is_none_or(|s| gap < s.0) {
                            self_hit = Some((gap, dt));
                        }
                        continue;
                    }
                    m.entry((cf_, cj)).or_default().sample(w, gap, dt, edge, diag);
                }
                if let Some((gap, dt)) = self_hit {
                    m.entry((cf_, cf_)).or_default().sample(w, gap, dt, edge, diag);
                }
            }
            let mut sa = vec![0.0; nc];
            for (c, w) in sampled {
                sa[c as usize] += w;
            }
            (m, sa)
        })
        .collect();
    let mut acc: BTreeMap<(u32, u32), Acc> = BTreeMap::new();
    let mut sampled_area = vec![0.0f64; nc];
    for (m, sa) in chunks {
        for (k, v) in m {
            acc.entry(k).or_default().add(&v);
        }
        for (c, w) in sa.into_iter().enumerate() {
            sampled_area[c] += w;
        }
    }
    // unordered pairs {a, b} (a = larger area); self pairs (a, a)
    let mut pairs: BTreeMap<(u32, u32), (Acc, Acc)> = BTreeMap::new(); // (a->b, b->a)
    for (&(i, j), v) in &acc {
        let (a, b, fwd) = if i == j {
            (i, i, true)
        } else if (cf.area[i as usize], std::cmp::Reverse(i)) >= (cf.area[j as usize], std::cmp::Reverse(j)) {
            (i, j, true)
        } else {
            (j, i, false)
        };
        let e = pairs.entry((a, b)).or_default();
        if fwd {
            e.0.add(v);
        } else {
            e.1.add(v);
        }
    }
    let inside = |s: usize, l: usize| {
        let tol = 1e-6 * diag;
        (0..3).all(|k| cf.lo[s][k] >= cf.lo[l][k] - tol && cf.hi[s][k] <= cf.hi[l][k] + tol)
    };
    let mut rows: Vec<(f64, Value)> = Vec::new();
    let (mut n_off, mut n_inner, mut n_inner_small, mut n_cav, mut n_unclear) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut off_area = vec![0.0f64; nc];
    let mut off_area_pair = vec![0.0f64; nc];
    let mut inner_part = vec![false; nc];
    for (&(a, b), (ab, ba)) in &pairs {
        let (ai, bi) = (a as usize, b as usize);
        let mut all = ab.clone();
        all.add(ba);
        if all.w <= 0.0 {
            continue;
        }
        let mean = all.wt / all.w;
        let var = (all.wt2 / all.w - mean * mean).max(0.0);
        let cv = if mean > 0.0 { var.sqrt() / mean } else if var > 0.0 { f64::INFINITY } else { 0.0 };
        let aligned = all.aligned / all.w;
        let loose = all.loose / all.w;
        let (p10, p50, p90) = (all.quantile(0.1, diag), all.quantile(0.5, diag), all.quantile(0.9, diag));
        let spread = if p50 > 0.0 { (p90 - p10) / p50 } else if p90 > 0.0 { f64::INFINITY } else { 0.0 };
        let parallel = all.parallel / all.w;
        let edge = all.edge / all.w;
        let gap_per_edge = if edge > 0.0 { mean / edge } else { 0.0 };
        let cov = |w: f64, c: usize| if sampled_area[c] > 0.0 { (w / sampled_area[c]).min(1.0) } else { 0.0 };
        let (verdict, row) = if a == b {
            let coverage = cov(ab.w, ai);
            let off = coverage >= SELF_MIN_COVERAGE && spread <= OFFSET_MAX_SPREAD;
            if off {
                off_area[ai] = off_area[ai].max(coverage * cf.area[ai]);
            } else if all.w < PAIR_MIN_AREA_SHARE * total_area {
                continue;
            }
            let v = if off { "offset_shell" } else { "unclear" };
            (v, json!({"a": a, "b": b, "kind": "self", "nested_verdict": "unclear", "coverage_a": r6(coverage), "coverage_b": r6(coverage),
                "area_ratio": 1.0, "nested": false, "volume_share": Value::Null}))
        } else {
            let cov_a = cov(ab.w, ai);
            let cov_b = cov(ba.w, bi);
            let ratio = if cf.area[ai] > 0.0 { cf.area[bi] / cf.area[ai] } else { 0.0 };
            let nested = cf.closed[bi] && inside(bi, ai);
            let vol_share = if cf.volume[ai].abs() > 0.0 { cf.volume[bi].abs() / cf.volume[ai].abs() } else { f64::INFINITY };
            let offset = cov_b >= OFFSET_MIN_COVERAGE
                && loose >= OFFSET_MIN_ALIGNED
                && spread <= OFFSET_MAX_SPREAD
                && p50 <= OFFSET_MAX_REL_GAP * comp_diag[ai]
                && ratio >= OFFSET_MIN_AREA_RATIO;
            let nested_v = if nested && cf.sign[bi] == "-" && cf.sign[ai] != "-" {
                "cavity"
            } else if nested && cf.sign[bi] == "+" {
                "inner_part"
            } else {
                "unclear"
            };
            let v = if offset { "offset_shell" } else { nested_v };
            if v == "offset_shell" {
                off_area[ai] = off_area[ai].max(cov_a * cf.area[ai]);
                off_area[bi] = off_area[bi].max(cov_b * cf.area[bi]);
                off_area_pair[ai] = off_area_pair[ai].max(cov_a * cf.area[ai]);
                off_area_pair[bi] = off_area_pair[bi].max(cov_b * cf.area[bi]);
            } else if !nested && all.w < PAIR_MIN_AREA_SHARE * total_area {
                continue;
            }
            (v, json!({"a": a, "b": b, "kind": "pair", "coverage_a": r6(cov_a), "coverage_b": r6(cov_b), "nested_verdict": nested_v,
                "area_ratio": r6(ratio), "nested": nested,
                "volume_share": if vol_share.is_finite() { json!(r6(vol_share)) } else { Value::Null }}))
        };
        let small = a != b && cf.debris[bi];
        match verdict {
            "offset_shell" => n_off += 1,
            "cavity" => n_cav += 1,
            "inner_part" if small => n_inner_small += 1,
            "inner_part" => {
                n_inner += 1;
                inner_part[bi] = true;
            }
            _ => n_unclear += 1,
        }
        let mut row = row;
        let o = row.as_object_mut().expect("object");
        o.insert("gap_mean".into(), json!(r6(mean)));
        o.insert("gap_rel".into(), json!(r6(if comp_diag[ai] > 0.0 { mean / comp_diag[ai] } else { 0.0 })));
        o.insert("gap_cv".into(), if cv.is_finite() { json!(r6(cv)) } else { Value::Null });
        o.insert("gap_p10".into(), json!(r6(p10)));
        o.insert("gap_p50".into(), json!(r6(p50)));
        o.insert("gap_p90".into(), json!(r6(p90)));
        o.insert("gap_spread".into(), if spread.is_finite() { json!(r6(spread)) } else { Value::Null });
        o.insert("aligned_share_45".into(), json!(r6(loose)));
        o.insert("area_a".into(), json!(r6(cf.area[ai])));
        o.insert("area_b".into(), json!(r6(cf.area[bi])));
        o.insert("diag_a".into(), json!(r6(comp_diag[ai])));
        o.insert("aligned_share".into(), json!(r6(aligned)));
        o.insert("parallel_share".into(), json!(r6(parallel)));
        o.insert("gap_per_edge".into(), json!(r6(gap_per_edge)));
        o.insert("area_share".into(), json!(r6(if total_area > 0.0 { all.w.min(cf.area[ai] + cf.area[bi]) / total_area } else { 0.0 })));
        o.insert("small".into(), json!(small));
        o.insert("verdict".into(), json!(verdict));
        rows.push((all.w, row));
    }
    let n_rows = rows.len();
    rows.sort_by(|x, y| y.0.total_cmp(&x.0));
    let ds_area: f64 = off_area.iter().sum();
    let ds_share = if total_area > 0.0 { (ds_area / total_area).min(1.0) } else { 0.0 };
    // FYM-K1: the distinct inner-part components (inner_parts counts pair rows) and their summed enclosed volume (the
    // router's kept-share test: route.py `inner_parts_kept_share`)
    let n_inner_comps = inner_part.iter().filter(|x| **x).count();
    let inner_vol: f64 = inner_part.iter().enumerate().filter(|(_, x)| **x).map(|(c, _)| cf.volume[c].abs()).sum();
    let signals = json!({"double_shell_area_share": r6(ds_share), "offset_shells": n_off, "inner_parts": n_inner,
        "inner_parts_small": n_inner_small, "cavities": n_cav, "inner_part_components": n_inner_comps,
        "inner_part_volume": inner_vol});
    let js = json!({"computed": true, "sampled_faces": samples.len(), "stride": stride, "reach": r6(reach),
        "pairs": n_rows, "by_verdict": {"offset_shell": n_off, "inner_part": n_inner + n_inner_small, "cavity": n_cav, "unclear": n_unclear},
        "double_shell_area_share": r6(ds_share),
        "thresholds": {"align_cos": ALIGN_COS, "loose_cos": LOOSE_COS, "offset_min_coverage": OFFSET_MIN_COVERAGE, "offset_min_aligned": OFFSET_MIN_ALIGNED,
            "offset_max_spread": OFFSET_MAX_SPREAD, "offset_max_rel_gap": OFFSET_MAX_REL_GAP, "offset_min_area_ratio": OFFSET_MIN_AREA_RATIO,
            "self_min_coverage": SELF_MIN_COVERAGE, "pair_min_area_share": PAIR_MIN_AREA_SHARE},
        "items": rows.into_iter().take(max_list).map(|r| r.1).collect::<Vec<_>>()});
    let pair_ds = if total_area > 0.0 { (off_area_pair.iter().sum::<f64>() / total_area).min(1.0) } else { 0.0 };
    Layers { json: js, signals, inner_part, pair_double_shell_area_share: r6(pair_ds) }
}

/// FYM-DG3: the components of `(pos, tris)` that diagnose's layers verdict calls `inner_part` (closed, nested in a
/// larger component's bbox, positive enclosed volume, not an offset of it, not debris-sized: the components
/// `route_signals.inner_parts` counts). Same component split (edge-connected, every face), same per-component facts
/// ([`super::component_sums`], [`super::volume_sign`], debris share = [`super::DiagParams`]'s default) and the same
/// [`layers`] pass as `fymesher diagnose`, so `clean`'s `keep_inner_parts` and diagnose agree by construction.
/// Returns the face labels and the per-component flag.
pub fn inner_part_components(pos: &[V3], tris: &[[u32; 3]]) -> (Vec<u32>, Vec<bool>) {
    let (lab, inner, _) = inner_part_components_with_signals(pos, tris);
    (lab, inner)
}

/// FYM-K1 / FYM-K1v: the generated-shell evidence of the layers verdict WITHOUT its "no inner part" test: at least
/// half of the area in offset (back-to-back) shells, or 3 or more cavities (the thresholds of the router's layers rule,
/// FYM-DG2 / FYM-R6, unchanged). Recorded as advisory in `clean`'s `inner_parts_kept.generated_shell`, `diagnose`'s
/// plan caution, and `route.py` `GENERATED_SHELL_RULES` (`keep` still protects nested closed parts; `drop` removes).
pub const GENERATED_SHELL_MIN_DS_SHARE: f64 = 0.5;
/// FYM-K1: see [`GENERATED_SHELL_MIN_DS_SHARE`].
pub const GENERATED_SHELL_MIN_CAVITIES: u64 = 3;

/// FYM-K1: [`GENERATED_SHELL_MIN_DS_SHARE`] / [`GENERATED_SHELL_MIN_CAVITIES`] on a `route_signals` object (null: false).
pub fn generated_shell(signals: &Value) -> bool {
    let ds = signals.get("double_shell_area_share").and_then(Value::as_f64).unwrap_or(0.0);
    let cav = signals.get("cavities").and_then(Value::as_u64).unwrap_or(0);
    ds >= GENERATED_SHELL_MIN_DS_SHARE || cav >= GENERATED_SHELL_MIN_CAVITIES
}

/// FYM-K1: [`inner_part_components`] plus the layer pass's `route_signals` (Null when fewer than 2 components: no
/// pass ran).
pub fn inner_part_components_with_signals(pos: &[V3], tris: &[[u32; 3]]) -> (Vec<u32>, Vec<bool>, Value) {
    if tris.is_empty() {
        return (Vec::new(), Vec::new(), Value::Null);
    }
    let et = crate::edges::EdgeTable::build(tris);
    let (lab, sizes) = crate::edges::face_components(tris, &et, |_| true);
    let nc = sizes.len();
    if nc < 2 {
        return (lab, vec![false; nc], Value::Null);
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for q in pos {
        super::grow(&mut lo, &mut hi, *q);
    }
    let centre = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let diag = dist(lo, hi);
    let (area, volume, c_lo, c_hi) = super::component_sums(pos, tris, &lab, nc, centre);
    let mut bnd = vec![0usize; nc];
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() == 1 {
            bnd[lab[(s[0] >> 2) as usize] as usize] += 1;
        }
    }
    drop(et);
    let total_area: f64 = area.iter().sum();
    let share = super::DiagParams::default().debris_area_share;
    let sign: Vec<&'static str> = (0..nc).map(|c| super::volume_sign(volume[c], c_lo[c], c_hi[c])).collect();
    let closed: Vec<bool> = bnd.iter().map(|&b| b == 0).collect();
    let debris: Vec<bool> = area.iter().map(|&a| a < share * total_area).collect();
    let bvh = Bvh::from_parts(pos.to_vec(), tris.to_vec());
    let cf = CompFacts { label: &lab, area: &area, volume: &volume, sign: &sign, closed: &closed, lo: &c_lo, hi: &c_hi, debris: &debris };
    let l = layers(&bvh, &cf, diag, total_area, 0);
    (lab, l.inner_part, l.signals)
}

/// FYM-Q7b: the layer pass on a whole mesh outside the diagnose report (components by shared edges, as `diagnose`;
/// debris below 1e-3 of the area), for `fymesher quad`'s thin-wall hint. Returns (double-shell area share, median gap
/// of the largest `offset_shell` row) or None when the mesh has no offset shell.
pub fn thin_shell(m: &crate::mesh::TriMesh) -> Option<(f64, f64)> {
    let nf = m.n_faces();
    if nf == 0 {
        return None;
    }
    let tris = &m.triangles;
    let et = crate::edges::EdgeTable::build(tris);
    let (lab, sizes) = crate::edges::face_components(tris, &et, |_| true);
    let nc = sizes.len();
    let (blo, bhi) = m.bbox();
    let centre = scale(add(blo, bhi), 0.5);
    let mut area = vec![0.0f64; nc];
    let mut vol = vec![0.0f64; nc];
    let mut lo = vec![[f64::INFINITY; 3]; nc];
    let mut hi = vec![[f64::NEG_INFINITY; 3]; nc];
    let mut bnd = vec![0usize; nc];
    for (f, t) in tris.iter().enumerate() {
        let c = lab[f] as usize;
        let (a, b, cc) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        area[c] += 0.5 * norm(tri_normal_raw(a, b, cc));
        vol[c] += dot(sub(a, centre), cross(sub(b, centre), sub(cc, centre))) / 6.0;
        for q in [a, b, cc] {
            for k in 0..3 {
                lo[c][k] = lo[c][k].min(q[k]);
                hi[c][k] = hi[c][k].max(q[k]);
            }
        }
    }
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() == 1 {
            bnd[lab[(s[0] >> 2) as usize] as usize] += 1;
        }
    }
    let total_area: f64 = area.iter().sum();
    let sign: Vec<&'static str> = (0..nc)
        .map(|c| {
            let eps = 1e-9 * dist(lo[c], hi[c]).powi(3);
            if vol[c] > eps {
                "+"
            } else if vol[c] < -eps {
                "-"
            } else {
                "0"
            }
        })
        .collect();
    let closed: Vec<bool> = bnd.iter().map(|&b| b == 0).collect();
    let debris: Vec<bool> = area.iter().map(|&a| a < 1e-3 * total_area).collect();
    let cf = CompFacts { label: &lab, area: &area, volume: &vol, sign: &sign, closed: &closed, lo: &lo, hi: &hi, debris: &debris };
    let bvh = Bvh::from_mesh(m);
    let l = layers(&bvh, &cf, m.bbox_diag(), total_area, 20);
    let share = l.json["double_shell_area_share"].as_f64().unwrap_or(0.0);
    let gap = l.json["items"]
        .as_array()?
        .iter()
        .filter(|x| x["verdict"] == "offset_shell")
        .max_by(|a, b| a["area_share"].as_f64().unwrap_or(0.0).total_cmp(&b["area_share"].as_f64().unwrap_or(0.0)))?["gap_p50"]
        .as_f64()?;
    Some((share, gap))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FYM-STR3 (AUD2c survivor G1): a same-component hit is a THIN self layer only within `OFFSET_MAX_REL_GAP` (2 %) of the
    /// component diagonal; a slab whose far side is 10 % of the diagonal away is a thick solid, not a double wall.
    #[test]
    fn str3_thin_self_gap_band_is_the_offset_rel_gap_of_the_component_diagonal() {
        let diag = 10.0;
        assert!(thin_self(0.5 * OFFSET_MAX_REL_GAP * diag, 1.0, diag), "inside the band, aligned: thin");
        assert!(thin_self(OFFSET_MAX_REL_GAP * diag, 1.0, diag), "the band edge itself is thin (<=)");
        assert!(!thin_self(2.0 * OFFSET_MAX_REL_GAP * diag, 1.0, diag), "twice the band: not thin");
        assert!(!thin_self(5.0 * OFFSET_MAX_REL_GAP * diag, -1.0, diag), "5 x the band (a 10 % slab): not thin");
        assert!(!thin_self(0.5 * OFFSET_MAX_REL_GAP * diag, 0.5, diag), "inside the band but 60 degrees off: not thin");
    }
}
