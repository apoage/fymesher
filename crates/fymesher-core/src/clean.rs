//! S1 clean: turn a raw double-shell HIGH (AI-generated / voxel-remeshed, 1-31 M triangles) into one
//! one-sided-safe skin the remesher accepts.
//!
//! A re-implementation in Rust of the project's T210 shell clean (method and numbers:
//! `docs/research/SHELL_CLEAN_T210_v01.md`; the Python is the behavioural reference, not translated):
//! weld -> deterministic per-face visibility (ambient-occlusion style ray escapes from both sides; the rays of a
//! face depend only on its welded vertex positions) -> confetti strip -> bounded repairs (k3 rays, guarded
//! partner test, enclosed patches) -> manifold fix (extra faces on non-manifold edges detached, orientation made
//! consistent) -> seal (boundary loops traced through the face fan; Liepa 2003 min-weight triangulation, with a
//! chord split for big loops and fairness + safety checks) -> the same again on the output (passes).
//! Every rule is a switch in [`CleanParams`] with T210's defaults.
//!
//! The output is guaranteed to have 0 non-manifold edges, 0 inconsistent edges and 0 degenerate faces (a
//! final sanitize step drops whatever would break that and reports it). It may keep open loops. Exception (FYM-A11):
//! with `cut_nonmanifold` (on by default under `run --attributes`) input faces are never dropped for that; edges the
//! cut could not resolve stay non-manifold (a closed input stays closed).

use crate::bounds::MAX_SEAL_ZIP;
use crate::bvh::Bvh;
use crate::edges::{self, key, EdgeTable};
use crate::math::*;
use crate::mesh::TriMesh;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CleanParams {
    /// Weld cell (mesh units): vertices whose positions round to the same cell merge (T210: 1e-6 m).
    pub weld: f64,
    pub k1: usize,
    pub k2: usize,
    /// Ray origin offset along the face normal.
    pub eps: f64,
    pub min_escapes: usize,
    pub seed: u64,
    pub strip: bool,
    pub strip_max_tris: usize,
    /// After the seal: strip edge-connected leftovers by the same rule (non-largest, volume <= 0 or small).
    pub strip_after_seal: bool,
    pub repair_k3: bool,
    pub k3: usize,
    pub k3_rounds: usize,
    pub repair_partner: bool,
    pub slab_max: f64,
    pub partner_rounds: usize,
    pub repair_patches: bool,
    pub patch_max_faces: usize,
    /// Detach the extra faces of non-manifold edges (keep one consistently oriented pair).
    pub fix_nonmanifold: bool,
    /// Make face orientation consistent per component (BFS; majority of the visibility orientation wins).
    pub fix_orientation: bool,
    pub seal: bool,
    /// Loops up to this many edges are filled without the big-loop checks.
    pub seal_max_edges: usize,
    pub seal_big: bool,
    pub seal_big_max_edges: usize,
    /// Loops up to this many edges get the Liepa DP directly; bigger ones are split by chords first.
    pub seal_dp_max: usize,
    /// Fairness: every big-fill face must have cos(normal, loop normal) above this.
    pub seal_big_min_cos: f64,
    /// Fairness: the area-weighted mean cos must reach this (fill area <= 2x its projection at 0.5).
    pub seal_big_mean_cos: f64,
    /// Candidate projection normals tried for the strict DP: the loop normal, the best-fit plane normal and
    /// directions in a cone around the loop normal (T210: 24 within 60 degrees).
    pub seal_big_dirs: usize,
    pub seal_big_cone_deg: f64,
    /// Safety: refuse a big fill that a kept edge pierces (or that pierces a kept face).
    pub seal_big_pierce: bool,
    /// Last attempt for loops that wrap around: Liepa DP without the normal constraint, accepted when the
    /// fill does not intersect itself and nothing pierces it.
    pub seal_free: bool,
    /// Refuse a fill when rays along its normal escape the pass input on both sides (the fill would plug a
    /// see-through opening: a drain slot, a handle's hole). A hole in a closed skin looks inward at the rest of
    /// the input, so it never trips this.
    pub seal_seethrough: bool,
    /// When every attempt is pierced, accept the least-pierced fill if at most this share of its faces are
    /// pierced (0 = T210's strict refusal).
    pub seal_pierce_max_share: f64,
    /// FYM-FIX294 (opt-in, default off): one more seal attempt for a big loop of at most
    /// [`crate::bounds::MAX_SEAL_ZIP`] edges, after all the others were refused: the minimum-area triangulation of the
    /// whole loop (Barequet and Sharir 1995), which closes a long narrow slit that the chord-split strip fills only
    /// pierce. The see-through and pierce tests apply to it (`seal_pierce_max_share`); the mean-cosine fairness test
    /// does not (a slit that wraps around has no one normal). Not written to the report's params when off.
    #[serde(skip_serializing_if = "is_false")]
    pub seal_zip: bool,
    pub passes: usize,
    /// Stop once a pass drops fewer than this share of its input.
    pub passes_stop: f64,
    /// FYM-GM1b (opt-in, default off): after the passes, put back every region of dropped input faces whose whole
    /// border lies on open loops of the output ([`restore_closing_regions`]): the visibility drop never opens the
    /// mesh where keeping the wall closes it. Not written to the report's params when off (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub keep_closed: bool,
    /// FYM-K1 (owner decision 2026-12-16): `keep` (default) | `drop` (the aggressive result). `keep`: components that
    /// `fymesher diagnose`'s layers verdict calls `inner_part` ([`crate::diagnose::layers::inner_part_components`]:
    /// closed, nested in a larger component's bbox, positive enclosed volume, not an offset shell of it, not
    /// debris-sized) and that are also consistently oriented 2-manifolds are set aside before the passes and put back
    /// unchanged at the end: the visibility drop, strip, the seal and `close: outer`'s skin.outer never see them (a
    /// lamp's bulb, a bottle's liquid, a head's eyeballs; FYM-DG3's code path). Generated-shell evidence (offset-shell
    /// area share >= 0.5 or 3+ cavities, [`crate::diagnose::layers::generated_shell`]) is recorded as advisory in
    /// `inner_parts_kept.generated_shell` (FYM-K1v conservative default: deliberate parts are still kept; only `drop`
    /// removes them).
    /// Cavities (inward-facing nested shells), offset shells and debris-sized parts are cleaned as before. Independent
    /// of `keep_closed`. `drop`: the hidden-face drop removes them (the clean before FYM-K1). Report:
    /// `inner_parts_kept` (absent when nothing was found). Not written to the report's params when `keep`.
    #[serde(skip_serializing_if = "is_keep")]
    pub inner_parts: String,
    /// FYM-DG3's boolean form, kept as an alias of `inner_parts` (true = keep, false = drop); absent unless given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_inner_parts: Option<bool>,
    /// FYM-C2 (opt-in; used automatically by the closed-input retry, see [`ClosedRetryStats`]): faces of an
    /// edge-connected component of the pass input that is already a closed, consistently oriented, positive-volume
    /// 2-manifold keep the input's orientation. The visibility test then only decides KEEP / DROP for them, never
    /// FLIP: a face seen only from its back there is an artefact of the ray offset `eps` crossing a thin part or of a
    /// self-intersection, not evidence of an inverted face (flipping it made inconsistent edges, the orientation fix
    /// dropped those faces and the seal refused the holes: measured on stanford-dragon, 30 boundary edges, exit 3).
    /// Not written to the report's params when off (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub orient_closed: bool,
    /// FYM-H1: what happens to the seal's fill patches (Liepa 2003, `crate::fill`): `minimal` (the min-weight
    /// triangulation as it is; default), `refine` (+ Liepa's density refinement and edge relaxation), `fair` (+ the
    /// uniform-umbrella U^2 = 0 fairing of the new vertices). `refine` / `fair` also zip collinear slit loops
    /// (Borodin et al. 2002). Left out of the report's `params` while `minimal`.
    #[serde(skip_serializing_if = "is_minimal")]
    pub fill: String,
    /// FYM-A11 (opt-in here, on by default under `run --attributes`): before the passes, CUT the non-manifold edges of
    /// the welded input instead of letting the manifold sanitize drop faces there ([`cut_nonmanifold`]: Gueziec,
    /// Taubin, Lazarus, Horn 2001, "Cutting and stitching"): same-winding duplicate faces are dropped once, the faces
    /// around every edge with more than two faces are paired by angle (each pair bounds one solid wedge) and the
    /// edge's vertices are split per pair, so two closed sheets that touch at a face / an edge stay two closed sheets.
    /// Not written to the report's params when off (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub cut_nonmanifold: bool,
    /// FYM-A13 (opt-in, default off; after `cut_nonmanifold`): finish the cut of Gueziec, Taubin, Lazarus, Horn 2001 at
    /// the singular edges and vertices it left ([`cut_sheets`]): a sheet (faces joined across two-face edges) that has
    /// exactly two consistently oriented faces on a non-manifold edge gets its own copy of that edge, and every vertex
    /// is split per fan; faces of an edge no sheet can take alone stay joined, so no boundary edge is ever created. The
    /// sheets a game bake mesh is glued from become separate closed parts (FYM-A13 floor diagnosis). Not written to
    /// the report's params when off (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub cut_sheets: bool,
    /// FYM-C1 (opt-in, default off = ""): what happens to the loops the passes leave open. `outer`: closing rounds
    /// after the passes ([`close_outer`]): a seal-only pass (every face kept) whose refused fills name the kept faces
    /// that pierce them; pierced loops whose piercers lie near the loop get those faces (and their vertex ring)
    /// removed and the bigger hole re-filled next round (Attene 2010, MeshFix: remove the intersecting triangles,
    /// fill the hole, repeat); the last round tries the least-pierced fill of every loop that is still refused.
    /// `skin.outer` merges or drops closed components. `force`: no erosion rounds, one forced seal round
    /// (comparison mode). Not written to the report's params when off (default bytes).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub close: String,
    /// FYM-C3 / C3b (opt-in; only with `close: outer`): inside `skin.outer`, a pair whose pairwise cut fails (a solid
    /// that is not embedded: folded, its own faces cross) is cut by the local mesh arrangement instead
    /// (`SkinParams::resolve_crossings`). A skin result that is less watertight than the skin without it is not
    /// used (the plain skin's result is). Not written when false (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub close_skin_arrangement: bool,
    /// FYM-C3 / C3b (opt-in; only with `close: outer`): before `skin.outer`, the forced fills' self-crossings inside
    /// one part are cut by a local arrangement and the outer boundary of "winding number > 0" is kept
    /// (`skin::resolve_self_crossings`). A region whose result would not close with its surroundings is left as it
    /// was. Not written when false (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub close_resolve_fill_crossings: bool,
    /// With `close: outer`, restore the open surface before erosion if forced sealing pierced a face
    /// and fill crossings remain after skinning. Off by default.
    #[serde(skip_serializing_if = "is_false")]
    pub close_reject_crossings: bool,
    /// FYM-GM4b (opt-in, default 0 = off; only with `close: outer | force`): an acceptance test on the closed result,
    /// in the spirit of `keep_closed`'s put-back. The hidden area (visibility score 0, the default 64 directions:
    /// [`crate::visibility::face_visibility`], the measure T210's drop is built on) is measured on the surface before
    /// and after the closing; when closing hid more than this share of the area the surface had before it (an open
    /// shape whose inside is seen, e.g. a cap or a garment closed over its opening), the closing is undone and the
    /// pre-close surface is kept (open, as without `close`). Not written when 0 (default bytes).
    #[serde(skip_serializing_if = "is_zero_f")]
    pub close_max_hidden_gain: f64,
    /// FYM-GM4c (opt-in, default off): the seal's boundary loops are made independent of the VERTEX NUMBERING. Every
    /// closed loop starts at its vertex with the smallest position (x, then y, then z; `total_cmp`, the vertex id only
    /// on equal positions) and the loops are filled in the order of those start positions. Without it a loop starts at
    /// its smallest vertex ID (the fan / DP fill then has another apex) and the loops merge in ID order, so the same
    /// geometry numbered differently can close differently (FYM-GM4b open question 1). Not written when false.
    #[serde(skip_serializing_if = "is_false")]
    pub order_free: bool,
    /// FYM-GM3 (opt-in, default 0 = off): a pass whose input has more faces than this runs the visibility test on a
    /// PRE-PASS PROXY first (vertex clustering, Lindstrom 2000 / Rossignac and Borrel 1993: [`crate::prepass`], about
    /// `vis_proxy_faces` faces) and TRANSFERS its DEEP-hidden verdict back: a face whose closest proxy face lies within
    /// 2 x the clustering error bound and is hidden together with its two vertex rings is dropped without casting its
    /// own rays; every other face is tested exactly as without the proxy. Not written to the report's params when off.
    #[serde(skip_serializing_if = "is_zero")]
    pub vis_proxy_above: usize,
    /// FYM-GM3: the proxy's target face count for `vis_proxy_above` (default 2,000,000). Not written when default.
    #[serde(skip_serializing_if = "is_default_proxy_faces")]
    pub vis_proxy_faces: usize,
    /// internal (FYM-C1 closing rounds): record the kept faces that pierce each refused fill
    #[serde(skip)]
    pub seal_collect_piercers: bool,
    /// internal (FYM-C1 last closing round): a loop that every attempt refused gets its least-pierced fill, else
    /// its first triangulation (self-intersecting / see-through / unfair ones included); no loop-size cap
    #[serde(skip)]
    pub seal_force: bool,
}

/// FYM-C1: the values of [`CleanParams::close`] ("" = off).
pub const CLOSE_MODES: &[&str] = &["", "none", "outer", "force"];
/// FYM-C1: closing rounds of `close: outer` (the last one is the forced seal).
pub const CLOSE_ROUNDS: usize = 6;
/// FYM-C1: a piercing face counts as near its loop (and is removed by the MeshFix erosion) when it lies within this
/// many vertex rings of the loop.
pub const CLOSE_NEAR_RINGS: usize = 24;

fn is_zero_f(x: &f64) -> bool {
    *x == 0.0
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_minimal(s: &str) -> bool {
    s == "minimal"
}

fn is_keep(s: &str) -> bool {
    s == "keep"
}

/// FYM-K1: the values of `CleanParams::inner_parts`.
pub const INNER_PARTS_MODES: &[&str] = &["keep", "drop"];

impl CleanParams {
    /// FYM-K1v: check the raw JSON params object before struct defaults overwrite an omitted `inner_parts`, so an
    /// explicit `{"inner_parts": "keep", "keep_inner_parts": false}` is rejected just like `"drop"` + `true`.
    pub fn check_json(v: &serde_json::Value) -> std::result::Result<(), String> {
        if let (Some(ip), Some(kip)) = (
            v.get("inner_parts").and_then(serde_json::Value::as_str),
            v.get("keep_inner_parts").and_then(serde_json::Value::as_bool),
        ) {
            if INNER_PARTS_MODES.contains(&ip) && (ip == "keep") != kip {
                return Err(format!("keep_inner_parts ({kip}) contradicts inner_parts ('{ip}'); give one of them"));
            }
        }
        Ok(())
    }

    /// FYM-K1: whether deliberate inner parts are kept (`inner_parts`, or its alias `keep_inner_parts`); Err when the
    /// value is unknown or the two forms disagree.
    pub fn keeps_inner_parts(&self) -> std::result::Result<bool, String> {
        if !INNER_PARTS_MODES.contains(&self.inner_parts.as_str()) {
            return Err(format!("inner_parts must be one of keep, drop, got '{}'", self.inner_parts));
        }
        let mode = self.inner_parts == "keep";
        match self.keep_inner_parts {
            // the alias wins over the default; given together with a different `inner_parts` it is an error
            Some(k) if k != mode && self.inner_parts != "keep" => Err(format!(
                "keep_inner_parts ({k}) contradicts inner_parts ('{}'); give one of them",
                self.inner_parts
            )),
            Some(k) => Ok(k),
            None => Ok(mode),
        }
    }
}

/// FYM-GM3: default proxy size of `vis_proxy_above`.
pub const VIS_PROXY_FACES: usize = 2_000_000;

fn is_default_proxy_faces(x: &usize) -> bool {
    *x == VIS_PROXY_FACES
}

impl Default for CleanParams {
    fn default() -> Self {
        CleanParams {
            weld: 1e-6,
            k1: 8,
            k2: 56,
            eps: 2e-4,
            min_escapes: 1,
            seed: 20261201,
            strip: true,
            strip_max_tris: 64,
            strip_after_seal: true,
            repair_k3: true,
            k3: 192,
            k3_rounds: 6,
            repair_partner: true,
            slab_max: 0.03,
            partner_rounds: 32,
            repair_patches: true,
            patch_max_faces: 4096,
            fix_nonmanifold: true,
            fix_orientation: true,
            seal: true,
            seal_max_edges: 64,
            seal_big: true,
            seal_big_max_edges: 20000,
            seal_dp_max: 160,
            seal_big_min_cos: 0.001,
            seal_big_mean_cos: 0.5,
            seal_big_dirs: 24,
            seal_big_cone_deg: 60.0,
            seal_big_pierce: true,
            seal_free: true,
            seal_seethrough: true,
            seal_pierce_max_share: 0.1,
            seal_zip: false,
            passes: 4,
            passes_stop: 1e-4,
            keep_closed: false,
            inner_parts: "keep".into(),
            keep_inner_parts: None,
            orient_closed: false,
            fill: "minimal".into(),
            cut_nonmanifold: false,
            cut_sheets: false,
            close: String::new(),
            close_skin_arrangement: false,
            close_resolve_fill_crossings: false,
            close_reject_crossings: false,
            close_max_hidden_gain: 0.0,
            order_free: false,
            seal_collect_piercers: false,
            seal_force: false,
            vis_proxy_above: 0,
            vis_proxy_faces: VIS_PROXY_FACES,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct OpenLoop {
    pub edges: usize,
    pub reason: String,
    /// max distance to the best-fit plane / loop diameter
    pub planarity: f64,
    /// |Newell area vector| / (diameter^2): ~0.785 for a flat disc, ~0 for a saddle or a figure-eight
    pub flatness: f64,
    /// fairness of the refused fill (min / area-weighted mean cos to the loop normal), when one was made;
    /// for "big_pierced": (pierced fill triangles, fill triangles) of the last attempt
    pub fill_min_cos: f64,
    pub fill_mean_cos: f64,
    pub bbox_lo: V3,
    pub bbox_hi: V3,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SealStats {
    pub loops_before: usize,
    pub sealed_loops: usize,
    pub sealed_small: usize,
    pub sealed_big: usize,
    /// loops closed by the centroid-fan fallback (one new vertex each)
    pub sealed_fan: usize,
    /// loops closed by the unconstrained Liepa DP (self-intersection + pierce checked)
    pub sealed_free: usize,
    /// loops closed although a few fill faces cross kept faces (`seal_pierce_max_share`), and those faces
    pub sealed_pierced: usize,
    pub pierced_fill_tris: usize,
    pub new_vertices: usize,
    pub fill_tris: usize,
    pub open_loops: usize,
    pub open_edges: usize,
    pub open_reasons: std::collections::BTreeMap<String, usize>,
    /// The largest open loops (up to 50), biggest first.
    pub triage: Vec<OpenLoop>,
    pub sanitize_dropped_fill_tris: usize,
    /// loops re-filled at merge time because an earlier loop's fill added an edge between two of their vertices
    pub refilled_after_conflict: usize,
    pub sanitize_dropped_kept_tris: usize,
    /// FYM-H1: collinear slit loops closed by splitting the kept face across their long edge (and refused ones).
    #[serde(skip_serializing_if = "is_zero")]
    pub zipped_slits: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub slit_zip_failed: usize,
    /// loops (fill orientation) handed to the slit zip (internal)
    #[serde(skip)]
    pub slit_loops: Vec<Vec<u32>>,
    /// FYM-C1 (`seal_force`): loops closed by a forced fill (least-pierced or first triangulation), and their
    /// fill faces that cross kept faces
    #[serde(skip_serializing_if = "is_zero")]
    pub sealed_forced: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub forced_pierced_tris: usize,
    /// FYM-C1 (`seal_collect_piercers`, internal): every refused or force-filled loop with the kept faces that
    /// pierce its least-pierced fill
    #[serde(skip)]
    pub refused: Vec<RefusedLoop>,
}

/// FYM-C1: one loop the seal refused (or force-filled), for the closing rounds and their census.
#[derive(Clone, Debug, Default)]
pub struct RefusedLoop {
    /// the loop's vertices (fill orientation)
    pub verts: Vec<u32>,
    pub reason: String,
    /// the fill was accepted by `seal_force`
    pub forced: bool,
    /// fill triangles of the least-pierced attempt (0: no pierced attempt was made)
    pub fill_tris: usize,
    /// of them, crossed by a kept face
    pub pierced_tris: usize,
    /// the kept faces (ids of the pass input) that cross that fill, sorted
    pub piercers: Vec<u32>,
}

fn is_zero(x: &usize) -> bool {
    *x == 0
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PassStats {
    pub tris_in: usize,
    pub degenerate: usize,
    pub duplicate: usize,
    pub visible_after_k1: usize,
    pub kept_after_visibility: usize,
    pub back_only_flipped: usize,
    pub boundary_edges_before: usize,
    /// T210's column "boundary edges after drop" (the M1 gate's denominator).
    pub boundary_edges_after_drop: usize,
    pub strip_components: usize,
    pub stripped_components: usize,
    pub stripped_tris: usize,
    pub boundary_edges_after_strip: usize,
    pub k3_added_per_round: Vec<usize>,
    pub boundary_edges_after_k3: usize,
    pub partner_added_per_round: Vec<usize>,
    pub boundary_edges_after_partner: usize,
    pub patches: usize,
    pub patch_faces: usize,
    pub boundary_edges_after_patches: usize,
    pub nonmanifold_edges_found: usize,
    pub nonmanifold_detached_tris: usize,
    pub orientation_flipped_tris: usize,
    pub inconsistent_dropped_tris: usize,
    pub boundary_edges_before_seal: usize,
    pub seal: SealStats,
    pub post_seal_stripped_components: usize,
    pub post_seal_stripped_tris: usize,
    /// vertex-connected components of this pass's output (the project's probe counts these)
    pub components_vertex: usize,
    /// edge-connected components of this pass's output
    pub components_edge: usize,
    pub dropped: usize,
    pub tris_out: usize,
    /// boundary edges of this pass's output
    pub boundary_edges_final: usize,
    /// FYM-GM3: what the proxy visibility did (only when `vis_proxy_above` fired in this pass)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vis_proxy: Option<VisProxyStats>,
    pub kept_by: std::collections::BTreeMap<String, usize>,
    pub seconds: std::collections::BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CleanReport {
    pub params: CleanParams,
    pub tris_in: usize,
    pub welded_verts: usize,
    pub passes: Vec<PassStats>,
    /// = passes[0].boundary_edges_after_drop
    pub boundary_edges_after_drop: usize,
    pub boundary_edges_final: usize,
    /// boundary_edges_final / boundary_edges_after_drop
    pub open_share_of_drop: f64,
    pub tris_out: usize,
    pub kept_share: f64,
    pub seconds: f64,
    /// FYM-GM1b: what `keep_closed` did (absent when the switch is off)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_closed: Option<KeepClosedStats>,
    /// FYM-DG3 / FYM-K1: what `inner_parts: keep` did (absent with `drop`, and when no inner part was found unless the
    /// alias `keep_inner_parts: true` was given)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inner_parts_kept: Option<InnerPartsStats>,
    /// FYM-H1 (`fill` refine / fair): what the refinement + fairing of the final fill patches did; absent with
    /// `fill: minimal`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fill: Option<crate::fill::FillStats>,
    /// FYM-A11: what `cut_nonmanifold` did (absent when the switch is off)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nonmanifold_cut: Option<NonmanifoldCutStats>,
    /// FYM-A13: what `cut_sheets` did (absent when the switch is off)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet_cut: Option<SheetCutStats>,
    /// FYM-C1: what `close` did (absent when it is off)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub close: Option<CloseStats>,
    /// FYM-C2: the closed-input retry ran (absent when it did not: the input was not closed, or the first result
    /// was already watertight, or `orient_closed` was given)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closed_retry: Option<ClosedRetryStats>,
    /// FYM-FIX328: input parts of which nothing is left in the output (absent when there is none)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parts_dropped: Option<DroppedParts>,
}

/// FYM-FIX328: the vertex-connected parts of the welded input that have no vertex in the output.
#[derive(Clone, Copy, Debug, Default, Serialize, serde::Deserialize, PartialEq)]
pub struct DroppedParts {
    /// parts of the welded input
    pub parts_in: usize,
    /// of these, the ones with something left in the output
    pub parts_kept: usize,
    /// of these, the ones with nothing left
    pub dropped: usize,
    /// of the dropped ones, those of at most `max_faces` faces
    pub small: usize,
    /// the strip's size rule (`strip_max_tris`)
    pub max_faces: usize,
}

impl DroppedParts {
    /// The one-line report of the drop.
    pub fn note(&self) -> String {
        let s = |n: usize| if n == 1 { "" } else { "s" };
        let large = self.dropped - self.small;
        let mut detail = format!("{} small component{} of at most {} triangles", self.small, s(self.small), self.max_faces);
        if self.small == 0 {
            detail = format!("{large} component{} of more than {} triangles", s(large), self.max_faces);
        } else if large > 0 {
            detail += &format!(", {large} larger component{}", s(large));
        }
        format!(
            "clean: dropped {} of {} part{} ({detail}); the output keeps {} part{}",
            self.dropped,
            self.parts_in,
            s(self.parts_in),
            self.parts_kept,
            s(self.parts_kept)
        )
    }
}

/// The parts of the welded input, taken before the passes: each vertex's part and each part's face count.
///
/// `of_vertex` is indexed by the vertex ids of the CURRENT position array. A step that replaces that array by one
/// with other ids (`skin.outer`, the self-crossing arrangement) must call [`InputParts::remap`] with both.
#[derive(Clone)]
struct InputParts {
    of_vertex: Vec<u32>,
    faces: Vec<usize>,
    /// labelled positions (the coordinates themselves) a re-indexing left without a vertex: the set-aside inner parts
    /// come back with them
    unbound: Vec<(V3, u32)>,
}

impl InputParts {
    fn of(tris: &[[u32; 3]], n_verts: usize) -> Self {
        let (labels, faces) = edges::face_components_by_vertex(tris, n_verts, |_| true);
        let mut of_vertex = vec![u32::MAX; n_verts];
        for (t, &l) in tris.iter().zip(&labels) {
            for &v in t {
                of_vertex[v as usize] = l;
            }
        }
        InputParts { of_vertex, faces, unbound: Vec::new() }
    }

    /// Carry the vertex labels from the array `old` to the re-indexed array `new`: a re-indexing keeps a surviving
    /// vertex's position bit for bit, so the label follows the position. `moved` lists the positions the step itself
    /// changed, as (now, before) in the order it changed them (the perturbation retry of `skin.outer`): such a vertex
    /// takes the label of the position it came from. Vertices made by the step have no label.
    fn remap(&mut self, old: &[V3], new: &[V3], moved: &[(V3, V3)]) {
        let mut at: HashMap<[u64; 3], (V3, u32)> = HashMap::new();
        for (v, &l) in self.of_vertex.iter().enumerate().filter(|(_, &l)| l != u32::MAX) {
            at.insert(pos_key(old[v]), (old[v], l));
        }
        let mut origin: HashMap<[u64; 3], [u64; 3]> = HashMap::with_capacity(moved.len());
        for &(now, before) in moved {
            let k = pos_key(before);
            let first = origin.get(&k).copied().unwrap_or(k);
            origin.insert(pos_key(now), first);
        }
        let mut bound: HashSet<[u64; 3]> = HashSet::new();
        self.of_vertex = new
            .iter()
            .map(|q| {
                let key = pos_key(*q);
                let key = origin.get(&key).copied().unwrap_or(key);
                at.get(&key).map_or(u32::MAX, |&(_, l)| {
                    bound.insert(key);
                    l
                })
            })
            .collect();
        let mut lost: Vec<([u64; 3], (V3, u32))> = at.into_iter().filter(|(k, _)| !bound.contains(k)).collect();
        lost.sort_unstable_by_key(|x| x.0);
        self.unbound.extend(lost.into_iter().map(|x| x.1));
    }

    /// The coordinates were moved back from the integer grid origin `org` (FYM-GM1v): move the unbound positions too.
    /// Adding `org` back can lose low bits and the sign of a zero, so an input position is taken from `saved` (the
    /// positions before the shift, `labels` their parts) wherever its shifted value is the unbound one. Where several
    /// input positions of one part shifted to the same value, all of them are kept.
    fn shift_back(&mut self, org: V3, saved: &[V3], labels: &[u32]) {
        let bits = |q: V3| q.map(f64::to_bits);
        let mut found: HashMap<([u64; 3], u32), Vec<V3>> =
            self.unbound.iter().map(|&(q, l)| ((bits(q), l), Vec::new())).collect();
        if found.is_empty() {
            return;
        }
        for (&q, &l) in saved.iter().zip(labels) {
            if let Some(v) = found.get_mut(&(bits(sub(q, org)), l)) {
                v.push(q);
            }
        }
        let shifted = std::mem::take(&mut self.unbound);
        for (q, l) in shifted {
            match found.get(&(bits(q), l)) {
                Some(v) if !v.is_empty() => self.unbound.extend(v.iter().map(|&o| (o, l))),
                _ => self.unbound.push((add(q, org), l)),
            }
        }
    }

    /// Which parts are gone from `(pos, tris)`. A part is left when an output face uses one of its vertices, or a
    /// vertex at the same position (copies made by the cuts and the set-aside inner parts).
    fn dropped(&self, pos: &[V3], tris: &[[u32; 3]], max_faces: usize) -> Option<DroppedParts> {
        let mut gone = vec![true; self.faces.len()];
        let mut used = vec![false; pos.len()];
        for t in tris {
            for &v in t {
                used[v as usize] = true;
                if let Some(&l) = self.of_vertex.get(v as usize).filter(|&&l| l != u32::MAX) {
                    gone[l as usize] = false;
                }
            }
        }
        if gone.iter().any(|&g| g) {
            let at: HashMap<[u64; 3], u32> = self
                .of_vertex
                .iter()
                .enumerate()
                .filter(|(_, &l)| l != u32::MAX && gone[l as usize])
                .map(|(v, &l)| (pos_key(pos[v]), l))
                .chain(self.unbound.iter().filter(|x| gone[x.1 as usize]).map(|&(q, l)| (pos_key(q), l)))
                .collect();
            for (v, _) in used.iter().enumerate().filter(|(_, &u)| u) {
                if let Some(&l) = at.get(&pos_key(pos[v])) {
                    gone[l as usize] = false;
                }
            }
        }
        let dropped = gone.iter().filter(|&&g| g).count();
        let small = self.faces.iter().zip(&gone).filter(|(&n, &g)| g && n <= max_faces).count();
        // FYM-FIX329: a large part dropped whole (the inner shell of a double wall) is said too
        (dropped > 0).then(|| DroppedParts {
            parts_in: self.faces.len(),
            parts_kept: self.faces.len() - dropped,
            dropped,
            small,
            max_faces,
        })
    }
}

/// What `CleanParams::inner_parts: keep` did (FYM-DG3, FYM-K1).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct InnerPartsStats {
    /// components the layers verdict calls `inner_part` (not debris-sized) in the welded input
    pub found: usize,
    /// FYM-K1 / FYM-K1v: advisory flag — the input's layers match [`crate::diagnose::layers::generated_shell`]
    /// (absent when false; nested closed parts are still kept under `keep` and removed only under `drop`)
    #[serde(skip_serializing_if = "is_false")]
    pub generated_shell: bool,
    /// of these, the closed, consistently oriented, positive-volume ones: set aside and put back unchanged
    pub components: usize,
    /// their faces
    pub faces: usize,
    /// found but not a consistently oriented closed 2-manifold: cleaned like the rest
    pub not_oriented: usize,
    pub seconds: f64,
}

/// What [`cut_sheets`] did (`CleanParams::cut_sheets`).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct SheetCutStats {
    /// edges with more than two faces before the sheet cut
    pub nonmanifold_edges_in: usize,
    /// sheet copies of non-manifold edges made (one per sheet that took its own two faces)
    pub edge_copies: usize,
    /// non-manifold edges where at least one sheet took its own copy
    pub edges_separated: usize,
    /// vertices with more than one fan before the cut (pinch vertices and ends of separated edges)
    pub vertices_split: usize,
    /// vertex copies added (same position)
    pub vertex_copies: usize,
    /// edges with more than two faces after the cut
    pub nonmanifold_edges_after: usize,
    /// edge-connected components before / after
    pub components_in: usize,
    /// See `components_in`.
    pub components_after: usize,
}

/// Why [`cut_nonmanifold`] left edges unpaired, and how many paired edges had nested sectors.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq)]
pub struct CutReasons {
    /// unequal numbers of faces running a -> b and b -> a (e.g. a fin: 3 faces)
    pub odd: usize,
    /// equal numbers, but the circular matching left a face without partner
    pub unmatched: usize,
    /// a face whose third vertex lies on the edge's line
    pub degenerate: usize,
    /// paired edges where a pair is not two angular neighbours (one solid sector inside another)
    pub nested: usize,
}

/// What [`cut_nonmanifold`] did (`CleanParams::cut_nonmanifold`), on the welded input.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct NonmanifoldCutStats {
    /// edges with more than two faces in the welded input
    pub nonmanifold_edges_in: usize,
    /// faces dropped because an earlier face has the same three vertices in the same winding (a doubled face)
    pub same_winding_duplicates_dropped: usize,
    /// face pairs with the same three vertices in opposite winding (two sheets touching at a triangle); both kept
    pub opposite_duplicate_pairs: usize,
    /// non-manifold edges whose faces were paired (cut into manifold edges)
    pub edges_paired: usize,
    /// non-manifold edges whose faces could not be paired (odd count, or the windings do not alternate around the
    /// edge): left to the manifold sanitize as before
    pub edges_unpaired: usize,
    /// vertex copies added (same position)
    pub vertices_split: usize,
    /// why edges stayed unpaired (and nested pairings)
    pub reasons: CutReasons,
    /// edges with more than two faces after the cut (by vertex index)
    pub nonmanifold_edges_after: usize,
}

/// FYM-C2: the WATERTIGHT RULE on the default path. When the welded input is watertight and the result of the
/// passes is not, `clean` runs once more from the same welded input with [`CleanParams::orient_closed`] and keeps
/// that result only if it is watertight (else the first result stays, and this record says so). A result that was
/// watertight is never touched, so the retry only ever replaces a result that broke the rule.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ClosedRetryStats {
    /// the first result's topology (position-welded, `watertight::topo_summary`)
    pub first_boundary_edges: usize,
    pub first_nonmanifold_edges: usize,
    pub first_inconsistent_edges: usize,
    pub first_nonpositive_volume_components: usize,
    pub first_faces: usize,
    pub retry_boundary_edges: usize,
    pub retry_nonmanifold_edges: usize,
    pub retry_inconsistent_edges: usize,
    pub retry_nonpositive_volume_components: usize,
    pub retry_watertight: bool,
    /// the retry's result is the output (it is watertight)
    pub accepted: bool,
    pub first_seconds: f64,
    pub retry_seconds: f64,
}

/// What [`restore_closing_regions`] did (`CleanParams::keep_closed`).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct KeepClosedStats {
    /// the welded input is a closed manifold (every edge used by exactly two faces)
    pub input_watertight: bool,
    /// boundary edges of the passes' output (before the restore)
    pub boundary_edges_before: usize,
    /// boundary edges after the restore
    pub boundary_edges_after: usize,
    /// open loops (vertex-connected boundary edge sets) before / after
    pub loops_before: usize,
    pub loops_after: usize,
    /// dropped regions put back
    pub restored_regions: usize,
    /// of them, put back reversed (the kept faces around them were flipped)
    pub flipped_regions: usize,
    pub restored_faces: usize,
    /// dropped regions that touch an open loop but were not put back (their border also runs along kept or filled
    /// faces, or their own edges are used by the output, or their orientation is mixed)
    pub refused_regions: usize,
    /// the output is a closed manifold after the restore (and the seal pass)
    pub output_watertight: bool,
    /// boundary edges after the seal-only pass that runs when the restore left open edges
    pub seal_pass_boundary_edges: Option<usize>,
}

// ------------------------------------------------------------------------------------------------ hashing
#[inline]
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Weld by rounding positions to a grid of cell `w` (T210's rule: same rounded cell = same vertex).
/// Returns (positions, triangles); vertex ids in order of first appearance.
pub fn weld_grid(m: &TriMesh, w: f64) -> (Vec<V3>, Vec<[u32; 3]>) {
    let n = m.n_verts();
    let cell = |x: f64| -> f64 {
        let q = if w > 0.0 {
            let s = x / w;
            if s.is_finite() { s.round() } else { x }
        } else {
            x
        };
        if q == 0.0 { 0.0 } else { q }
    };
    let keys: Vec<[f64; 3]> = m.positions.par_iter().map(|p| p.map(cell)).collect();
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.par_sort_unstable_by(|&a, &b| {
        let (ka, kb) = (&keys[a as usize], &keys[b as usize]);
        ka[0]
            .total_cmp(&kb[0])
            .then(ka[1].total_cmp(&kb[1]))
            .then(ka[2].total_cmp(&kb[2]))
            .then(a.cmp(&b))
    });
    // representative = the first original index of each run
    let mut rep = vec![0u32; n];
    let mut s = 0;
    while s < n {
        let mut e = s + 1;
        while e < n
            && keys[idx[e] as usize]
                .iter()
                .zip(&keys[idx[s] as usize])
                .all(|(x, y)| x.to_bits() == y.to_bits())
        {
            e += 1;
        }
        let r = idx[s];
        for &i in &idx[s..e] {
            rep[i as usize] = r;
        }
        s = e;
    }
    drop(idx);
    drop(keys);
    let mut newid = vec![u32::MAX; n];
    let mut pos = Vec::new();
    for &r in &rep {
        let r = r as usize;
        if newid[r] == u32::MAX {
            newid[r] = pos.len() as u32;
            pos.push(m.positions[r]);
        }
    }
    let tris = m.triangles.par_iter().map(|t| t.map(|v| newid[rep[v as usize] as usize])).collect();
    (pos, tris)
}

/// Exact bit-equality weld (order of first appearance kept), used as fallback when `keep_closed` is on and
/// `weld_grid` would collapse a watertight thin solid whose thickness is below `CleanParams::weld` (FYM-GM1v).
fn weld_exact(m: &TriMesh) -> (Vec<V3>, Vec<[u32; 3]>) {
    let bits = |x: f64| if x == 0.0 { 0u64 } else { x.to_bits() };
    let mut ids: HashMap<[u64; 3], u32> = HashMap::with_capacity(m.n_verts());
    let mut pos: Vec<V3> = Vec::with_capacity(m.n_verts());
    let remap: Vec<u32> = m
        .positions
        .iter()
        .map(|p| {
            *ids.entry([bits(p[0]), bits(p[1]), bits(p[2])]).or_insert_with(|| {
                pos.push(*p);
                (pos.len() - 1) as u32
            })
        })
        .collect();
    let tris = m.triangles.iter().map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]]).collect();
    (pos, tris)
}

fn weld_for_clean(input: &TriMesh, p: &CleanParams) -> (Vec<V3>, Vec<[u32; 3]>) {
    let (pos, tris) = weld_grid(input, p.weld);
    if p.keep_closed
        && crate::watertight::topo_summary(input).watertight
        && !crate::watertight::topo_summary(&TriMesh::new(pos.clone(), tris.clone())).watertight
    {
        return weld_exact(input);
    }
    (pos, tris)
}

// ------------------------------------------------------------------------------------------------ rays
struct DirSet {
    d: Vec<V3>,
}

impl DirSet {
    /// k stratified uniform-hemisphere directions (local frame, z = normal), jittered by a hash of (seed, k, salt).
    fn new(k: usize, seed: u64, salt: u64) -> Self {
        if k == 0 {
            return DirSet { d: Vec::new() };
        }
        let a = (k as f64).sqrt().ceil() as usize;
        let rows = k.div_ceil(a);
        let base = splitmix(splitmix(seed ^ (k as u64).wrapping_mul(0x1000_0001)) ^ salt.wrapping_mul(0x9E37));
        let u01 = |h: u64| (h >> 11) as f64 / (1u64 << 53) as f64;
        let d = (0..k)
            .map(|i| {
                let h1 = splitmix(base ^ (2 * i as u64));
                let h2 = splitmix(base ^ (2 * i as u64 + 1));
                let z = ((i % a) as f64 + u01(h1)) / a as f64;
                let ph = ((i / a) as f64 + u01(h2)) / rows as f64 * std::f64::consts::TAU;
                let r = (1.0 - z * z).max(0.0).sqrt();
                [r * ph.cos(), r * ph.sin(), z]
            })
            .collect();
        DirSet { d }
    }
}

#[inline]
fn frame(n: V3) -> (V3, V3) {
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t = normalize(cross(n, a));
    let b = cross(n, t);
    (t, b)
}

struct Scene<'a> {
    bvh: &'a Bvh,
    pos: &'a [V3],
    tris: &'a [[u32; 3]],
    fkey: &'a [u64],
    eps: f64,
    /// [`degen_area`] of `pos`
    min_area: f64,
    /// FYM-C3: node parents for the hinted occlusion walk
    par: Option<&'a crate::bvh::BvhParents>,
    /// FYM-PERF350: the 8-wide form of `bvh`, used instead of `par` when present (both `None`: the plain walk; same
    /// booleans whichever walk runs)
    wide: Option<&'a crate::bvh::WideBvh>,
}

impl Scene<'_> {
    /// Unit normal and centroid of face f, recomputed on demand (bit-identical to the old per-pass arrays).
    #[inline]
    fn nc(&self, f: usize) -> (V3, V3) {
        let (n, c, _) = face_nc(self.pos, self.tris[f], self.min_area);
        (n, c)
    }
    /// Does any of the set's rays from face f (side +1 / -1) escape to infinity?
    fn escapes(&self, f: usize, side: f64, set: &DirSet, salt: u64) -> bool {
        self.escapes_first(f, side, set, salt, NO_RAY).0
    }
    /// [`Scene::escapes`] plus the index of the escaping ray found (`NO_RAY`: none). FYM-C3 (exact speed-ups; the
    /// boolean is "any ray of the set escapes", which does not depend on the order the rays are tried in):
    /// `first` (an index into the set, e.g. the ray that escaped for this face in an earlier pass) is tried first;
    /// every occlusion test passes the last blocked ray's BVH leaf as a hint ([`crate::bvh::Bvh::occluded_wide`]).
    fn escapes_first(&self, f: usize, side: f64, set: &DirSet, salt: u64, first: u8) -> (bool, u8) {
        let (nf, cf) = self.nc(f);
        let n = scale(nf, side);
        let (t0, b0) = frame(n);
        let u = (self.fkey[f] >> 40) as f64 / (1u64 << 24) as f64 + 0.618_033_988_7 * salt as f64;
        let ang = u.fract() * std::f64::consts::TAU;
        let (ca, sa) = (ang.cos(), ang.sin());
        let t = add(scale(t0, ca), scale(b0, sa));
        let b = sub(scale(b0, ca), scale(t0, sa));
        let eff_eps = self.eps.max(cf[0].abs().max(cf[1].abs()).max(cf[2].abs()) * (64.0 * f64::EPSILON));
        let o = add(cf, scale(n, eff_eps));
        let mut hint = u32::MAX;
        let up = ray_hint_up();
        let mut blocked = |l: &V3| -> bool {
            let d = add(add(scale(t, l[0]), scale(b, l[1])), scale(n, l[2]));
            match (self.wide, self.par) {
                (Some(wide), _) => self.bvh.occluded_wide(wide, o, d, &mut hint),
                (None, Some(par)) => self.bvh.occluded_hinted(par, o, d, &mut hint, up),
                (None, None) => self.bvh.occluded(o, d, 0.0, f64::INFINITY),
            }
        };
        let fi = first as usize;
        if fi < set.d.len() && !blocked(&set.d[fi]) {
            return (true, first);
        }
        for (i, l) in set.d.iter().enumerate() {
            if i == fi {
                continue;
            }
            if !blocked(l) {
                return (true, i.min(254) as u8);
            }
        }
        (false, NO_RAY)
    }
    fn first_hit(&self, o: V3, d: V3, tmax: f64) -> Option<u32> {
        self.bvh.first_hit(o, d, 0.0, tmax).map(|h| h.prim)
    }
}

// ------------------------------------------------------------------------------------------------ one pass
/// FYM-C3: "no escaping ray" in [`Scene::escapes_first`] / [`EscapeMemo`].
const NO_RAY: u8 = 255;

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|s| s.trim().parse().ok())
}

/// FYM-C3 / FYM-PERF350 speed switches (measurement aids; none of them changes an output byte):
/// `FYMESHER_CLEAN_RAY_HINT=0` walks the binary BVH plainly from the root for every ray,
/// `FYMESHER_CLEAN_RAY_WIDE=0` walks it with the hinted binary walk instead of the 8-wide form
/// (`FYMESHER_CLEAN_RAY_HINT_UP=<n>`: how many levels above the blocking leaf that walk's hint sits, default 4),
/// `FYMESHER_CLEAN_ESCAPE_MEMO=0` turns the per-face escape memo of later passes off.
fn ray_hint_up() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_u32("FYMESHER_CLEAN_RAY_HINT_UP").unwrap_or(4).min(64))
}
fn ray_hint_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_u32("FYMESHER_CLEAN_RAY_HINT") != Some(0))
}
fn ray_wide_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_u32("FYMESHER_CLEAN_RAY_WIDE") != Some(0))
}
fn escape_memo_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_u32("FYMESHER_CLEAN_ESCAPE_MEMO") != Some(0))
}

/// FYM-C3 (C2's exact-reuse idea): per face key (the order-free key of the face's quantised welded corners, which also
/// seeds the face's ray frame) the index of the ray that escaped in the visibility stage of an earlier pass:
/// `[k1 front, k1 back, k2 front, k2 back]`, [`NO_RAY`] = none. A later pass tries that ray first; "any ray
/// escapes" is the same boolean whichever ray is tried first, so the memo changes only the time.
#[derive(Default)]
pub(crate) struct EscapeMemo {
    /// sorted by key (FYM-C3b: a sorted vector, 16 bytes per entry, instead of a hash map)
    map: Vec<(u64, [u8; 4])>,
}

#[cfg(test)]
thread_local! {
    /// FYM-FIX318: what the escape memo still holds after each pass (entries of capacity).
    static MEMO_CAPACITIES: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

const WHY_DROPPED: u8 = 0;
const WHY_VIS: u8 = 1;
const WHY_K3: u8 = 2;
const WHY_PARTNER: u8 = 3;
const WHY_PATCH: u8 = 4;
const WHY_FILL: u8 = 5;

struct PassOut {
    tris: Vec<[u32; 3]>,
    why: Vec<u8>,
    /// Populated only when `track_src` is true (`attrs.is_some()`): `Some((src_face, flipped))` or `None` for fills.
    src: Vec<Option<(u32, bool)>>,
    stats: PassStats,
}

/// FYM-C2: per face, whether its edge-connected component (non-degenerate faces, `et` built over them) is a closed,
/// consistently oriented 2-manifold of positive signed volume (every edge: exactly two faces, opposite directions).
fn closed_component_faces(pos: &[V3], tris: &[[u32; 3]], et: &EdgeTable, degen: &[bool]) -> Vec<bool> {
    let m = tris.len();
    let (lab, sizes) = edges::face_components(tris, et, |f| !degen[f]);
    let mut ok = vec![true; sizes.len()];
    for e in 0..et.len() {
        let s = et.incidences(e);
        let good = s.len() == 2 && EdgeTable::forward(tris, s[0]) != EdgeTable::forward(tris, s[1]);
        if !good {
            for &i in s {
                let l = lab[(i >> 2) as usize];
                if l != u32::MAX {
                    ok[l as usize] = false;
                }
            }
        }
    }
    let (lo, hi) = bbox_of(pos);
    let org = mid(lo, hi);
    let mut vol = vec![0.0f64; sizes.len()];
    for f in 0..m {
        let l = lab[f];
        if l != u32::MAX {
            let t = tris[f];
            let (a, b, c) = (sub(pos[t[0] as usize], org), sub(pos[t[1] as usize], org), sub(pos[t[2] as usize], org));
            vol[l as usize] += dot(a, cross(b, c));
        }
    }
    (0..m).map(|f| lab[f] != u32::MAX && ok[lab[f] as usize] && vol[lab[f] as usize] > 0.0).collect()
}

/// FYM-FIX211: `|cross|` below which a face of the mesh with vertices `pos` is degenerate: `1e-14`, scaled by the
/// squared bbox diagonal when that is below 1, so a small mesh is not degenerate as a whole.
pub(crate) fn degen_area(pos: &[V3]) -> f64 {
    let (lo, hi) = bbox_of(pos);
    let d = dist(lo, hi);
    1e-14 * (d * d).min(1.0)
}

/// Normal (zero when degenerate), centroid and the degenerate flag of one face. One expression for every reader.
/// `min_area` is [`degen_area`] of `pos`.
#[inline]
pub(crate) fn face_nc(pos: &[V3], t: [u32; 3], min_area: f64) -> (V3, V3, bool) {
    let (a, b, cc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
    let cr = tri_normal_raw(a, b, cc);
    let ar = norm(cr);
    let dg = ar < min_area || ar == 0.0 || t[0] == t[1] || t[1] == t[2] || t[0] == t[2];
    let nn = if dg { [0.0; 3] } else { scale(cr, 1.0 / ar) };
    (nn, scale(add(add(a, b), cc), 1.0 / 3.0), dg)
}

/// Edges with exactly one incident face passing `use_face` (= `edges::boundary_count` over the same mask,
/// given a table built over a superset of the masked faces).
fn boundary_over(et: &EdgeTable, use_face: impl Fn(usize) -> bool + Sync) -> usize {
    (0..et.len())
        .into_par_iter()
        .filter(|&e| et.incidences(e).iter().filter(|&&i| use_face((i >> 2) as usize)).count() == 1)
        .count()
}

fn oriented(t: [u32; 3], flip: bool) -> [u32; 3] {
    if flip {
        [t[0], t[2], t[1]]
    } else {
        t
    }
}

/// FYM-GM3: what [`proxy_deep_hidden`] did in one pass.
#[derive(Clone, Debug, Default, Serialize)]
pub struct VisProxyStats {
    pub proxy_faces: usize,
    pub error_bound: f64,
    pub proxy_hidden: usize,
    pub proxy_deep_hidden: usize,
    /// pass-input faces dropped on the proxy's verdict (no rays of their own)
    pub transferred: usize,
    pub seconds: f64,
}

/// FYM-GM3 (`CleanParams::vis_proxy_above`): the visibility test on a vertex-clustering proxy of the pass input
/// ([`crate::prepass::cluster_decimate`], Lindstrom 2000), the same direction sets and `eps`; a proxy face is DEEP
/// hidden when it and every face within two vertex rings is seen from neither side. The verdict goes back to a pass
/// face whose centroid's closest proxy face is deep hidden and lies within 2 x the clustering error bound (+ eps).
/// Returns one flag per pass face (true = drop without casting rays).
fn proxy_deep_hidden(pos: &[V3], tris: &[[u32; 3]], degen: &[bool], p: &CleanParams, s1: &DirSet, s2: &DirSet) -> (Vec<bool>, VisProxyStats) {
    let t0 = Instant::now();
    let m = tris.len();
    let mut st = VisProxyStats::default();
    crate::progress::stage("clean.visibility_proxy");
    let src = TriMesh::new(pos.to_vec(), (0..m).filter(|&f| !degen[f]).map(|f| tris[f]).collect());
    // rays only: no manifold repair (its half-size re-clustering kept a rough 8 M input at 3 M proxy faces)
    let cp = crate::prepass::ClusterParams {
        target_faces: p.vis_proxy_faces.max(1),
        input_closed: false,
        keep_manifold: false,
        ..Default::default()
    };
    let Ok((proxy, rep)) = crate::prepass::cluster_decimate(&src, &cp) else { return (vec![false; m], st) };
    drop(src);
    st.proxy_faces = proxy.n_faces();
    st.error_bound = rep.error_bound;
    if proxy.n_faces() == 0 || !rep.error_bound.is_finite() {
        return (vec![false; m], st);
    }
    // proxy scene: the same face keys from quantised positions (the same ray jitter rule)
    let vhash: Vec<u64> = proxy
        .positions
        .par_iter()
        .map(|q| {
            let qi = q.map(|x| {
                let r = if p.weld > 0.0 { (x / p.weld).round() } else { x };
                if r.is_finite() && r >= i64::MIN as f64 && r < i64::MAX as f64 {
                    (r as i64) as u64
                } else {
                    r.to_bits()
                }
            });
            splitmix(splitmix(splitmix(qi[0]) ^ qi[1]) ^ qi[2])
        })
        .collect();
    let pk: Vec<u64> = proxy
        .triangles
        .iter()
        .map(|t| splitmix(vhash[t[0] as usize].wrapping_add(vhash[t[1] as usize]).wrapping_add(vhash[t[2] as usize])))
        .collect();
    drop(vhash);
    let np = proxy.n_faces();
    let nv = proxy.n_verts();
    let pbvh = Bvh::from_parts(proxy.positions, proxy.triangles);
    let (ppos, ptris) = (pbvh.positions(), pbvh.tris());
    let psc = Scene { bvh: &pbvh, pos: ppos, tris: ptris, fkey: &pk, eps: p.eps, min_area: degen_area(ppos), par: None, wide: None };
    let porder: Vec<u32> = (0..np as u32).collect();
    let hidden: Vec<bool> = par_map_ticked(&porder, |g| {
        let g = g as usize;
        if face_nc(ppos, ptris[g], psc.min_area).2 {
            return false;
        }
        let side = |sd: f64| psc.escapes(g, sd, s1, 0) || (p.k2 > 0 && psc.escapes(g, sd, s2, 0));
        !side(1.0) && !side(-1.0)
    });
    st.proxy_hidden = hidden.iter().filter(|&&h| h).count();
    // deep: hidden and no visible face within two vertex rings (a vertex is "seen" when a non-hidden face uses it)
    let mut seen = vec![false; nv];
    for (g, t) in ptris.iter().enumerate() {
        if !hidden[g] {
            for &v in t {
                seen[v as usize] = true;
            }
        }
    }
    for _ring in 0..2 {
        let mut grow = seen.clone();
        for t in ptris {
            if t.iter().any(|&v| seen[v as usize]) {
                for &v in t {
                    grow[v as usize] = true;
                }
            }
        }
        seen = grow;
    }
    let deep: Vec<bool> = ptris.iter().enumerate().map(|(g, t)| hidden[g] && !t.iter().any(|&v| seen[v as usize])).collect();
    drop(seen);
    st.proxy_deep_hidden = deep.iter().filter(|&&d| d).count();
    let r2 = (2.0 * st.error_bound + p.eps).powi(2);
    crate::progress::stage("clean.visibility_transfer");
    let order: Vec<u32> = (0..m as u32).collect();
    let out: Vec<bool> = par_map_ticked(&order, |f| {
        let f = f as usize;
        if degen[f] || st.proxy_deep_hidden == 0 {
            return false;
        }
        let c = face_nc(pos, tris[f], 0.0).1; // centroid only
        match pbvh.closest(c) {
            Some(h) => h.dist2 <= r2 && deep[h.prim as usize],
            None => false,
        }
    });
    st.transferred = out.iter().filter(|&&d| d).count();
    st.seconds = t0.elapsed().as_secs_f64();
    (out, st)
}

/// FYM-GM3: `order.par_iter().map(f).collect()` in fixed chunks with a progress tick (and cancel checkpoint) per chunk;
/// the same values in the same order as the plain parallel map.
fn par_map_ticked<T: Send + Clone + Default>(order: &[u32], f: impl Fn(u32) -> T + Sync + Send) -> Vec<T> {
    const CH: usize = 1 << 15;
    let total = order.len().div_ceil(CH);
    let done = std::sync::atomic::AtomicUsize::new(0);
    // FYM-FIX318 (memory): one preallocated result, filled in place (a parallel collect holds every chunk and then
    // the concatenation)
    let mut out = vec![T::default(); order.len()];
    out.par_chunks_mut(CH).zip(order.par_chunks(CH)).for_each(|(o, ch)| {
        for (o, &x) in o.iter_mut().zip(ch) {
            *o = f(x);
        }
        crate::progress::tick(done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1, total);
    });
    out
}

/// FYM-LOD351 progress: the segment of a pass that starts now; its fraction is unknown until its loop ticks.
fn enter(name: &str) {
    if crate::progress::enabled() {
        crate::progress::stage(&format!("clean.{name}"));
        crate::progress::working();
    } else {
        crate::progress::checkpoint();
    }
}

fn clean_pass(
    pos_in: &mut Vec<V3>,
    tris_in: &mut Vec<[u32; 3]>,
    p: &CleanParams,
    log: &dyn Fn(&str),
    track_src: bool,
    memo: Option<&mut EscapeMemo>,
    // FYM-FIX318: with a memo, `Some(k)` = keep none for a later pass if at most `k` faces fail this pass's first
    // visibility stage (`usize::MAX`: the last pass by count); `None` = a later pass follows
    memo_last_at: Option<usize>,
) -> PassOut {
    let (pos, tris): (&[V3], &[[u32; 3]]) = (pos_in, tris_in);
    let t_start = Instant::now();
    let mut secs = std::collections::BTreeMap::new();
    // `lap` closes a timed segment (report `seconds`); progress names a segment when it STARTS ([`enter`])
    let mut lap = |name: &str| {
        crate::progress::checkpoint();
        secs.insert(name.to_string(), (t_start.elapsed().as_secs_f64() * 100.0).round() / 100.0);
    };
    let m = tris.len();
    let mut st = PassStats { tris_in: m, ..Default::default() };
    enter("scene");
    // --- normals, centroids, degenerate + duplicate faces
    let min_area = degen_area(pos);
    let mut degen: Vec<bool> = tris.par_iter().map(|t| face_nc(pos, *t, min_area).2).collect();
    st.degenerate = degen.iter().filter(|x| **x).count();
    {
        // duplicates: same vertex set (either orientation): keep the first
        let mut sk: Vec<([u32; 3], u32)> = (0..m)
            .filter(|&f| !degen[f])
            .map(|f| {
                let mut s = tris[f];
                s.sort_unstable();
                (s, f as u32)
            })
            .collect();
        sk.par_sort_unstable();
        for w in sk.windows(2) {
            // FYM-A11 (`cut_nonmanifold`): doubled faces went before the passes; a pair left here has opposite
            // windings (two sheets the cut could not separate) and both faces are needed to keep the input closed
            if w[0].0 == w[1].0 && !p.cut_nonmanifold {
                degen[w[1].1 as usize] = true;
                st.duplicate += 1;
            }
        }
    }
    // --- face keys from quantised welded positions (order-free): the same rays in a second run
    let vhash: Vec<u64> = pos
        .par_iter()
        .map(|q| {
            let qi = q.map(|x| {
                let r = if p.weld > 0.0 { (x / p.weld).round() } else { x };
                if r.is_finite() && r >= i64::MIN as f64 && r < i64::MAX as f64 {
                    (r as i64) as u64
                } else {
                    r.to_bits()
                }
            });
            splitmix(splitmix(splitmix(qi[0]) ^ qi[1]) ^ qi[2])
        })
        .collect();
    let fkey: Vec<u64> = tris
        .par_iter()
        .map(|t| splitmix(vhash[t[0] as usize].wrapping_add(vhash[t[1] as usize]).wrapping_add(vhash[t[2] as usize])))
        .collect();
    drop(vhash);
    // one edge table over the non-degenerate faces serves every boundary count and the neighbour table
    let base = EdgeTable::build_masked(tris, |f| !degen[f]);
    // the BVH takes the pass's positions and triangles (FYM-G7: no second copy); every later read goes through it
    // and `into_parts` hands both vectors back after the seal
    let bvh = Bvh::from_parts(std::mem::take(pos_in), std::mem::take(tris_in));
    let (pos, tris): (&[V3], &[[u32; 3]]) = (bvh.positions(), bvh.tris());
    let fast = p.min_escapes > 0 && ray_hint_on();
    let wide = if fast && ray_wide_on() { bvh.wide() } else { None };
    let par = (fast && wide.is_none()).then(|| bvh.parents());
    let sc = Scene { bvh: &bvh, pos, tris, fkey: &fkey, eps: p.eps, min_area, par: par.as_ref(), wide: wide.as_ref() };
    lap("scene");
    enter("visibility_k1");
    log(&format!("scene built: {} faces, bvh {:.0} MB", m, sc.bvh.heap_bytes() as f64 / 1e6));
    st.boundary_edges_before = boundary_over(&base, |f| !degen[f]);
    // --- visibility (min_escapes = 1: a face is seen from a side when one ray escapes; 0 = keep all non-degenerate)
    assert!(p.min_escapes <= 1, "min_escapes > 1 is not implemented (T210 default is 1)");
    let vis: Vec<(bool, bool)> = if p.min_escapes == 0 {
        let v: Vec<(bool, bool)> = (0..m).map(|f| if degen[f] { (false, false) } else { (true, true) }).collect();
        st.visible_after_k1 = v.iter().filter(|x| x.0 || x.1).count();
        lap("visibility_k1");
        v
    } else {
        let s1 = DirSet::new(p.k1, p.seed, 0);
        let s2 = DirSet::new(p.k2, p.seed, 0);
        // faces in Morton order of their centroids: neighbouring rays in one thread walk the same BVH nodes
        let order = morton_order(m, &|f| face_nc(pos, tris[f], 0.0).1);
        let scatter = |vals: Vec<(bool, bool)>| -> Vec<(bool, bool)> {
            let mut out = vec![(false, false); m];
            for (i, &f) in order.iter().enumerate() {
                out[f as usize] = vals[i];
            }
            out
        };
        // FYM-GM3: deep-hidden verdicts transferred from a pre-pass proxy (opt-in, big inputs only)
        let deep: Vec<bool> = if p.vis_proxy_above > 0 && m > p.vis_proxy_above {
            let (d, ps) = proxy_deep_hidden(pos, tris, &degen, p, &s1, &s2);
            log(&format!(
                "visibility proxy: {} -> {} faces, error bound {:.3e}, {} proxy faces deep hidden, {} faces transferred",
                m, ps.proxy_faces, ps.error_bound, ps.proxy_deep_hidden, ps.transferred
            ));
            st.vis_proxy = Some(ps);
            enter("visibility_k1");
            d
        } else {
            Vec::new()
        };
        let is_deep = |f: usize| !deep.is_empty() && deep[f];
        let mem = |f: usize| -> [u8; 4] {
            memo.as_ref()
                .and_then(|mm| mm.map.binary_search_by_key(&fkey[f], |e| e.0).ok().map(|i| mm.map[i].1))
                .unwrap_or([NO_RAY; 4])
        };
        let r1: Vec<((bool, bool), [u8; 2])> = par_map_ticked(&order, |f| {
                let f = f as usize;
                if degen[f] || is_deep(f) {
                    ((false, false), [NO_RAY; 2])
                } else {
                    let h = mem(f);
                    let (a, ia) = sc.escapes_first(f, 1.0, &s1, 0, h[0]);
                    let (b, ib) = sc.escapes_first(f, -1.0, &s1, 0, h[1]);
                    ((a, b), [ia, ib])
                }
            });
        // FYM-FIX318 (memory): the last pass reads the memo and keeps none. "Last" is exact for the last pass by
        // count and a prediction for an early stop; a wrong prediction only costs the next pass its ray order.
        let keep_memo = memo.is_some()
            && memo_last_at.is_none_or(|k| {
                k != usize::MAX
                    && r1.iter().zip(&order).filter(|(r, &f)| degen[f as usize] || !(r.0 .0 || r.0 .1)).count() > k
            });
        let mut first_esc: Vec<[u8; 4]> = if keep_memo { vec![[NO_RAY; 4]; m] } else { Vec::new() };
        if keep_memo {
            for (i, &f) in order.iter().enumerate() {
                first_esc[f as usize][0] = r1[i].1[0];
                first_esc[f as usize][1] = r1[i].1[1];
            }
        }
        let vis1: Vec<(bool, bool)> = scatter(r1.into_iter().map(|x| x.0).collect());
        st.visible_after_k1 = vis1.iter().filter(|v| v.0 || v.1).count();
        lap("visibility_k1");
        enter("visibility_k2");
        let r2: Vec<((bool, bool), [u8; 2])> = par_map_ticked(&order, |f| {
                let f = f as usize;
                let (a, b) = vis1[f];
                if degen[f] || a || b || p.k2 == 0 || is_deep(f) {
                    ((a, b), [NO_RAY; 2])
                } else {
                    let h = mem(f);
                    let (a, ia) = sc.escapes_first(f, 1.0, &s2, 0, h[2]);
                    let (b, ib) = sc.escapes_first(f, -1.0, &s2, 0, h[3]);
                    ((a, b), [ia, ib])
                }
            });
        if let Some(mm) = memo {
            if keep_memo {
                for (i, &f) in order.iter().enumerate() {
                    first_esc[f as usize][2] = r2[i].1[0];
                    first_esc[f as usize][3] = r2[i].1[1];
                }
                mm.map.clear();
                for (f, e) in first_esc.iter().enumerate() {
                    // FYM-C3b (memory): an entry of only "ray 0" / "none" changes nothing (a missing entry tries ray 0
                    // first, as the plain order does), so it is not stored
                    if e.iter().any(|&x| x != 0 && x != NO_RAY) && !degen[f] {
                        mm.map.push((fkey[f], *e));
                    }
                }
                // duplicate keys (faces on the same welded corners): any one entry is as good (it only orders the rays)
                mm.map.sort_by_key(|e| e.0);
                mm.map.dedup_by_key(|e| e.0);
                mm.map.shrink_to_fit();
            } else {
                mm.map = Vec::new();
            }
        }
        scatter(r2.into_iter().map(|x| x.0).collect())
    };
    let mut keep: Vec<bool> = (0..m).map(|f| !degen[f] && (vis[f].0 || vis[f].1)).collect();
    // FYM-C2 `orient_closed`: faces of closed, consistently oriented, positive-volume components keep their input
    // orientation (empty = off)
    let lock: Vec<bool> = if p.orient_closed { closed_component_faces(pos, tris, &base, &degen) } else { Vec::new() };
    let locked = |f: usize| !lock.is_empty() && lock[f];
    let mut flip: Vec<bool> = (0..m).map(|f| keep[f] && vis[f].1 && !vis[f].0 && !locked(f)).collect();
    // orientation evidence: seen from exactly one side = strong (the orientation is known); both = ambiguous
    let mut strong: Vec<bool> = (0..m).map(|f| keep[f] && (vis[f].0 != vis[f].1 || locked(f))).collect();
    drop(vis);
    let mut why: Vec<u8> = keep.iter().map(|&k| if k { WHY_VIS } else { WHY_DROPPED }).collect();
    st.kept_after_visibility = keep.iter().filter(|x| **x).count();
    st.back_only_flipped = flip.iter().filter(|x| **x).count();
    st.boundary_edges_after_drop = boundary_over(&base, |f| keep[f] && !degen[f]);
    lap("visibility");
    log(&format!(
        "visibility: kept {} of {} ({} flipped), boundary edges after drop {}",
        st.kept_after_visibility, m, st.back_only_flipped, st.boundary_edges_after_drop
    ));
    // --- strip confetti: non-largest vertex-connected components with signed volume <= 0 or <= strip_max_tris
    if p.strip {
        enter("strip");
        let (lab, sizes) = edges::face_components_by_vertex(tris, pos.len(), |f| keep[f]);
        let (lo, hi) = bbox_of(pos);
        let org = mid(lo, hi);
        let mut vol = vec![0.0f64; sizes.len()];
        for f in 0..m {
            if keep[f] {
                let t = oriented(tris[f], flip[f]);
                let (a, b, cc) = (sub(pos[t[0] as usize], org), sub(pos[t[1] as usize], org), sub(pos[t[2] as usize], org));
                vol[lab[f] as usize] += dot(a, cross(b, cc)) / 6.0;
            }
        }
        let bad: Vec<bool> =
            (0..sizes.len()).map(|l| l > 0 && (vol[l] <= 0.0 || sizes[l] <= p.strip_max_tris)).collect();
        st.strip_components = sizes.len();
        st.stripped_components = bad.iter().filter(|x| **x).count();
        for f in 0..m {
            if keep[f] && bad[lab[f] as usize] {
                keep[f] = false;
                flip[f] = false;
                why[f] = WHY_DROPPED;
                st.stripped_tris += 1;
            }
        }
        st.boundary_edges_after_strip = boundary_over(&base, |f| keep[f] && !degen[f]);
        log(&format!("strip: {} components, {} stripped ({} tris)", sizes.len(), st.stripped_components, st.stripped_tris));
    }
    lap("strip");
    // --- repairs
    let nb: Vec<[u32; 3]> = if p.repair_k3 || p.repair_partner || p.repair_patches {
        base.face_neighbours(m)
    } else {
        Vec::new()
    };
    let front_of = |keep: &[bool]| -> Vec<u32> {
        (0..m as u32)
            .into_par_iter()
            .filter(|&f| {
                let f = f as usize;
                !keep[f] && !degen[f] && nb[f].iter().any(|&g| g != u32::MAX && keep[g as usize])
            })
            .collect()
    };
    if p.repair_k3 && p.k3 > 0 {
        enter("repair_k3");
        let mut tests = vec![0u8; m];
        let mut sets: HashMap<u8, DirSet> = HashMap::new();
        for _ in 0..p.k3_rounds {
            let fi = front_of(&keep);
            if fi.is_empty() {
                break;
            }
            for &f in &fi {
                let g = tests[f as usize];
                sets.entry(g).or_insert_with(|| DirSet::new(p.k3, p.seed, 1 + g as u64));
            }
            let res: Vec<(bool, bool)> = fi
                .par_iter()
                .map(|&f| {
                    let g = tests[f as usize];
                    let set = &sets[&g];
                    let salt = 1 + g as u64;
                    let a = sc.escapes(f as usize, 1.0, set, salt);
                    let b = sc.escapes(f as usize, -1.0, set, salt);
                    (a, b)
                })
                .collect();
            let mut added = 0;
            for (i, &f) in fi.iter().enumerate() {
                let f = f as usize;
                tests[f] = tests[f].saturating_add(1);
                let (a, b) = res[i];
                if a || b {
                    keep[f] = true;
                    flip[f] = b && !a && !locked(f);
                    strong[f] = a != b || locked(f);
                    why[f] = WHY_K3;
                    added += 1;
                }
            }
            st.k3_added_per_round.push(added);
            if added == 0 {
                break;
            }
        }
        st.boundary_edges_after_k3 = boundary_over(&base, |f| keep[f] && !degen[f]);
    }
    lap("repair_k3");
    if p.repair_partner {
        enter("repair_partner");
        for _ in 0..p.partner_rounds {
            let fi = front_of(&keep);
            if fi.is_empty() {
                break;
            }
            let cand: Vec<bool> = fi
                .par_iter()
                .map(|&f| {
                    let f = f as usize;
                    let (nn, cf) = sc.nc(f);
                    let back = sc.first_hit(sub(cf, scale(nn, p.eps)), scale(nn, -1.0), p.slab_max);
                    if back.is_some_and(|h| keep[h as usize]) {
                        return false; // inner skin behind a kept outer face
                    }
                    let Some(h) = sc.first_hit(add(cf, scale(nn, p.eps)), nn, p.slab_max) else { return false };
                    let h = h as usize;
                    let sgn = if flip[h] { -1.0 } else { 1.0 };
                    let (nh, ch) = sc.nc(h);
                    if dot(nh, nn) * sgn >= 0.0 {
                        return false; // not facing it
                    }
                    if !keep[h] {
                        // guard: the facing face must not be a hidden inner skin (kept face right behind it)
                        if sc.first_hit(sub(ch, scale(nh, p.eps)), scale(nh, -1.0), p.slab_max).is_some_and(|g| keep[g as usize]) {
                            return false;
                        }
                    }
                    true
                })
                .collect();
            let mut added = 0;
            for (i, &f) in fi.iter().enumerate() {
                if cand[i] {
                    let f = f as usize;
                    keep[f] = true;
                    flip[f] = false;
                    why[f] = WHY_PARTNER;
                    added += 1;
                }
            }
            st.partner_added_per_round.push(added);
            if added == 0 {
                break;
            }
        }
        st.boundary_edges_after_partner = boundary_over(&base, |f| keep[f] && !degen[f]);
    }
    lap("repair_partner");
    if p.repair_patches {
        enter("repair_patches");
        let (np, nf) = repair_patches(tris, &nb, &|f| face_nc(pos, tris[f], 0.0).1, &mut keep, &mut flip, &degen, p);
        for f in 0..m {
            if keep[f] && why[f] == WHY_DROPPED {
                why[f] = WHY_PATCH;
            }
        }
        st.patches = np;
        st.patch_faces = nf;
        st.boundary_edges_after_patches = boundary_over(&base, |f| keep[f] && !degen[f]);
    }
    lap("repair_patches");
    if !lock.is_empty() {
        // the patch repair orients its faces by their neighbours; a locked face keeps the input orientation
        for f in 0..m {
            if lock[f] {
                flip[f] = false;
                strong[f] = keep[f];
            }
        }
    }
    drop(lock);
    drop(nb);
    drop(base);
    log(&format!(
        "repairs: k3 {:?}, partner {:?}, patches {} ({} faces)",
        st.k3_added_per_round, st.partner_added_per_round, st.patches, st.patch_faces
    ));
    // --- the kept, oriented face list
    enter("manifold_fix");
    let mut kept: Vec<[u32; 3]> = Vec::new();
    let mut kwhy: Vec<u8> = Vec::new();
    let mut kstrong: Vec<bool> = Vec::new();
    let mut ksrc: Vec<u32> = Vec::new();
    let mut kflip: Vec<bool> = Vec::new();
    for f in 0..m {
        if keep[f] {
            kept.push(oriented(tris[f], flip[f]));
            kwhy.push(why[f]);
            kstrong.push(strong[f]);
            if track_src {
                ksrc.push(f as u32);
                kflip.push(flip[f]);
            }
        }
    }
    drop(strong);
    let mut kalive = vec![true; kept.len()];
    // --- manifold fix
    if p.fix_nonmanifold {
        let (found, det) = fix_nonmanifold(pos, &kept, &kwhy, &mut kalive, p.order_free);
        st.nonmanifold_edges_found = found;
        st.nonmanifold_detached_tris = det;
    }
    if p.fix_orientation {
        let kf = track_src.then_some(kflip.as_mut_slice());
        let (fl, dr) = fix_orientation(pos, &mut kept, &mut kalive, &kstrong, kf, p.order_free);
        st.orientation_flipped_tris = fl;
        st.inconsistent_dropped_tris = dr;
    }
    lap("manifold_fix");
    st.boundary_edges_before_seal = edges::boundary_count(&kept, |f| kalive[f]);
    log(&format!(
        "manifold fix: {} non-manifold edges ({} tris detached), {} flipped, {} dropped; boundary edges before seal {}",
        st.nonmanifold_edges_found, st.nonmanifold_detached_tris, st.orientation_flipped_tris, st.inconsistent_dropped_tris,
        st.boundary_edges_before_seal
    ));
    // --- seal
    let mut fills: Vec<[u32; 3]> = Vec::new();
    let mut new_pos: Vec<V3> = Vec::new();
    if p.seal {
        enter("seal");
        let accept = |id: u32| keep[id as usize];
        let (f, np, s) = seal(pos, &kept, &kalive, p, sc.bvh, &accept, tris);
        fills = f;
        new_pos = np;
        st.seal = s;
    }
    let (pv, tv) = bvh.into_parts();
    *pos_in = pv;
    *tris_in = tv;
    pos_in.extend(new_pos);
    lap("seal");
    enter("sanitize");
    // --- sanitize: guarantee 0 non-manifold / 0 inconsistent / 0 degenerate
    let mut out: Vec<[u32; 3]> = Vec::new();
    let mut owhy: Vec<u8> = Vec::new();
    let mut osrc: Vec<Option<(u32, bool)>> = Vec::new();
    for (i, t) in kept.iter().enumerate() {
        if kalive[i] {
            out.push(*t);
            owhy.push(kwhy[i]);
            if track_src {
                osrc.push(Some((ksrc[i], kflip[i])));
            }
        }
    }
    let nk = out.len();
    out.extend_from_slice(&fills);
    owhy.extend(std::iter::repeat_n(WHY_FILL, out.len() - nk));
    if track_src {
        osrc.extend(std::iter::repeat_n(None, out.len() - nk));
    }
    if !st.seal.slit_loops.is_empty() {
        let mut face_of_map: HashMap<(u32, u32), usize> = HashMap::new();
        for (f, t) in out[..nk].iter().enumerate() {
            for k in 0..3 {
                face_of_map.insert((t[k], t[(k + 1) % 3]), f);
            }
        }
        let mut replaced: HashSet<usize> = HashSet::new();
        for q in std::mem::take(&mut st.seal.slit_loops) {
            let face_of = |a: u32, b: u32| face_of_map.get(&(a, b)).copied().filter(|f| !replaced.contains(f));
            match crate::fill::zip_slit(pos_in, &out, &face_of, &q, 1e-6) {
                Some((f, new)) => {
                    replaced.insert(f);
                    out[f] = new[0];
                    owhy[f] = WHY_FILL;
                    if track_src {
                        osrc[f] = None;
                    }
                    for t in &new[1..] {
                        out.push(*t);
                        owhy.push(WHY_FILL);
                        if track_src {
                            osrc.push(None);
                        }
                    }
                    st.seal.zipped_slits += 1;
                }
                None => {
                    st.seal.slit_zip_failed += 1;
                    st.seal.open_loops += 1;
                    st.seal.open_edges += q.len();
                    *st.seal.open_reasons.entry("slit_unzipped".into()).or_default() += 1;
                }
            }
        }
    }
    let (df, dk) = sanitize(&mut out, &mut owhy, track_src.then_some(&mut osrc), nk, p.cut_nonmanifold);
    if p.strip_after_seal {
        // edge-connected leftovers (pieces the manifold fix detached and the seal closed): same rule as the strip
        let et = EdgeTable::build(&out);
        let (lab, sizes) = edges::face_components(&out, &et, |_| true);
        drop(et);
        let (lo, hi) = bbox_of(pos_in);
        let org = mid(lo, hi);
        let mut vol = vec![0.0f64; sizes.len()];
        for (f, t) in out.iter().enumerate() {
            let (a, b, cc) = (sub(pos_in[t[0] as usize], org), sub(pos_in[t[1] as usize], org), sub(pos_in[t[2] as usize], org));
            vol[lab[f] as usize] += dot(a, cross(b, cc)) / 6.0;
        }
        let bad: Vec<bool> = (0..sizes.len()).map(|l| l > 0 && (vol[l] <= 0.0 || sizes[l] <= p.strip_max_tris)).collect();
        let mut no = Vec::with_capacity(out.len());
        let mut nw = Vec::with_capacity(out.len());
        let mut ns = if track_src { Vec::with_capacity(out.len()) } else { Vec::new() };
        for (f, t) in out.iter().enumerate() {
            if bad[lab[f] as usize] {
                st.post_seal_stripped_tris += 1;
            } else {
                no.push(*t);
                nw.push(owhy[f]);
                if track_src {
                    ns.push(osrc[f]);
                }
            }
        }
        st.post_seal_stripped_components = bad.iter().filter(|x| **x).count();
        out = no;
        owhy = nw;
        if track_src {
            osrc = ns;
        }
    }
    st.seal.sanitize_dropped_fill_tris = df;
    st.seal.sanitize_dropped_kept_tris = dk;
    lap("sanitize");
    st.boundary_edges_final = edges::boundary_count(&out, |_| true);
    st.components_vertex = edges::face_components_by_vertex(&out, pos_in.len(), |_| true).1.len();
    st.components_edge = edges::face_components(&out, &EdgeTable::build(&out), |_| true).1.len();
    st.tris_out = out.len();
    st.dropped = m - nk;
    for (i, name) in ["dropped", "visibility", "k3", "partner", "patch", "fill"].iter().enumerate() {
        st.kept_by.insert(name.to_string(), owhy.iter().filter(|&&w| w as usize == i).count());
    }
    st.kept_by.insert("dropped".into(), m - (out.len() - owhy.iter().filter(|&&w| w == WHY_FILL).count()));
    lap("end");
    st.seconds = secs;
    log(&format!(
        "pass done: {} -> {} tris ({} fills), boundary edges final {}",
        m,
        out.len(),
        owhy.iter().filter(|&&w| w == WHY_FILL).count(),
        st.boundary_edges_final
    ));
    PassOut { tris: out, why: owhy, src: osrc, stats: st }
}

/// Face order by the Morton code (21 bits per axis) of the centroids; ties by index (deterministic).
pub(crate) fn morton_order(m: usize, cen: &(dyn Fn(usize) -> V3 + Sync)) -> Vec<u32> {
    let (lo, hi) = {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for f in 0..m {
            let p = cen(f);
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    };
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]].map(|x| if x > 0.0 { x } else { 1.0 });
    let spread = |mut x: u64| {
        x &= 0x1f_ffff;
        x = (x | (x << 32)) & 0x1f_0000_0000_ffff;
        x = (x | (x << 16)) & 0x1f_0000_ff00_00ff;
        x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
        x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
        x = (x | (x << 2)) & 0x1249_2492_4924_9249;
        x
    };
    let mut k: Vec<(u64, u32)> = (0..m)
        .into_par_iter()
        .map(|i| {
            let p = cen(i);
            let q = [0, 1, 2].map(|j| (((p[j] - lo[j]) / ext[j]) * 2_097_151.0).clamp(0.0, 2_097_151.0) as u64);
            (spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2), i as u32)
        })
        .collect();
    k.par_sort_unstable();
    k.into_iter().map(|x| x.1).collect()
}

fn bbox_of(pos: &[V3]) -> (V3, V3) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pos {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

/// Rule (c): re-add small dropped patches enclosed by kept faces. Returns (patches, faces).
fn repair_patches(
    tris: &[[u32; 3]],
    nb: &[[u32; 3]],
    cen: &dyn Fn(usize) -> V3,
    keep: &mut [bool],
    flip: &mut [bool],
    degen: &[bool],
    p: &CleanParams,
) -> (usize, usize) {
    let m = tris.len();
    let dropped: Vec<bool> = (0..m).map(|f| !keep[f] && !degen[f]).collect();
    let mut d = edges::Dsu::new(m);
    for f in 0..m {
        if dropped[f] {
            for &g in &nb[f] {
                if g != u32::MAX && dropped[g as usize] {
                    d.union(f as u32, g);
                }
            }
        }
    }
    // per root: size, open (a slot that is neither kept nor in the patch), touches kept, extents
    #[derive(Clone)]
    struct Acc {
        size: usize,
        open: bool,
        touches: bool,
        lo: V3,
        hi: V3,
        blo: V3,
        bhi: V3,
        fl: usize,
        cnt: usize,
    }
    let inf = [f64::INFINITY; 3];
    let ninf = [f64::NEG_INFINITY; 3];
    let mut acc: HashMap<u32, Acc> = HashMap::new();
    for f in 0..m {
        if !dropped[f] {
            continue;
        }
        let r = d.find(f as u32);
        let a = acc.entry(r).or_insert(Acc { size: 0, open: false, touches: false, lo: inf, hi: ninf, blo: inf, bhi: ninf, fl: 0, cnt: 0 });
        a.size += 1;
        let cf = cen(f);
        for k in 0..3 {
            a.lo[k] = a.lo[k].min(cf[k]);
            a.hi[k] = a.hi[k].max(cf[k]);
        }
        for &g in &nb[f] {
            if g == u32::MAX {
                a.open = true;
            } else if !dropped[g as usize] {
                if keep[g as usize] {
                    a.touches = true;
                    let cg = cen(g as usize);
                    for k in 0..3 {
                        a.blo[k] = a.blo[k].min(cg[k]);
                        a.bhi[k] = a.bhi[k].max(cg[k]);
                    }
                    a.cnt += 1;
                    if flip[g as usize] {
                        a.fl += 1;
                    }
                } else {
                    a.open = true; // a degenerate neighbour
                }
            }
        }
    }
    let good: HashMap<u32, bool> = acc
        .iter()
        .map(|(&r, a)| {
            let ext = norm(sub(a.hi, a.lo));
            let bext = if a.blo[0].is_finite() { norm(sub(a.bhi, a.blo)) } else { 0.0 };
            let ok = a.size <= p.patch_max_faces && !a.open && a.touches && ext <= p.slab_max.max(2.0 * bext);
            (r, ok)
        })
        .collect();
    let mut patches = HashSet::new();
    let mut faces = 0;
    for f in 0..m {
        if dropped[f] {
            let r = d.find(f as u32);
            if good[&r] {
                let a = &acc[&r];
                keep[f] = true;
                flip[f] = a.fl * 2 > a.cnt;
                patches.insert(r);
                faces += 1;
            }
        }
    }
    (patches.len(), faces)
}

/// FYM-GM4c `order_free`: a total order on positions that agrees with `total_cmp` per coordinate (x, then y, then z).
fn pos_key(q: V3) -> [u64; 3] {
    q.map(|x| {
        let b = x.to_bits();
        if b >> 63 == 1 { !b } else { b | (1 << 63) }
    })
}

/// FYM-GM4c `order_free`: an edge's key from its endpoints' positions (smaller first): the same for any numbering.
fn edge_pos_key(pos: &[V3], a: u32, b: u32) -> ([u64; 3], [u64; 3]) {
    let (ka, kb) = (pos_key(pos[a as usize]), pos_key(pos[b as usize]));
    if ka <= kb { (ka, kb) } else { (kb, ka) }
}

/// FYM-GM4c `order_free`: a face's key from its corners' positions (sorted): the same for any numbering.
fn face_pos_key(pos: &[V3], t: [u32; 3]) -> [[u64; 3]; 3] {
    let mut k = t.map(|v| pos_key(pos[v as usize]));
    k.sort_unstable();
    k
}

/// FYM-GM4c `order_free`: the edges of `et` in the order the repair loops visit them: key order (= vertex ids) when
/// off, else the order of their endpoint positions (a renumbered mesh visits the same edges in the same order).
fn edge_visit_order(pos: &[V3], et: &EdgeTable, order_free: bool) -> Vec<usize> {
    let mut ix: Vec<usize> = (0..et.len()).collect();
    if order_free {
        ix.sort_by_cached_key(|&e| {
            let (a, b) = edges::unkey(et.keys[e]);
            edge_pos_key(pos, a, b)
        });
    }
    ix
}

/// Keep one consistently oriented pair on every non-manifold edge, detaching (dropping) the rest; the
/// pair is chosen by provenance (visibility first) then area. Returns (edges found, faces detached).
/// FYM-GM4c `order_free`: edges in position order, and the last tie-break is the face's corner positions (not its id).
fn fix_nonmanifold(pos: &[V3], kept: &[[u32; 3]], kwhy: &[u8], alive: &mut [bool], order_free: bool) -> (usize, usize) {
    let mut found = 0;
    let mut detached = 0;
    let area = |f: usize| {
        let t = kept[f];
        norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))
    };
    for round in 0..8 {
        let et = EdgeTable::build_masked(kept, |f| alive[f]);
        let mut any = false;
        for e in edge_visit_order(pos, &et, order_free) {
            let inc: Vec<u32> = et.incidences(e).iter().copied().filter(|&i| alive[(i >> 2) as usize]).collect();
            if inc.len() <= 2 {
                continue;
            }
            any = true;
            if round == 0 {
                found += 1;
            }
            // rank: visibility-kept first, then larger area, then smaller id
            let mut r: Vec<(u32, bool)> = inc.iter().map(|&i| (i >> 2, EdgeTable::forward(kept, i))).collect();
            r.sort_by(|a, b| {
                let (fa, fb) = (a.0 as usize, b.0 as usize);
                (kwhy[fb] == WHY_VIS)
                    .cmp(&(kwhy[fa] == WHY_VIS))
                    .then(area(fb).partial_cmp(&area(fa)).unwrap_or(std::cmp::Ordering::Equal))
                    .then(if order_free {
                        face_pos_key(pos, kept[fa]).cmp(&face_pos_key(pos, kept[fb])).then(fa.cmp(&fb))
                    } else {
                        fa.cmp(&fb)
                    })
            });
            let first = r[0];
            let partner = r[1..].iter().find(|x| x.1 != first.1).copied();
            for &(f, _) in &r[1..] {
                if Some(f) != partner.map(|x| x.0) && alive[f as usize] {
                    alive[f as usize] = false;
                    detached += 1;
                }
            }
        }
        if !any {
            break;
        }
    }
    (found, detached)
}

/// Make orientation consistent across manifold edges without overriding the visibility evidence.
/// Patches = faces joined by consistently oriented manifold edges. A patch whose faces were mostly seen from one
/// side only (`strong`, area-weighted >= 50 %) keeps its orientation; weak patches (seen from both sides, or
/// re-added by the partner / patch rules) are flipped greedily (weakest first) when that makes more inter-patch
/// edge length consistent than it breaks. Faces left on an inconsistent edge are dropped (the weaker, then the
/// smaller one); the seal closes the hole. Returns (flipped, dropped).
pub(crate) fn fix_orientation(
    pos: &[V3],
    kept: &mut [[u32; 3]],
    alive: &mut [bool],
    strong: &[bool],
    mut kflip: Option<&mut [bool]>,
    order_free: bool,
) -> (usize, usize) {
    let m = kept.len();
    let area = |t: [u32; 3]| norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]));
    let et = EdgeTable::build_masked(kept, |f| alive[f]);
    let mut d = edges::Dsu::new(m);
    let mut cross: Vec<(u32, u32, f64)> = Vec::new(); // inconsistent manifold edges: (face, face, length)
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() == 2 {
            let (f0, f1) = (s[0] >> 2, s[1] >> 2);
            if EdgeTable::forward(kept, s[0]) != EdgeTable::forward(kept, s[1]) {
                d.union(f0, f1);
            } else {
                let (a, b) = edges::unkey(et.keys[e]);
                cross.push((f0, f1, dist(pos[a as usize], pos[b as usize])));
            }
        }
    }
    drop(et);
    if cross.is_empty() {
        return (0, 0);
    }
    // patch evidence
    let mut tot: HashMap<u32, (f64, f64)> = HashMap::new();
    for f in 0..m {
        if alive[f] {
            let r = d.find(f as u32);
            let a = area(kept[f]);
            let e = tot.entry(r).or_insert((0.0, 0.0));
            e.0 += a;
            if strong[f] {
                e.1 += a;
            }
        }
    }
    // inter-patch edges
    let mut adj: HashMap<u32, Vec<(u32, f64)>> = HashMap::new();
    for &(f0, f1, l) in &cross {
        let (r0, r1) = (d.find(f0), d.find(f1));
        if r0 != r1 {
            adj.entry(r0).or_default().push((r1, l));
            adj.entry(r1).or_default().push((r0, l));
        }
    }
    let mut weak: Vec<(f64, f64, u32)> =
        adj.keys().filter_map(|&r| tot.get(&r).filter(|t| t.1 < 0.5 * t.0).map(|t| (t.1, t.0, r))).collect();
    if order_free {
        // FYM-GM4c: a patch's tie-break is its smallest face key (positions), not its DSU root (an id)
        let mut pk: HashMap<u32, [[u64; 3]; 3]> = HashMap::new();
        for f in 0..m {
            if alive[f] {
                let k = face_pos_key(pos, kept[f]);
                let e = pk.entry(d.find(f as u32)).or_insert(k);
                if k < *e {
                    *e = k;
                }
            }
        }
        weak.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(pk.get(&a.2).cmp(&pk.get(&b.2))).then(a.2.cmp(&b.2)));
    } else {
        weak.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
    }
    let mut flipped_r: HashSet<u32> = HashSet::new();
    for _round in 0..4 {
        let mut changed = false;
        for &(_, _, r) in &weak {
            let gain: f64 = adj[&r]
                .iter()
                .map(|&(n, l)| {
                    // the edge is consistent iff exactly one side is flipped
                    let consistent_now = flipped_r.contains(&r) != flipped_r.contains(&n);
                    if consistent_now { -l } else { l }
                })
                .sum();
            if gain > 0.0 {
                if !flipped_r.remove(&r) {
                    flipped_r.insert(r);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut flipped = 0;
    for f in 0..m {
        if alive[f] && flipped_r.contains(&d.find(f as u32)) {
            let t = kept[f];
            kept[f] = [t[0], t[2], t[1]];
            if let Some(kf) = kflip.as_deref_mut() {
                kf[f] = !kf[f];
            }
            flipped += 1;
        }
    }
    // leftover inconsistent edges: drop the weaker face (not strong first, then the smaller), repeat
    let mut dropped = 0;
    for _ in 0..16 {
        let et = EdgeTable::build_masked(kept, |f| alive[f]);
        let mut any = false;
        for e in edge_visit_order(pos, &et, order_free) {
            let s = et.incidences(e);
            if s.len() == 2 && EdgeTable::forward(kept, s[0]) == EdgeTable::forward(kept, s[1]) {
                let (f0, f1) = ((s[0] >> 2) as usize, (s[1] >> 2) as usize);
                if !alive[f0] || !alive[f1] {
                    continue;
                }
                let key0 = (strong[f0], area(kept[f0]));
                let key1 = (strong[f1], area(kept[f1]));
                let dd = if key0.0 != key1.0 {
                    if key0.0 { f1 } else { f0 }
                } else if key0.1 < key1.1 {
                    f0
                } else if order_free && key0.1 == key1.1 {
                    // FYM-GM4c: equal areas: the face with the smaller corner positions goes (not the incidence order)
                    if face_pos_key(pos, kept[f0]) <= face_pos_key(pos, kept[f1]) { f0 } else { f1 }
                } else {
                    f1
                };
                alive[dd] = false;
                dropped += 1;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    (flipped, dropped)
}

/// Drop faces until the set has no non-manifold, inconsistent or degenerate faces; fills go first. With
/// `keep_input_faces` (FYM-A11, `cut_nonmanifold`) only fill faces are dropped: a non-manifold / inconsistent edge
/// made of input faces stays. Returns (fill faces dropped, kept faces dropped).
fn sanitize(
    out: &mut Vec<[u32; 3]>,
    why: &mut Vec<u8>,
    mut osrc: Option<&mut Vec<Option<(u32, bool)>>>,
    _nk: usize,
    keep_input_faces: bool,
) -> (usize, usize) {
    let mut df = 0;
    let mut dk = 0;
    for _ in 0..32 {
        let mut alive: Vec<bool> = out.iter().map(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).collect();
        let mut bad = alive.iter().filter(|a| !**a).count();
        let et = EdgeTable::build(out);
        for e in 0..et.len() {
            let s = et.incidences(e);
            let broken = s.len() > 2 || (s.len() == 2 && EdgeTable::forward(out, s[0]) == EdgeTable::forward(out, s[1]));
            if !broken {
                continue;
            }
            // drop fills first; if none, drop all but the first (kept) face
            let fills: Vec<usize> = s.iter().map(|&i| (i >> 2) as usize).filter(|&f| why[f] == WHY_FILL && alive[f]).collect();
            if !fills.is_empty() {
                for f in fills {
                    alive[f] = false;
                    bad += 1;
                }
            } else if keep_input_faces {
                // FYM-A11 (`cut_nonmanifold`): an edge the cut could not resolve keeps its input faces (dropping
                // them would open a closed input); only fill faces are ever dropped
                continue;
            } else {
                for &i in &s[1..] {
                    let f = (i >> 2) as usize;
                    if alive[f] {
                        alive[f] = false;
                        bad += 1;
                    }
                }
            }
        }
        if bad == 0 {
            break;
        }
        let mut no = Vec::with_capacity(out.len());
        let mut nw = Vec::with_capacity(out.len());
        let mut ns = osrc.as_ref().map(|_| Vec::with_capacity(out.len()));
        for i in 0..out.len() {
            if alive[i] {
                no.push(out[i]);
                nw.push(why[i]);
                if let (Some(src_in), Some(src_out)) = (osrc.as_deref(), ns.as_mut()) {
                    src_out.push(src_in[i]);
                }
            } else if why[i] == WHY_FILL {
                df += 1;
            } else {
                dk += 1;
            }
        }
        *out = no;
        *why = nw;
        if let (Some(src_in), Some(src_out)) = (osrc.as_deref_mut(), ns) {
            *src_in = src_out;
        }
    }
    (df, dk)
}

/// Summary of [`repair_manifold`]: non-destructive manifold + orientation + degeneracy cleanup without
/// ray-escape visibility dropping or hole sealing.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ManifoldRepairStats {
    pub faces_in: usize,
    pub faces_out: usize,
    pub degenerate_dropped: usize,
    pub duplicate_dropped: usize,
    pub nonmanifold_edges_found: usize,
    pub nonmanifold_detached_tris: usize,
    pub orientation_flipped_tris: usize,
    pub sanitize_dropped_tris: usize,
    pub pinch_vertices_split: usize,
}

/// Non-destructive topology repair for remeshing: removes degenerate and exact-duplicate faces, detaches excess
/// faces on non-manifold edges (reusing [`fix_nonmanifold`]), orients each edge-connected component consistently
/// via BFS (preserving area-weighted majority original winding), runs [`sanitize`] to guarantee 0 non-manifold /
/// 0 inconsistent / 0 degenerate faces, removes unreferenced vertices, and splits pinch vertices.
pub fn repair_manifold(m: &TriMesh) -> (TriMesh, ManifoldRepairStats) {
    let mut st = ManifoldRepairStats { faces_in: m.n_faces(), ..Default::default() };
    let pos = &m.positions;
    let mut kept: Vec<[u32; 3]> = Vec::with_capacity(m.n_faces());
    let mut seen: HashSet<[u32; 3]> = HashSet::with_capacity(m.n_faces());
    for &t in &m.triangles {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            st.degenerate_dropped += 1;
            continue;
        }
        let raw = tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        if norm(raw) <= 1e-300 {
            st.degenerate_dropped += 1;
            continue;
        }
        let mut s = t;
        s.sort_unstable();
        if !seen.insert(s) {
            st.duplicate_dropped += 1;
            continue;
        }
        kept.push(t);
    }
    let kwhy = vec![WHY_VIS; kept.len()];
    let mut alive = vec![true; kept.len()];
    let (nm_found, nm_det) = fix_nonmanifold(pos, &kept, &kwhy, &mut alive, false);
    st.nonmanifold_edges_found = nm_found;
    st.nonmanifold_detached_tris = nm_det;

    // Consistent BFS orientation per edge-connected component (preserving majority original winding by area).
    let et = EdgeTable::build_masked(&kept, |f| alive[f]);
    let nf = kept.len();
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nf];
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() == 2 {
            let (f0, f1) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            let same_dir = EdgeTable::forward(&kept, inc[0]) == EdgeTable::forward(&kept, inc[1]);
            adj[f0].push((f1, same_dir));
            adj[f1].push((f0, same_dir));
        }
    }
    drop(et);
    for a in &mut adj {
        a.sort_unstable();
    }
    let face_area = |t: [u32; 3]| 0.5 * norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]));
    let mut vis = vec![0u8; nf]; // 0 = unvisited, 1 = keep, 2 = flip
    let mut queue = std::collections::VecDeque::new();
    let mut comp = Vec::new();
    for seed in 0..nf {
        if !alive[seed] || vis[seed] != 0 {
            continue;
        }
        comp.clear();
        vis[seed] = 1;
        queue.push_back(seed);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            let u_flip = vis[u] == 2;
            for &(v, same_dir) in &adj[u] {
                if !alive[v] || vis[v] != 0 {
                    continue;
                }
                let v_flip = u_flip ^ same_dir;
                vis[v] = if v_flip { 2 } else { 1 };
                queue.push_back(v);
            }
        }
        let (mut keep_a, mut flip_a) = (0.0, 0.0);
        for &f in &comp {
            let a = face_area(kept[f]);
            if vis[f] == 2 { flip_a += a; } else { keep_a += a; }
        }
        let invert = flip_a > keep_a;
        for &f in &comp {
            let do_flip = (vis[f] == 2) ^ invert;
            if do_flip {
                kept[f].swap(1, 2);
                st.orientation_flipped_tris += 1;
            }
        }
    }

    let mut out: Vec<[u32; 3]> = kept
        .into_iter()
        .enumerate()
        .filter(|(i, _)| alive[*i])
        .map(|(_, t)| t)
        .collect();
    let mut owhy = vec![WHY_VIS; out.len()];
    let nk = out.len();
    let (df, dk) = sanitize(&mut out, &mut owhy, None, nk, false);
    st.sanitize_dropped_tris = df + dk;
    let mut mesh = TriMesh::new(pos.to_vec(), out);
    mesh.remove_unreferenced();
    st.pinch_vertices_split = mesh.split_pinch_vertices();
    st.faces_out = mesh.n_faces();
    (mesh, st)
}

// ------------------------------------------------------------------------------------------------ seal
/// Boundary loops of a manifold, consistently oriented face set, as vertex lists in the boundary
/// half-edges' direction. At a vertex with several outgoing boundary half-edges (a pinch vertex) the walk
/// turns through the face fan, so a figure-eight splits into two loops.
pub fn trace_loops(tris: &[[u32; 3]], alive: &[bool]) -> Vec<Vec<u32>> {
    let et = EdgeTable::build_masked(tris, |f| alive[f]);
    // boundary half-edges: (src, dst, face)
    let mut bh: Vec<(u32, u32, u32)> = Vec::new();
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() == 1 {
            let (f, i) = ((s[0] >> 2) as usize, (s[0] & 3) as usize);
            let t = tris[f];
            bh.push((t[i], t[(i + 1) % 3], f as u32));
        }
    }
    bh.sort_unstable();
    let out_of = |v: u32| -> std::ops::Range<usize> {
        let a = bh.partition_point(|x| x.0 < v);
        let b = bh.partition_point(|x| x.0 <= v);
        a..b
    };
    let mut used = vec![false; bh.len()];
    // the other face across a manifold edge
    let across = |f: u32, a: u32, b: u32| -> Option<u32> {
        let e = et.find(a, b)?;
        let s = et.incidences(e);
        if s.len() != 2 {
            return None;
        }
        let (f0, f1) = (s[0] >> 2, s[1] >> 2);
        Some(if f0 == f { f1 } else { f0 })
    };
    let mut loops = Vec::new();
    for start in 0..bh.len() {
        if used[start] {
            continue;
        }
        let mut lp = Vec::new();
        let mut cur = start;
        let mut ok = false;
        for _ in 0..bh.len() + 1 {
            used[cur] = true;
            let (u, v, f) = bh[cur];
            lp.push(u);
            // next: an unused boundary half-edge out of v
            let r = out_of(v);
            let cands: Vec<usize> = r.clone().filter(|&i| !used[i] || i == start).collect();
            let next = if r.len() == 1 {
                Some(r.start)
            } else {
                // turn through the fan: from face f (which has u->v), rotate around v across manifold edges
                let mut g = f;
                let mut prev_other = u;
                let mut found = None;
                for _ in 0..4096 {
                    let t = tris[g as usize];
                    // the edge of g at v other than (prev_other, v)
                    let k = t.iter().position(|&x| x == v).unwrap();
                    let (a, b) = (t[(k + 1) % 3], t[(k + 2) % 3]);
                    let w = if a == prev_other { b } else { a };
                    // is v->w a boundary half-edge of g?
                    if let Some(i) = r.clone().find(|&i| bh[i].1 == w && bh[i].2 == g) {
                        found = Some(i);
                        break;
                    }
                    match across(g, v, w) {
                        Some(h) => {
                            prev_other = w;
                            g = h;
                        }
                        None => break,
                    }
                }
                found.or_else(|| cands.first().copied())
            };
            match next {
                Some(nx) if nx == start => {
                    ok = true;
                    break;
                }
                Some(nx) if !used[nx] => cur = nx,
                _ => break,
            }
        }
        if ok && lp.len() >= 3 {
            loops.push(lp);
        } else if !lp.is_empty() {
            // not closed: keep as a (reported) open chain
            loops.push(lp.into_iter().chain(std::iter::once(u32::MAX)).collect());
        }
    }
    loops
}

/// FYM-GM4c `order_free`: rotate every closed loop (open chains end in `u32::MAX` and keep their order) to start at its
/// vertex with the smallest position (x, y, z by `total_cmp`; the id breaks a tie of equal positions), then order the
/// loops by that start position (closed before open, the id again last). The walk direction is kept. A renumbered
/// mesh with the same geometry gets the same loops in the same order, each starting at the same point.
pub fn canonical_loop_order(pos: &[V3], loops: &mut [Vec<u32>]) {
    let pk = |v: u32| -> ([u64; 3], u32) { (pos_key(pos[v as usize]), v) };
    for lp in loops.iter_mut() {
        if lp.last() == Some(&u32::MAX) || lp.is_empty() {
            continue;
        }
        let i = (0..lp.len()).min_by_key(|&i| pk(lp[i])).unwrap_or(0);
        lp.rotate_left(i);
    }
    loops.sort_by_cached_key(|lp| {
        let open = lp.last() == Some(&u32::MAX);
        let first = lp.iter().copied().filter(|&v| v != u32::MAX).map(pk).min();
        (open, first, lp.len())
    });
}

struct FillCtx<'a> {
    pos: &'a [V3],
    /// vertices added by fills (ids pos.len() + i)
    new_pos: Vec<V3>,
    /// existing undirected edges (sorted keys) of the kept set
    keys: &'a [u64],
    /// edges added by fills so far, with a journal for rollback
    added: HashSet<u64>,
    journal: Vec<u64>,
    /// third vertex of the kept face on each boundary edge (directed u->v of that face), by directed key
    outer: &'a HashMap<u64, u32>,
}

impl FillCtx<'_> {
    #[inline]
    fn p(&self, v: u32) -> V3 {
        let v = v as usize;
        if v < self.pos.len() {
            self.pos[v]
        } else {
            self.new_pos[v - self.pos.len()]
        }
    }
    fn edge_exists(&self, a: u32, b: u32) -> bool {
        let k = key(a, b);
        self.keys.binary_search(&k).is_ok() || self.added.contains(&k)
    }
    fn add_edge(&mut self, a: u32, b: u32) {
        let k = key(a, b);
        if self.keys.binary_search(&k).is_err() && self.added.insert(k) {
            self.journal.push(k);
        }
    }
    fn add_tris(&mut self, tris: &[[u32; 3]]) {
        for t in tris {
            for k in 0..3 {
                self.add_edge(t[k], t[(k + 1) % 3]);
            }
        }
    }
    /// The same fill state with its own journal, for a trial fill on another thread.
    fn fork(&self) -> Self {
        FillCtx { new_pos: self.new_pos.clone(), added: self.added.clone(), journal: Vec::new(), ..*self }
    }
    fn mark(&self) -> (usize, usize) {
        (self.journal.len(), self.new_pos.len())
    }
    fn rollback(&mut self, m: (usize, usize)) {
        while self.journal.len() > m.0 {
            let k = self.journal.pop().unwrap();
            self.added.remove(&k);
        }
        self.new_pos.truncate(m.1);
    }
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct W {
    ang: f64,
    area: f64,
}
const WINF: W = W { ang: f64::INFINITY, area: f64::INFINITY };

fn wless(a: W, b: W) -> bool {
    // lexicographic with a small tolerance on the angle (Liepa: minimise the worst dihedral, then area)
    if (a.ang - b.ang).abs() > 1e-9 {
        a.ang < b.ang
    } else {
        a.area < b.area
    }
}

/// Liepa 2003 min-weight triangulation of the polygon q (fill orientation: q[i] -> q[i+1] is the direction the
/// fill faces use). `outer(i)` gives the opposite vertex of the mesh face across edge (q[i], q[i+1]) (i = n-1:
/// the closing edge). Every triangle must face the loop normal `nl` with cos > `min_cos` (no reversed
/// triangle over a concave stretch). Returns triangles or None (no valid triangulation).
fn liepa_dp<const PROBE: bool>(ctx: &FillCtx, q: &[u32], outer: &dyn Fn(usize) -> Option<u32>, nl: V3, min_cos: f64) -> Option<Vec<[u32; 3]>> {
    let n = q.len();
    if n < 3 {
        return None;
    }
    let p = |i: usize| ctx.p(q[i]);
    let tn = |a: V3, b: V3, c: V3| normalize(tri_normal_raw(a, b, c));
    let ang = |n1: V3, n2: V3| dot(n1, n2).clamp(-1.0, 1.0).acos();
    let mut w = vec![WINF; n * n];
    let mut lam = vec![u32::MAX; n * n];
    let idx = |i: usize, k: usize| i * n + k;
    for i in 0..n - 1 {
        w[idx(i, i + 1)] = W { ang: 0.0, area: 0.0 };
    }
    let outer_n: Vec<Option<V3>> = (0..n)
        .map(|i| outer(i).map(|o| tn(p((i + 1) % n), p(i), ctx.p(o))))
        .collect();
    // diagonal (i, k) allowed? (not an existing edge, distinct vertices)
    let mut diag_ok = vec![true; n * n];
    for i in 0..n {
        for k in i + 2..n {
            if !(i == 0 && k == n - 1) && (q[i] == q[k] || ctx.edge_exists(q[i], q[k])) {
                diag_ok[idx(i, k)] = false;
            }
        }
    }
    for len in 2..n {
        for i in 0..n - len {
            let k = i + len;
            if !diag_ok[idx(i, k)] {
                continue;
            }
            let mut best = WINF;
            let mut bm = u32::MAX;
            for m in i + 1..k {
                let (a, b) = (w[idx(i, m)], w[idx(m, k)]);
                if a.ang.is_infinite() || b.ang.is_infinite() || q[m] == q[i] || q[m] == q[k] {
                    continue;
                }
                let raw = tri_normal_raw(p(i), p(m), p(k));
                let ar = 0.5 * norm(raw);
                if ar < 1e-20 {
                    continue;
                }
                let nt = scale(raw, 0.5 / ar);
                if dot(nt, nl) <= min_cos {
                    continue;
                }
                // Existence only: the parent tests finiteness, not the weight,
                // and this split already meets every hard constraint.
                if PROBE {
                    best = W { ang: 0.0, area: 0.0 };
                    bm = m as u32;
                    break;
                }
                let mut worst = a.ang.max(b.ang);
                let ne1 = if m == i + 1 { outer_n[i] } else { Some(tn(p(i), p(lam[idx(i, m)] as usize), p(m))) };
                let ne2 = if k == m + 1 { outer_n[m] } else { Some(tn(p(m), p(lam[idx(m, k)] as usize), p(k))) };
                if let Some(e) = ne1 {
                    worst = worst.max(ang(nt, e));
                }
                if let Some(e) = ne2 {
                    worst = worst.max(ang(nt, e));
                }
                if len == n - 1 {
                    if let Some(e) = outer_n[n - 1] {
                        worst = worst.max(ang(nt, e));
                    }
                }
                let cand = W { ang: worst, area: a.area + b.area + ar };
                if wless(cand, best) {
                    best = cand;
                    bm = m as u32;
                }
            }
            w[idx(i, k)] = best;
            lam[idx(i, k)] = bm;
        }
    }
    if lam[idx(0, n - 1)] == u32::MAX {
        return None;
    }
    let mut out = Vec::with_capacity(n - 2);
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, k)) = stack.pop() {
        if k <= i + 1 {
            continue;
        }
        let m = lam[idx(i, k)] as usize;
        out.push([q[i], q[m], q[k]]);
        stack.push((i, m));
        stack.push((m, k));
    }
    Some(out)
}

/// Fill one simple polygon (fill orientation). Small ones go straight to the DP; bigger ones are split by a
/// chord (short in 3D relative to the loop distance it spans, both halves >= n/4), trying the best few
/// chords in turn. Every triangle faces `nl` with cos > `min_cos`.
fn fill_polygon(ctx: &mut FillCtx, q: &[u32], dp_max: usize, nl: V3, min_cos: f64, probe: bool) -> Option<Vec<[u32; 3]>> {
    // By interval induction every weighted split passes the same diagonal, area and
    // normal tests with any feasible children: weights only rank valid splits.
    // Both searches try the same chords; simple-loop halves share only the chord
    // endpoints, so a different left witness cannot block the right half.
    if probe && q.len() > dp_max && dp_max >= 8 && min_cos >= 0.0 {
        let mk = ctx.mark();
        let possible = search_polygon::<true>(ctx, q, dp_max, nl, min_cos, 0).is_some();
        ctx.rollback(mk);
        if !possible {
            return None;
        }
    }
    search_polygon::<false>(ctx, q, dp_max, nl, min_cos, 0)
}

fn search_polygon<const PROBE: bool>(ctx: &mut FillCtx, q: &[u32], dp_max: usize, nl: V3, min_cos: f64, depth: usize) -> Option<Vec<[u32; 3]>> {
    let n = q.len();
    if n <= dp_max || depth > 40 {
        let outer_map = |i: usize| -> Option<u32> {
            let (a, b) = (q[i], q[(i + 1) % n]);
            ctx.outer.get(&(((b as u64) << 32) | a as u64)).copied()
        };
        let r = liepa_dp::<PROBE>(ctx, q, &outer_map, nl, min_cos)?;
        ctx.add_tris(&r);
        return Some(r);
    }
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    let tries = 64.min(n);
    for s in 0..tries {
        let i = s * n / tries;
        let mut best: Option<(f64, usize, usize)> = None;
        for d in n / 4..=n / 2 {
            let j = (i + d) % n;
            if q[i] == q[j] || ctx.edge_exists(q[i], q[j]) {
                continue;
            }
            // the chord should run inside: its direction across the loop normal plane
            let r = dist(ctx.p(q[i]), ctx.p(q[j])) / d.min(n - d) as f64;
            if best.is_none_or(|b| r < b.0) {
                best = Some((r, i.min(j), i.max(j)));
            }
        }
        if let Some(b) = best {
            cands.push(b);
        }
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    cands.dedup_by(|a, b| a.1 == b.1 && a.2 == b.2);
    for &(_, i, j) in cands.iter().take(6) {
        let mk = ctx.mark();
        let a: Vec<u32> = q[i..=j].to_vec();
        let b: Vec<u32> = q[j..].iter().chain(q[..=i].iter()).copied().collect();
        ctx.add_edge(q[i], q[j]);
        if let Some(mut ra) = search_polygon::<PROBE>(ctx, &a, dp_max, nl, min_cos, depth + 1) {
            if let Some(rb) = search_polygon::<PROBE>(ctx, &b, dp_max, nl, min_cos, depth + 1) {
                ra.extend(rb);
                return Some(ra);
            }
        }
        ctx.rollback(mk);
    }
    None
}

/// Fan from a new centroid vertex (a fallback for loops the DP cannot triangulate without duplicating an
/// existing edge). None if a fan face would be degenerate or face away from `nl` (cos <= min_cos).
fn fill_fan(ctx: &mut FillCtx, q: &[u32], nl: V3, min_cos: f64) -> Option<Vec<[u32; 3]>> {
    let n = q.len();
    let c = scale(q.iter().fold([0.0; 3], |a, &v| add(a, ctx.p(v))), 1.0 / n as f64);
    let id = (ctx.pos.len() + ctx.new_pos.len()) as u32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = (q[i], q[(i + 1) % n]);
        let raw = tri_normal_raw(ctx.p(a), ctx.p(b), c);
        let ar = norm(raw);
        if ar < 2e-20 || dot(raw, nl) / ar <= min_cos {
            return None;
        }
        out.push([a, b, id]);
    }
    ctx.new_pos.push(c);
    ctx.add_tris(&out);
    Some(out)
}

/// FYM-FIX294 `seal_zip`: the minimum-area triangulation of the whole polygon q (Barequet and Sharir 1995), by a
/// serial dynamic program `w[i][k] = min_m w[i][m] + w[m][k] + area(i, m, k)`; O(n^3) time, O(n^2) memory (the caller
/// bounds n by [`crate::bounds::MAX_SEAL_ZIP`]). No diagonal joins a vertex to itself or repeats an existing edge, no
/// triangle is degenerate; of equal areas the smallest m wins. None when no such triangulation exists.
fn fill_min_area(ctx: &mut FillCtx, q: &[u32]) -> Option<Vec<[u32; 3]>> {
    let n = q.len();
    if n < 3 {
        return None;
    }
    let pts: Vec<V3> = q.iter().map(|&v| ctx.p(v)).collect();
    let mut w = vec![f64::INFINITY; n * n];
    let mut lam = vec![u32::MAX; n * n];
    for i in 0..n - 1 {
        w[i * n + i + 1] = 0.0;
    }
    for len in 2..n {
        for i in 0..n - len {
            let k = i + len;
            // (0, n - 1) is the closing boundary edge, not a diagonal
            if len != n - 1 && (q[i] == q[k] || ctx.edge_exists(q[i], q[k])) {
                continue;
            }
            let (mut best, mut bm) = (f64::INFINITY, u32::MAX);
            for m in i + 1..k {
                let sides = w[i * n + m] + w[m * n + k];
                // the area only adds to `sides`: skip the cross product when it cannot win (also the infinite ones)
                if sides >= best {
                    continue;
                }
                let area = 0.5 * norm(tri_normal_raw(pts[i], pts[m], pts[k]));
                if area >= 1e-20 && sides + area < best {
                    best = sides + area;
                    bm = m as u32;
                }
            }
            w[i * n + k] = best;
            lam[i * n + k] = bm;
        }
    }
    if lam[n - 1] == u32::MAX {
        return None;
    }
    let mut out = Vec::with_capacity(n - 2);
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, k)) = stack.pop() {
        if k <= i + 1 {
            continue;
        }
        let m = lam[i * n + k] as usize;
        out.push([q[i], q[m], q[k]]);
        stack.push((i, m));
        stack.push((m, k));
    }
    ctx.add_tris(&out);
    Some(out)
}

/// FYM-H1: every loop vertex within 1e-6 x the loop length of the line through the loop's longest edge.
fn is_collinear(ctx: &FillCtx, q: &[u32]) -> bool {
    let n = q.len();
    let len: f64 = (0..n).map(|i| dist(ctx.p(q[i]), ctx.p(q[(i + 1) % n]))).sum();
    let Some(i) = (0..n).max_by(|&a, &b| dist(ctx.p(q[a]), ctx.p(q[(a + 1) % n])).total_cmp(&dist(ctx.p(q[b]), ctx.p(q[(b + 1) % n]))))
    else {
        return false;
    };
    let (a, b) = (ctx.p(q[i]), ctx.p(q[(i + 1) % n]));
    let d = sub(b, a);
    let l2 = norm2(d);
    len > 0.0 && l2 > 0.0 && q.iter().all(|&v| {
        let x = sub(ctx.p(v), a);
        norm(sub(x, scale(d, dot(x, d) / l2))) <= 1e-6 * len
    })
}

/// Split a closed vertex cycle at repeated vertices into simple cycles.
fn split_simple(q: &[u32]) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    for &v in q {
        if let Some(&i) = at.get(&v) {
            let cyc: Vec<u32> = stack[i..].to_vec();
            for &x in &cyc[1..] {
                at.remove(&x);
            }
            stack.truncate(i + 1);
            if cyc.len() >= 2 {
                out.push(cyc);
            }
        } else {
            at.insert(v, stack.len());
            stack.push(v);
        }
    }
    if stack.len() >= 2 {
        out.push(stack);
    }
    out
}

/// Would this fill plug a see-through opening of the ORIGINAL (the pass input, every face)? Rays along the
/// fill normal, both ways, from up to 64 fill centroids (largest faces first): see-through when at least half
/// of them escape on both sides.
fn see_through(ctx: &FillCtx, tri: &[[u32; 3]], bvh: &Bvh) -> bool {
    let mut ix: Vec<(f64, usize)> = tri
        .iter()
        .enumerate()
        .map(|(i, t)| (norm(tri_normal_raw(ctx.p(t[0]), ctx.p(t[1]), ctx.p(t[2]))), i))
        .collect();
    ix.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let n = ix.len().min(64);
    if n == 0 {
        return false;
    }
    let both = ix[..n]
        .iter()
        .filter(|&&(ar, i)| {
            if ar <= 0.0 {
                return false;
            }
            let t = tri[i];
            let (a, b, c) = (ctx.p(t[0]), ctx.p(t[1]), ctx.p(t[2]));
            let nn = scale(tri_normal_raw(a, b, c), 1.0 / ar);
            let o = scale(add(add(a, b), c), 1.0 / 3.0);
            let tmin = 1e-7_f64.max(o[0].abs().max(o[1].abs()).max(o[2].abs()) * (64.0 * f64::EPSILON));
            !bvh.occluded(o, nn, tmin, f64::INFINITY) && !bvh.occluded(o, scale(nn, -1.0), tmin, f64::INFINITY)
        })
        .count();
    2 * both >= n
}

/// Does any pair of fill triangles that share no vertex intersect?
fn self_intersects(ctx: &FillCtx, tri: &[[u32; 3]]) -> bool {
    let pts: Vec<[V3; 3]> = tri.iter().map(|t| [ctx.p(t[0]), ctx.p(t[1]), ctx.p(t[2])]).collect();
    if tri.len() > 4000 {
        return true; // too big to check exhaustively here: refuse
    }
    (0..tri.len()).into_par_iter().any(|i| {
        (i + 1..tri.len()).any(|j| {
            if tri[i].iter().any(|x| tri[j].contains(x)) {
                return false;
            }
            tri_tri(pts[i], pts[j])
        })
    })
}

/// The loop normal, the best-fit plane normal (sign matched) and directions spread in a cone around the loop
/// normal (Fibonacci spiral), at most `k` in all.
fn candidate_normals(ctx: &FillCtx, q: &[u32], nl: V3, k: usize, cone_deg: f64) -> Vec<V3> {
    let mut out = vec![nl];
    // best-fit plane normal: smallest eigenvector of the covariance (power iteration on (tr I - C))
    let c = scale(q.iter().fold([0.0; 3], |a, &v| add(a, ctx.p(v))), 1.0 / q.len() as f64);
    let mut cov = [[0.0f64; 3]; 3];
    for &v in q {
        let d = sub(ctx.p(v), c);
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let tr = cov[0][0] + cov[1][1] + cov[2][2];
    let mut x = nl;
    for _ in 0..64 {
        let y = [0, 1, 2].map(|i| tr * x[i] - (cov[i][0] * x[0] + cov[i][1] * x[1] + cov[i][2] * x[2]));
        let ny = normalize(y);
        if norm(ny) == 0.0 {
            break;
        }
        x = ny;
    }
    if dot(x, nl) < 0.0 {
        x = scale(x, -1.0);
    }
    if norm(x) > 0.0 && dot(x, nl) < 0.9999 {
        out.push(x);
    }
    let (t, b) = frame(nl);
    let m = k.saturating_sub(out.len());
    let cmin = cone_deg.to_radians().cos();
    for i in 0..m {
        let z = 1.0 - (1.0 - cmin) * (i as f64 + 0.5) / m as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let ph = i as f64 * 2.399_963_229_728_653;
        out.push(add(add(scale(t, r * ph.cos()), scale(b, r * ph.sin())), scale(nl, z)));
    }
    out.truncate(k.max(1));
    out
}

fn newell(ctx: &FillCtx, q: &[u32]) -> V3 {
    let c = scale(q.iter().fold([0.0; 3], |a, &v| add(a, ctx.p(v))), 1.0 / q.len() as f64);
    let mut nw = [0.0; 3];
    for i in 0..q.len() {
        nw = add(nw, cross(sub(ctx.p(q[i]), c), sub(ctx.p(q[(i + 1) % q.len()]), c)));
    }
    normalize(nw)
}

fn seg_tri_intersect(p0: V3, p1: V3, a: V3, b: V3, c: V3) -> bool {
    let d = sub(p1, p0);
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(d, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-300 {
        return false;
    }
    let inv = 1.0 / det;
    let s = sub(p0, a);
    let u = dot(s, h) * inv;
    if !(1e-9..=1.0 - 1e-9).contains(&u) {
        return false;
    }
    let qv = cross(s, e1);
    let v = dot(d, qv) * inv;
    if v < 1e-9 || u + v > 1.0 - 1e-9 {
        return false;
    }
    let t = dot(e2, qv) * inv;
    t > 1e-9 && t < 1.0 - 1e-9
}

/// Do two triangles (sharing no vertex) intersect? Edge-vs-triangle both ways.
fn tri_tri(a: [V3; 3], b: [V3; 3]) -> bool {
    for k in 0..3 {
        if seg_tri_intersect(a[k], a[(k + 1) % 3], b[0], b[1], b[2]) || seg_tri_intersect(b[k], b[(k + 1) % 3], a[0], a[1], a[2]) {
            return true;
        }
    }
    false
}

/// (planarity, flatness) of a loop: see [`OpenLoop`].
fn loop_shape(pos: &[V3], lp: &[u32]) -> (f64, f64) {
    let pts: Vec<V3> = lp.iter().filter(|&&v| v != u32::MAX).map(|&v| pos[v as usize]).collect();
    if pts.len() < 3 {
        return (0.0, 0.0);
    }
    let c = scale(pts.iter().fold([0.0; 3], |a, &p| add(a, p)), 1.0 / pts.len() as f64);
    let mut nw = [0.0; 3];
    for i in 0..pts.len() {
        nw = add(nw, cross(sub(pts[i], c), sub(pts[(i + 1) % pts.len()], c)));
    }
    let area = 0.5 * norm(nw);
    let nn = normalize(nw);
    let mut diam: f64 = 0.0;
    let step = (pts.len() / 64).max(1);
    for i in (0..pts.len()).step_by(step) {
        for j in (0..pts.len()).step_by(step) {
            diam = diam.max(dist(pts[i], pts[j]));
        }
    }
    let pl = pts.iter().map(|&p| dot(sub(p, c), nn).abs()).fold(0.0, f64::max);
    if diam <= 0.0 {
        return (0.0, 0.0);
    }
    (pl / diam, area / (diam * diam))
}

type SealOut = (Vec<[u32; 3]>, Vec<V3>, SealStats);
/// A refused fill kept as a fallback: (pierced faces, fill faces, its new vertices, attempt kind).
type PiercedFill = (usize, Vec<[u32; 3]>, Vec<V3>, usize);

/// FYM-C1: the accepted kept faces (ids of `all_tris`) that cross a fill (the seal's pierce test, face side), sorted.
fn piercing_faces(ctx: &FillCtx, tri: &[[u32; 3]], bvh: &Bvh, accept: &(dyn Fn(u32) -> bool + Sync), all_tris: &[[u32; 3]]) -> Vec<u32> {
    let pos = ctx.pos;
    let mut ids: Vec<u32> = tri
        .par_iter()
        .flat_map_iter(|t| {
            let a = [ctx.p(t[0]), ctx.p(t[1]), ctx.p(t[2])];
            let (lo, hi) = bbox_of(&a);
            let mut cand = Vec::new();
            bvh.query_box(lo, hi, &mut cand);
            cand.retain(|&id| {
                if !accept(id) {
                    return false;
                }
                let u = all_tris[id as usize];
                !u.iter().any(|x| t.contains(x)) && tri_tri(a, [pos[u[0] as usize], pos[u[1] as usize], pos[u[2] as usize]])
            });
            cand
        })
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Seal one traced loop into `fills` (fill-orientation triangles; new vertices go to `ctx.new_pos`).
#[allow(clippy::too_many_arguments)]
fn seal_loop(
    ctx: &mut FillCtx,
    lp: &[u32],
    p: &CleanParams,
    bvh: &Bvh,
    accept: &(dyn Fn(u32) -> bool + Sync),
    all_tris: &[[u32; 3]],
    st: &mut SealStats,
    open: &mut Vec<OpenLoop>,
    fills: &mut Vec<[u32; 3]>,
) {
    let pos = ctx.pos;
    let nan = (f64::NAN, f64::NAN);
    let mut reject = |lp: &[u32], reason: &str, st: &mut SealStats, cos: (f64, f64)| {
        let pts: Vec<V3> = lp.iter().filter(|&&v| v != u32::MAX).map(|&v| pos[v as usize]).collect();
        let (lo, hi) = bbox_of(&pts);
        let (planarity, flatness) = loop_shape(pos, lp);
        let edges = lp.iter().filter(|&&v| v != u32::MAX).count();
        open.push(OpenLoop { edges, reason: reason.into(), planarity, flatness, fill_min_cos: cos.0, fill_mean_cos: cos.1, bbox_lo: lo, bbox_hi: hi });
        *st.open_reasons.entry(reason.into()).or_default() += 1;
    };
    if lp.last() == Some(&u32::MAX) {
        reject(lp, "not_closed", st, nan);
        return;
    }
    if !p.seal_force && (lp.len() > p.seal_big_max_edges || (!p.seal_big && lp.len() > p.seal_max_edges)) {
        reject(lp, "too_many_edges", st, nan);
        return;
    }
    // fill orientation: reverse the boundary direction; split at repeated vertices
    let q_all: Vec<u32> = lp.iter().rev().copied().collect();
    for q in split_simple(&q_all) {
        if q.len() < 3 {
            reject(&q, "slit", st, nan);
            continue;
        }
        let big = q.len() > p.seal_max_edges;
        let nl = newell(&*ctx, &q);
        // attempts: strict DP along the loop normal and along candidate normals in a cone around it (T210's
        // seal_big_dirs), relaxed DP, centroid fan, then the unconstrained DP and fan (self-intersection +
        // pierce checked), and with `seal_zip` the minimum-area fill of a big loop (FYM-FIX294)
        let mut done = false;
        let mut last = ("no_triangulation", nan);
        // the least-pierced refused fill: (pierced, fill tris, new vertices, attempt kind)
        let mut least_pierced: Option<PiercedFill> = None;
        // FYM-C1 `seal_force`: the first triangulation made, whatever refused it
        let mut first_any: Option<PiercedFill> = None;
        let dirs = candidate_normals(&*ctx, &q, nl, p.seal_big_dirs, p.seal_big_cone_deg);
        let n_dirs = dirs.len();
        // FYM-PERF350: a polygon above the DP size is split by chords with backtracking, and on a loop no direction can
        // fill, every direction pays the whole search. After the first direction the next ones are searched together,
        // one batch per thread count; a search reads only the state the attempts are rolled back to, and the results
        // are taken in direction order, so the outcome is the sequential one.
        let mut ahead: std::collections::VecDeque<Option<Vec<[u32; 3]>>> = Default::default();
        // Never double the first search. Probe only batches following failures;
        // even a triangulation rejected below turns probing off for later batches.
        let mut probe = true;
        for attempt in 0..n_dirs + 5 {
            let mk = ctx.mark();
            let (r, nref) = if let Some(&d) = dirs.get(attempt) {
                if attempt > 0 && q.len() > p.seal_dp_max {
                    if ahead.is_empty() {
                        let batch = &dirs[attempt..n_dirs.min(attempt + rayon::current_num_threads())];
                        let base: &FillCtx = ctx;
                        ahead = batch
                            .par_iter()
                            .map(|&d| fill_polygon(&mut base.fork(), &q, p.seal_dp_max, d, p.seal_big_min_cos, probe))
                            .collect::<Vec<_>>()
                            .into();
                    }
                    let r = ahead.pop_front().flatten();
                    if let Some(tri) = &r {
                        ctx.add_tris(tri);
                    }
                    (r, d)
                } else {
                    (fill_polygon(&mut *ctx, &q, p.seal_dp_max, d, p.seal_big_min_cos, false), d)
                }
            } else {
                match attempt - n_dirs {
                    0 => (fill_polygon(&mut *ctx, &q, p.seal_dp_max, nl, -0.2, false), nl),
                    1 => (fill_fan(&mut *ctx, &q, nl, -0.2), nl),
                    2 if p.seal_free => (fill_polygon(&mut *ctx, &q, p.seal_dp_max, nl, -2.0, false), nl),
                    3 if p.seal_free => (fill_fan(&mut *ctx, &q, nl, -2.0), nl),
                    4 if p.seal_zip && big && q.len() <= MAX_SEAL_ZIP => (fill_min_area(&mut *ctx, &q), nl),
                    _ => (None, nl),
                }
            };
            let attempt_kind = if attempt < n_dirs { 0 } else { attempt - n_dirs + 1 };
            let Some(tri) = r else {
                ctx.rollback(mk);
                continue;
            };
            probe = false;
            if p.seal_force && first_any.is_none() {
                first_any = Some((0, tri.clone(), ctx.new_pos[mk.1..].to_vec(), attempt_kind));
            }
            // fairness against the loop's area (Newell) normal
            let (mut aw, mut cw, mut mincos) = (0.0, 0.0, f64::INFINITY);
            for t in &tri {
                let raw = tri_normal_raw(ctx.p(t[0]), ctx.p(t[1]), ctx.p(t[2]));
                let ar = norm(raw);
                let cs = if ar > 0.0 { dot(raw, nref) / ar } else { -1.0 };
                mincos = mincos.min(cs);
                aw += ar;
                cw += ar * cs;
            }
            let mean = cw / aw.max(1e-300);
            let free = attempt_kind == 3 || attempt_kind == 4;
            let zip = attempt_kind == 5;
            if free && self_intersects(&*ctx, &tri) {
                ctx.rollback(mk);
                last = ("free_self_intersecting", (mincos, mean));
                continue;
            }
            if big && !free && !zip && mean < p.seal_big_mean_cos {
                ctx.rollback(mk);
                last = ("big_unfair", (mincos, mean));
                continue;
            }
            if p.seal_seethrough && see_through(&*ctx, &tri, bvh) {
                // the fill would plug an opening the original is see-through at (a drain slot, a handle)
                ctx.rollback(mk);
                last = ("see_through", (mincos, mean));
                if p.seal_force {
                    continue; // FYM-C1: the forced round closes openings too so every output stays watertight
                }
                least_pierced = None;
                break;
            }
            if (big || free) && p.seal_big_pierce {
                let pierced_n = tri.par_iter().filter(|t| {
                    let a = [ctx.p(t[0]), ctx.p(t[1]), ctx.p(t[2])];
                    let (lo, hi) = bbox_of(&a);
                    let mut ids = Vec::new();
                    bvh.query_box(lo, hi, &mut ids);
                    ids.iter().any(|&id| {
                        if !accept(id) {
                            return false;
                        }
                        let u = all_tris[id as usize];
                        if u.iter().any(|x| t.contains(x)) {
                            return false;
                        }
                        tri_tri(a, [pos[u[0] as usize], pos[u[1] as usize], pos[u[2] as usize]])
                    })
                }).count();
                if pierced_n > 0 {
                    if least_pierced.as_ref().is_none_or(|b| pierced_n < b.0) {
                        least_pierced = Some((pierced_n, tri.clone(), ctx.new_pos[mk.1..].to_vec(), attempt_kind));
                    }
                    ctx.rollback(mk);
                    last = ("big_pierced", (pierced_n as f64, tri.len() as f64));
                    continue;
                }
            }
            if big {
                st.sealed_big += 1;
            } else {
                st.sealed_small += 1;
            }
            if attempt_kind == 2 || attempt_kind == 4 {
                st.sealed_fan += 1;
            }
            if free {
                st.sealed_free += 1;
            }
            st.sealed_loops += 1;
            fills.extend(tri);
            done = true;
            break;
        }
        if !done {
            // FYM-C1: the kept faces that cross the least-pierced fill (for the closing rounds' erosion and census)
            let max_share = if p.seal_force { 1.0 } else { p.seal_pierce_max_share };
            let accept_lp = least_pierced.as_ref().is_some_and(|b| (b.0 as f64) <= max_share * b.1.len() as f64);
            if p.seal_collect_piercers && (!accept_lp || p.seal_force) {
                let piercers = match &least_pierced {
                    Some((_, tri, np, _)) => {
                        let m0 = ctx.new_pos.len();
                        ctx.new_pos.extend_from_slice(np);
                        let ids = piercing_faces(&*ctx, tri, bvh, accept, all_tris);
                        ctx.new_pos.truncate(m0);
                        ids
                    }
                    None => Vec::new(),
                };
                let (pt, ft) = least_pierced.as_ref().map(|b| (b.0, b.1.len())).unwrap_or((0, 0));
                st.refused.push(RefusedLoop {
                    verts: q.clone(),
                    reason: last.0.to_string(),
                    forced: p.seal_force && (accept_lp || first_any.is_some()),
                    fill_tris: ft,
                    pierced_tris: pt,
                    piercers,
                });
            }
            // every attempt was pierced: accept the least-pierced one when few of its faces are pierced (a
            // closed surface keeps an even ray parity where it crosses itself; an open hole does not)
            if let Some((pn, tri, np, kind)) = least_pierced.filter(|b| (b.0 as f64) <= max_share * b.1.len() as f64) {
                if p.seal_force && (pn as f64) > p.seal_pierce_max_share * tri.len() as f64 {
                    st.sealed_forced += 1;
                    st.forced_pierced_tris += pn;
                }
                ctx.new_pos.extend(np);
                ctx.add_tris(&tri);
                st.sealed_loops += 1;
                st.sealed_pierced += 1;
                st.pierced_fill_tris += pn;
                if big {
                    st.sealed_big += 1;
                } else {
                    st.sealed_small += 1;
                }
                if kind == 2 || kind == 4 {
                    st.sealed_fan += 1;
                }
                fills.extend(tri);
            } else if let Some((_, tri, np, _)) = first_any.filter(|_| p.seal_force && !is_collinear(&*ctx, &q)) {
                // FYM-C1 forced round: nothing pierced-only was made (self-intersecting / see-through / unfair fill)
                ctx.new_pos.extend(np);
                ctx.add_tris(&tri);
                st.sealed_loops += 1;
                st.sealed_forced += 1;
                if big {
                    st.sealed_big += 1;
                } else {
                    st.sealed_small += 1;
                }
                fills.extend(tri);
            } else if (p.fill != "minimal" || !p.close.is_empty()) && is_collinear(&*ctx, &q) {
                // FYM-H1: a collinear slit cannot be triangulated; `clean_pass` zips it (crate::fill::zip_slit).
                // FYM-KL2: also under `close: outer | force` (whose result must end closed) with the default fill
                st.slit_loops.push(q.clone());
            } else {
                reject(&q, last.0, st, last.1);
            }
        }
    }

}

#[allow(clippy::too_many_arguments)]
fn seal(
    pos: &[V3],
    kept: &[[u32; 3]],
    alive: &[bool],
    p: &CleanParams,
    bvh: &Bvh,
    accept: &(dyn Fn(u32) -> bool + Sync),
    all_tris: &[[u32; 3]],
) -> SealOut {
    let mut st = SealStats::default();
    let mut loops = trace_loops(kept, alive);
    if p.order_free {
        canonical_loop_order(pos, &mut loops);
    }
    st.loops_before = loops.len();
    let et = EdgeTable::build_masked(kept, |f| alive[f]);
    let mut outer = HashMap::new();
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() == 1 {
            let (f, i) = ((s[0] >> 2) as usize, (s[0] & 3) as usize);
            let t = kept[f];
            outer.insert(((t[i] as u64) << 32) | t[(i + 1) % 3] as u64, t[(i + 2) % 3]);
        }
    }
    // Loops are filled in parallel, each against the kept edges only, then merged in loop order. A loop's fill
    // depends on earlier fills only through edges joining two of ITS vertices; when an earlier fill added such an
    // edge, the loop is re-filled at merge time against everything added so far. The result equals the
    // sequential order exactly.
    type One = (Vec<[u32; 3]>, Vec<V3>, SealStats, Vec<OpenLoop>);
    let one = |lp: &Vec<u32>| -> One {
        let mut c = FillCtx { pos, new_pos: Vec::new(), keys: &et.keys, added: HashSet::new(), journal: Vec::new(), outer: &outer };
        let (mut s1, mut o1, mut f1) = (SealStats::default(), Vec::new(), Vec::new());
        seal_loop(&mut c, lp, p, bvh, accept, all_tris, &mut s1, &mut o1, &mut f1);
        (f1, c.new_pos, s1, o1)
    };
    let par: Vec<One> = loops.par_iter().map(one).collect();
    let mut g = FillCtx { pos, new_pos: Vec::new(), keys: &et.keys, added: HashSet::new(), journal: Vec::new(), outer: &outer };
    let mut added_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut fills = Vec::new();
    let mut open: Vec<OpenLoop> = Vec::new();
    let base = pos.len() as u32;
    for (lp, (f1, np1, s1, o1)) in loops.iter().zip(par) {
        let verts: HashSet<u32> = lp.iter().copied().filter(|&v| v != u32::MAX).collect();
        let conflict = verts.iter().any(|v| added_adj.get(v).is_some_and(|l| l.iter().any(|w| verts.contains(w))));
        let (f1, np1, s1, o1) = if conflict {
            st.refilled_after_conflict += 1;
            // sequential semantics: fill against everything added so far (new vertices straight into g)
            let before = g.new_pos.len();
            let mk = g.mark();
            let (mut s2, mut o2, mut f2) = (SealStats::default(), Vec::new(), Vec::new());
            seal_loop(&mut g, lp, p, bvh, accept, all_tris, &mut s2, &mut o2, &mut f2);
            let np2 = g.new_pos.split_off(before);
            g.rollback(mk); // the common path below re-adds the fill's edges (and their adjacency)
            // ids of g's new vertices were already global: map them back to local for the common path below
            let f2 = f2.into_iter().map(|t| t.map(|v| if v >= base { v - before as u32 } else { v })).collect();
            (f2, np2, s2, o2)
        } else {
            (f1, np1, s1, o1)
        };
        // remap the loop's new vertices (local ids base + k) to global ids
        let shift = g.new_pos.len() as u32;
        g.new_pos.extend(np1);
        for t in &f1 {
            let t = t.map(|v| if v >= base { v + shift } else { v });
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if g.keys.binary_search(&key(a, b)).is_err() && g.added.insert(key(a, b)) {
                    added_adj.entry(a).or_default().push(b);
                    added_adj.entry(b).or_default().push(a);
                }
            }
            fills.push(t);
        }
        st.sealed_loops += s1.sealed_loops;
        st.sealed_small += s1.sealed_small;
        st.sealed_big += s1.sealed_big;
        st.sealed_fan += s1.sealed_fan;
        st.sealed_free += s1.sealed_free;
        st.sealed_pierced += s1.sealed_pierced;
        st.pierced_fill_tris += s1.pierced_fill_tris;
        for (k, v) in s1.open_reasons {
            *st.open_reasons.entry(k).or_default() += v;
        }
        st.slit_loops.extend(s1.slit_loops);
        st.sealed_forced += s1.sealed_forced;
        st.forced_pierced_tris += s1.forced_pierced_tris;
        st.refused.extend(s1.refused);
        open.extend(o1);
    }
    let ctx = g;
    st.fill_tris = fills.len();
    st.new_vertices = ctx.new_pos.len();
    open.sort_by_key(|o| std::cmp::Reverse(o.edges));
    st.open_loops = open.len();
    st.open_edges = open.iter().map(|o| o.edges).sum();
    st.triage = open.into_iter().take(50).collect();
    (fills, ctx.new_pos, st)
}

// ------------------------------------------------------------------------------------------------ driver
/// Clean a raw mesh (unwelded is fine). Returns the cleaned mesh (welded positions; vertices no face uses
/// are removed) and the report.
pub fn clean(input: &TriMesh, p: &CleanParams, log: &dyn Fn(&str)) -> (TriMesh, CleanReport) {
    // no tables: `clean_impl` cannot fail (its only error source is the wedge carry)
    clean_impl(input, p, log, None).unwrap_or_else(|e| unreachable!("clean without attributes cannot fail: {e}"))
}

/// [`clean`] with optional per-corner tables (FYM-A2, `attrs::clean`): `attrs` is updated pass by pass to the
/// tables of the returned mesh. With `None` this is exactly the table-free clean.
pub(crate) fn clean_impl(
    input: &TriMesh,
    p: &CleanParams,
    log: &dyn Fn(&str),
    attrs: Option<&mut crate::attrs::WedgeAttrs>,
) -> crate::Result<(TriMesh, CleanReport)> {
    let t0 = Instant::now();
    crate::progress::stage_unknown("clean");
    let (pos, tris) = weld_for_clean(input, p);
    clean_welded(input.n_verts(), pos, tris, t0, p, log, attrs)
}

/// [`clean`] that takes the raw mesh: it is dropped right after the weld, so the raw copy (about 24 B per
/// triangle on a closed mesh) is not alive during the passes (FYM-G7, memory). Same output as [`clean`].
pub fn clean_owned(input: TriMesh, p: &CleanParams, log: &dyn Fn(&str)) -> (TriMesh, CleanReport) {
    let t0 = Instant::now();
    crate::progress::stage_unknown("clean");
    let (pos, tris) = weld_for_clean(&input, p);
    let n_raw = input.n_verts();
    drop(input);
    clean_welded(n_raw, pos, tris, t0, p, log, None)
        .unwrap_or_else(|e| unreachable!("clean without attributes cannot fail: {e}"))
}

/// FYM-C2: is every non-degenerate face of the welded input on an edge with exactly two faces of opposite
/// direction (closed, consistently oriented, edge-manifold)? The cheap test that decides whether the closed-input
/// retry may be needed (the full rule, signed volumes included, is checked only when the first result is open).
fn closed_oriented(tris: &[[u32; 3]]) -> bool {
    if tris.is_empty() {
        return false;
    }
    let et = EdgeTable::build(tris);
    (0..et.len()).into_par_iter().all(|e| {
        let s = et.incidences(e);
        s.len() == 2 && EdgeTable::forward(tris, s[0]) != EdgeTable::forward(tris, s[1])
    })
}

type Welded = (Vec<V3>, Vec<[u32; 3]>, Option<crate::attrs::WedgeAttrs>);

/// FYM-C2's copy of the welded input for the closed-input retry. FYM-FIX318: the big arrays live in an unnamed scratch
/// file (24 bytes per triangle of memory otherwise, more with attributes), bit for bit; if the file cannot be written
/// the copy stays in memory, as before.
enum RetrySnapshot {
    Memory(Welded),
    Scratch {
        file: scratch::Scratch,
        n_pos: usize,
        n_tris: usize,
        /// the tables without the arrays written to the file, and the array lengths in file order
        attrs: Option<(Box<crate::attrs::WedgeAttrs>, Vec<usize>)>,
    },
}

impl RetrySnapshot {
    fn take(
        dir: &std::path::Path,
        pos: &[V3],
        tris: &[[u32; 3]],
        attrs: Option<&crate::attrs::WedgeAttrs>,
        log: &dyn Fn(&str),
    ) -> Self {
        Self::write(dir, pos, tris, attrs).unwrap_or_else(|e| {
            log(&format!(
                "warning: the retry snapshot could not be written to '{}' ({e}): it is held in memory",
                dir.display()
            ));
            RetrySnapshot::Memory((pos.to_vec(), tris.to_vec(), attrs.cloned()))
        })
    }

    fn write(dir: &std::path::Path, pos: &[V3], tris: &[[u32; 3]], attrs: Option<&crate::attrs::WedgeAttrs>) -> std::io::Result<Self> {
        let mut w = scratch::Writer::create(dir)?;
        w.put(pos)?;
        w.put(tris)?;
        let attrs = match attrs {
            None => None,
            Some(a) => {
                let mut kept = Box::new(a.meta_only());
                kept.skin = a.skin.clone();
                kept.uv_extra = vec![Vec::new(); a.uv_extra.len()];
                let mut lens = vec![a.uv0.len(), a.normal.len(), a.color0.len()];
                lens.extend(a.uv_extra.iter().map(Vec::len));
                lens.push(a.material.len());
                w.put(&a.uv0)?;
                w.put(&a.normal)?;
                w.put(&a.color0)?;
                for set in &a.uv_extra {
                    w.put(set)?;
                }
                w.put(&a.material)?;
                Some((kept, lens))
            }
        };
        Ok(RetrySnapshot::Scratch { file: w.finish()?, n_pos: pos.len(), n_tris: tris.len(), attrs })
    }

    fn restore(self) -> std::io::Result<Welded> {
        let (file, n_pos, n_tris, attrs) = match self {
            RetrySnapshot::Memory(x) => return Ok(x),
            RetrySnapshot::Scratch { file, n_pos, n_tris, attrs } => (file, n_pos, n_tris, attrs),
        };
        let mut r = file.reader()?;
        let pos: Vec<V3> = r.get(n_pos)?;
        let tris: Vec<[u32; 3]> = r.get(n_tris)?;
        let attrs = match attrs {
            None => None,
            Some((mut a, lens)) => {
                let mut lens = lens.into_iter();
                let mut len = || lens.next().unwrap_or(0);
                a.uv0 = r.get(len())?;
                a.normal = r.get(len())?;
                a.color0 = r.get(len())?;
                for set in &mut a.uv_extra {
                    *set = r.get(len())?;
                }
                a.material = r.get(len())?;
                Some(*a)
            }
        };
        Ok((pos, tris, attrs))
    }
}

/// Fixed-size records streamed through an unnamed temporary file (FYM-FIX318).
mod scratch {
    use std::fs::File;
    use std::io::{BufReader, BufWriter, Read, Seek, Write};
    use std::path::{Path, PathBuf};

    /// One little-endian record; floats are stored as their bits.
    pub(super) trait Rec: Sized {
        const BYTES: usize;
        fn put(&self, b: &mut [u8]);
        fn get(b: &[u8]) -> Self;
    }
    macro_rules! rec_num {
        ($($t:ty),*) => {$(
            impl Rec for $t {
                const BYTES: usize = std::mem::size_of::<$t>();
                fn put(&self, b: &mut [u8]) {
                    b.copy_from_slice(&self.to_le_bytes());
                }
                fn get(b: &[u8]) -> Self {
                    let mut x = [0u8; std::mem::size_of::<$t>()];
                    x.copy_from_slice(b);
                    <$t>::from_le_bytes(x)
                }
            }
        )*};
    }
    rec_num!(u32, f32, f64);
    impl<T: Rec + Copy + Default, const N: usize> Rec for [T; N] {
        const BYTES: usize = N * T::BYTES;
        fn put(&self, b: &mut [u8]) {
            for (x, c) in self.iter().zip(b.chunks_exact_mut(T::BYTES)) {
                x.put(c);
            }
        }
        fn get(b: &[u8]) -> Self {
            let mut a = [T::default(); N];
            for (x, c) in a.iter_mut().zip(b.chunks_exact(T::BYTES)) {
                *x = T::get(c);
            }
            a
        }
    }

    /// The written file. Its name is removed right after creation where the OS allows it, else when this drops.
    pub(super) struct Scratch {
        file: File,
        left: Option<PathBuf>,
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            if let Some(p) = &self.left {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    impl Scratch {
        pub(super) fn reader(&self) -> std::io::Result<Reader<'_>> {
            (&self.file).rewind()?;
            Ok(Reader(BufReader::new(&self.file)))
        }
    }

    /// FYM-FIX328: a scratch file name that is still in the directory (the unlink at creation failed; never on Linux).
    /// Removed on drop, so an I/O error leaves no file behind.
    pub(super) struct Owned(pub(super) Option<PathBuf>);
    impl Owned {
        /// The name to remove, taken: nothing once it was handed on (or when there was none).
        pub(super) fn take_name(&mut self) -> Option<PathBuf> {
            self.0.take()
        }
    }
    impl Drop for Owned {
        fn drop(&mut self) {
            if let Some(p) = self.take_name() {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    pub(super) struct Writer {
        // field order: the file is closed before its name is removed
        out: BufWriter<File>,
        left: Owned,
    }
    impl Writer {
        pub(super) fn create(dir: &Path) -> std::io::Result<Self> {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let path = dir.join(format!("fymesher-retry-{}-{n}-{t}.tmp", std::process::id()));
            let mut o = std::fs::OpenOptions::new();
            // create_new: never follow or reuse an existing name
            o.read(true).write(true).create_new(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
            let file = o.open(&path)?;
            let left = std::fs::remove_file(&path).err().map(|_| path);
            Ok(Writer { out: BufWriter::new(file), left: Owned(left) })
        }
        pub(super) fn put<T: Rec>(&mut self, items: &[T]) -> std::io::Result<()> {
            let mut b = [0u8; 64];
            for x in items {
                x.put(&mut b[..T::BYTES]);
                self.out.write_all(&b[..T::BYTES])?;
            }
            Ok(())
        }
        pub(super) fn finish(self) -> std::io::Result<Scratch> {
            let Writer { out, mut left } = self;
            let file = out.into_inner().map_err(|e| e.into_error())?;
            Ok(Scratch { file, left: left.take_name() })
        }
    }

    pub(super) struct Reader<'a>(BufReader<&'a File>);
    impl Reader<'_> {
        pub(super) fn get<T: Rec>(&mut self, n: usize) -> std::io::Result<Vec<T>> {
            let mut b = [0u8; 64];
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                self.0.read_exact(&mut b[..T::BYTES])?;
                out.push(T::get(&b[..T::BYTES]));
            }
            Ok(out)
        }
    }
}

fn clean_welded(
    n_raw_verts: usize,
    pos: Vec<V3>,
    tris: Vec<[u32; 3]>,
    t0: Instant,
    p: &CleanParams,
    log: &dyn Fn(&str),
    mut attrs: Option<&mut crate::attrs::WedgeAttrs>,
) -> crate::Result<(TriMesh, CleanReport)> {
    // FYM-C2: the welded input is kept for a retry only when it is closed (the retry needs it unchanged)
    // FYM-FIX318 (memory): kept in a scratch file, read back only when the retry runs
    let snap = if !p.orient_closed && closed_oriented(&tris) {
        Some(RetrySnapshot::take(&crate::scratch_dir::resolve(), &pos, &tris, attrs.as_deref(), log))
    } else {
        None
    };
    let (out, mut rep) = clean_welded_once(n_raw_verts, pos, tris, t0, p, log, attrs.as_deref_mut())?;
    let Some(snap) = snap else { return Ok((out, rep)) };
    let wo = crate::watertight::topo_summary(&out);
    if wo.watertight {
        return Ok((out, rep));
    }
    let (pos0, tris0, attrs0) = match snap.restore() {
        Ok(x) => x,
        Err(e) => {
            log(&format!("warning: closed input, open result, but the retry snapshot could not be read back ({e}): no retry, the first result stays"));
            return Ok((out, rep));
        }
    };
    let input = TriMesh::new(pos0, tris0);
    if !crate::watertight::topo_summary(&input).watertight {
        return Ok((out, rep));
    }
    let first_seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "closed input, open result ({} boundary, {} non-manifold, {} inconsistent edges): retry with orient_closed",
        wo.boundary_edges, wo.nonmanifold_edges, wo.inconsistent_edges
    ));
    let TriMesh { positions: pos0, triangles: tris0 } = input;
    let p2 = CleanParams { orient_closed: true, ..p.clone() };
    let mut a2 = attrs0;
    crate::progress::stage("clean.closed_retry");
    crate::progress::tick(0, p2.passes.max(1));
    let t1 = Instant::now();
    let (out2, mut rep2) = clean_welded_once(n_raw_verts, pos0, tris0, t1, &p2, log, a2.as_mut())?;
    let w2 = crate::watertight::topo_summary(&out2);
    let st = ClosedRetryStats {
        first_boundary_edges: wo.boundary_edges,
        first_nonmanifold_edges: wo.nonmanifold_edges,
        first_inconsistent_edges: wo.inconsistent_edges,
        first_nonpositive_volume_components: wo.nonpositive_volume_components,
        first_faces: out.n_faces(),
        retry_boundary_edges: w2.boundary_edges,
        retry_nonmanifold_edges: w2.nonmanifold_edges,
        retry_inconsistent_edges: w2.inconsistent_edges,
        retry_nonpositive_volume_components: w2.nonpositive_volume_components,
        retry_watertight: w2.watertight,
        accepted: w2.watertight,
        first_seconds,
        retry_seconds: t1.elapsed().as_secs_f64(),
    };
    log(&format!("closed-input retry: watertight {} ({} boundary edges){}", w2.watertight, w2.boundary_edges, if w2.watertight { "; its result is the output" } else { "; the first result stays" }));
    if w2.watertight {
        if let (Some(a), Some(b)) = (attrs, a2) {
            *a = b;
        }
        rep2.params = p.clone();
        rep2.seconds = t0.elapsed().as_secs_f64();
        rep2.closed_retry = Some(st);
        return Ok((out2, rep2));
    }
    rep.seconds = t0.elapsed().as_secs_f64();
    rep.closed_retry = Some(st);
    Ok((out, rep))
}

fn restored_input_share(used: &[bool], n_input_verts: usize) -> (usize, f64) {
    // Before skin re-indexing, seal fans append their centroids after the input vertices.
    let count = used.iter().filter(|x| **x).count();
    let input = used.iter().take(n_input_verts).filter(|x| **x).count();
    (input, input as f64 / count.max(1) as f64)
}

#[test]
fn clean_restored_share_excludes_fan_centroid_and_unused_input() {
    assert_eq!(restored_input_share(&[true, false, true, true, true], 4), (3, 0.75));
}

fn clean_welded_once(
    n_raw_verts: usize,
    mut pos: Vec<V3>,
    tris: Vec<[u32; 3]>,
    t0: Instant,
    p: &CleanParams,
    log: &dyn Fn(&str),
    mut attrs: Option<&mut crate::attrs::WedgeAttrs>,
) -> crate::Result<(TriMesh, CleanReport)> {
    let mut rep = CleanReport { params: p.clone(), tris_in: tris.len(), welded_verts: pos.len(), ..Default::default() };
    log(&format!("weld: {} -> {} vertices, {} faces", n_raw_verts, pos.len(), tris.len()));
    let mut parts = InputParts::of(&tris, pos.len());
    let mut cur = tris;
    if p.cut_nonmanifold {
        // FYM-A11: before the passes (and before the keep_closed snapshot): drop doubled faces, cut the rest
        let mut st = NonmanifoldCutStats { nonmanifold_edges_in: nonmanifold_edge_count(&cur), ..Default::default() };
        let (dup, opp) = winding_duplicates(&cur);
        st.opposite_duplicate_pairs = opp;
        st.same_winding_duplicates_dropped = dup.iter().filter(|d| **d).count();
        if st.same_winding_duplicates_dropped > 0 {
            let src: Vec<Option<(u32, bool)>> =
                (0..cur.len()).filter(|&f| !dup[f]).map(|f| Some((f as u32, false))).collect();
            let next: Vec<[u32; 3]> = (0..cur.len()).filter(|&f| !dup[f]).map(|f| cur[f]).collect();
            if let Some(a) = attrs.as_deref_mut() {
                *a = crate::attrs::clean::carry_pass_tracked(a, &cur, &next, &src, &pos, false)?.0;
            }
            cur = next;
        }
        if st.nonmanifold_edges_in > 0 {
            // a vertex-only remap: faces keep their order and corners, so the tables need nothing
            let (paired, unpaired, split, why) = cut_nonmanifold(&mut pos, &mut cur);
            st.reasons = why;
            st.edges_paired = paired;
            st.edges_unpaired = unpaired;
            st.vertices_split = split;
            st.nonmanifold_edges_after = nonmanifold_edge_count(&cur);
        }
        log(&format!(
            "cut_nonmanifold: {} non-manifold edges, {} doubled faces dropped, {} opposite pairs, {} edges cut, {} unpaired, {} vertex copies",
            st.nonmanifold_edges_in, st.same_winding_duplicates_dropped, st.opposite_duplicate_pairs, st.edges_paired, st.edges_unpaired, st.vertices_split
        ));
        rep.nonmanifold_cut = Some(st);
    }
    if p.cut_sheets {
        // FYM-A13: a vertex-only remap after the A11 cut (faces keep order and corners: tables need nothing)
        let st = cut_sheets(&mut pos, &mut cur);
        log(&format!(
            "cut_sheets: {} non-manifold edges, {} separated ({} sheet copies), {} vertices split into {} copies, {} non-manifold edges left, components {} -> {}",
            st.nonmanifold_edges_in, st.edges_separated, st.edge_copies, st.vertices_split, st.vertex_copies, st.nonmanifold_edges_after, st.components_in, st.components_after
        ));
        rep.sheet_cut = Some(st);
    }
    // FYM-DG3 keep_inner_parts: deliberate inner parts are set aside (own positions, faces, tables) and put back at the end
    // FYM-K1: on by default (`inner_parts: keep`); the report section only when something was found (default bytes of
    // inputs without inner parts) or the alias asked for it
    // (validated by the callers: `clean.t210`'s parse_params, the `clean` command; an invalid value keeps)
    let keep_inner = p.keeps_inner_parts().unwrap_or(true);
    let aside: Option<SetAside> = if keep_inner {
        let (sa, st) = set_aside_inner_parts(&pos, &mut cur, attrs.as_deref_mut())?;
        if st.found > 0 || p.keep_inner_parts == Some(true) {
            log(&format!(
                "inner_parts keep: {} inner part(s) found{}, {} set aside ({} faces), {} not consistently oriented",
                st.found,
                if st.generated_shell { " (advisory: layers match generated_shell; kept by default)" } else { "" },
                st.components,
                st.faces,
                st.not_oriented
            ));
            rep.inner_parts_kept = Some(st);
        }
        Some(sa)
    } else {
        None
    };
    // FYM-GM1b keep_closed: the welded input and its tables, for the restore after the passes.
    // FYM-I12: watertight in / out use WT1's `watertight::topo_summary` so step detail and run-level `watertight_check` share one definition.
    let keep0: Option<(bool, Vec<[u32; 3]>, Option<crate::attrs::WedgeAttrs>)> = if p.keep_closed {
        let wt0 = crate::watertight::topo_summary(&TriMesh::new(pos.clone(), cur.clone())).watertight;
        Some((wt0, cur.clone(), attrs.as_deref().cloned()))
    } else {
        None
    };
    // FYM-GM1v: when coordinates sit far from the origin (`f32` ULP > 5 % of `p.eps`), center around an integer grid
    // origin during the `f32` BVH ray passes so `(cf + eps * n) as f32` cannot round backward behind its own face.
    let max_abs = pos.iter().flat_map(|q| q.iter().map(|x| x.abs())).fold(0.0f64, f64::max);
    // (origin, positions before the shift, their parts: the passes keep the ids, `close` may not)
    let shift_origin: Option<(V3, Vec<V3>, Vec<u32>)> = if (max_abs as f32 * f32::EPSILON) as f64 > 0.05 * p.eps {
        let (lo, hi) = bbox_of(&pos);
        let m = mid(lo, hi);
        let org = [m[0].round(), m[1].round(), m[2].round()];
        let saved = pos.clone();
        for q in &mut pos {
            *q = sub(*q, org);
        }
        Some((org, saved, parts.of_vertex.clone()))
    } else {
        None
    };
    let mut first_kept = 0usize;
    let fill_mode = crate::fill::FillMode::parse(&p.fill).unwrap_or(crate::fill::FillMode::Minimal);
    // FYM-H1: refine / fair need the fill faces of every pass (the face-origin map), like the attribute carry
    let close_on = p.close == "outer" || p.close == "force";
    let n_input_verts = pos.len();
    let track_src = attrs.is_some() || fill_mode != crate::fill::FillMode::Minimal || close_on;
    let mut ever_fill: Vec<bool> = if track_src { vec![false; cur.len()] } else { Vec::new() };
    let mut ever_unresolved: Vec<bool> = if track_src { vec![false; cur.len()] } else { Vec::new() };
    // FYM-C3: escape memo across passes (exact: only the order rays are tried in changes)
    let mut memo: Option<EscapeMemo> = (escape_memo_on() && p.passes > 1 && p.min_escapes > 0).then(EscapeMemo::default);
    for i in 0..p.passes.max(1) {
        crate::progress::tick(i, p.passes.max(1));
        let n_in = cur.len();
        let memo_last_at = if i + 1 >= p.passes.max(1) {
            Some(usize::MAX)
        } else {
            // the loop always goes on after the first pass; a later one may stop it
            (i > 0).then(|| (p.passes_stop * n_in as f64).max(0.0) as usize)
        };
        let po = clean_pass(&mut pos, &mut cur, p, log, track_src, memo.as_mut(), memo_last_at);
        #[cfg(test)]
        MEMO_CAPACITIES.with_borrow_mut(|v| v.extend(memo.as_ref().map(|mm| mm.map.capacity())));
        let dropped = po.stats.dropped;
        if i == 0 {
            rep.boundary_edges_after_drop = po.stats.boundary_edges_after_drop;
            first_kept = n_in - dropped;
        }
        rep.passes.push(po.stats);
        if track_src {
            let new_unres = match attrs.as_deref_mut() {
                Some(a) => {
                    let (next_a, nu) = crate::attrs::clean::carry_pass_tracked(a, &cur, &po.tris, &po.src, &pos, false)?;
                    *a = next_a;
                    nu
                }
                None => vec![false; po.tris.len()],
            };
            ever_fill = po
                .src
                .iter()
                .map(|s| match *s {
                    None => true,
                    Some((f, _)) => ever_fill[f as usize],
                })
                .collect();
            ever_unresolved = po
                .src
                .iter()
                .enumerate()
                .map(|(k, s)| match *s {
                    None => new_unres[k],
                    Some((f, _)) => ever_unresolved[f as usize],
                })
                .collect();
        }
        cur = po.tris;
        let _ = po.why;
        if i > 0 && (dropped as f64) <= p.passes_stop * n_in as f64 {
            break;
        }
    }
    drop(memo);
    if let Some((wt0, tris0, attrs0)) = keep0 {
        crate::progress::stage("clean.keep_closed");
        let n_cur = cur.len();
        let (all, mut st) = restore_closing_regions(&tris0, &cur);
        st.input_watertight = wt0;
        if all.len() > n_cur {
            log(&format!("keep_closed: {} region(s), {} face(s) put back; boundary edges {} -> {}", st.restored_regions, st.restored_faces, st.boundary_edges_before, st.boundary_edges_after));
            if let (Some(a), Some(a0)) = (attrs.as_deref_mut(), attrs0.as_ref()) {
                // the restored faces carry their own input corners (bit copies; reversed faces swap corners 1 and 2)
                let src: HashMap<[u32; 3], u32> = restored_sources(&tris0, &all[n_cur..]);
                let zf: Vec<crate::zip::ZipFace> = all[n_cur..]
                    .iter()
                    .map(|t| {
                        let (f, flip) = match src.get(t) {
                            Some(&f) => (f, false),
                            None => (src[&[t[0], t[2], t[1]]], true),
                        };
                        let bary = if flip { [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]] } else { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };
                        crate::zip::ZipFace { src: f, bary }
                    })
                    .collect();
                let extra = crate::zip::carry_attrs(a0, &zf);
                append_tables(a, &extra);
            }
            if track_src {
                ever_fill.resize(all.len(), false);
                ever_unresolved.resize(all.len(), false);
            }
            cur = all;
            if st.boundary_edges_after > 0 {
                // one seal-only pass (every face kept, no strip / repairs) closes the small loops the restore left
                // (the input's own open edges, faces left out at its non-manifold edges)
                crate::progress::stage("clean.keep_closed_seal");
                let ps = CleanParams {
                    min_escapes: 0,
                    strip: false,
                    strip_after_seal: false,
                    repair_k3: false,
                    repair_partner: false,
                    repair_patches: false,
                    ..p.clone()
                };
                let po = clean_pass(&mut pos, &mut cur, &ps, log, track_src, None, None);
                if track_src {
                    let new_unres = match attrs.as_deref_mut() {
                        Some(a) => {
                            let (next_a, nu) = crate::attrs::clean::carry_pass_tracked(a, &cur, &po.tris, &po.src, &pos, false)?;
                            *a = next_a;
                            nu
                        }
                        None => vec![false; po.tris.len()],
                    };
                    ever_fill = po
                        .src
                        .iter()
                        .map(|s| match *s {
                            None => true,
                            Some((f, _)) => ever_fill[f as usize],
                        })
                        .collect();
                    ever_unresolved = po
                        .src
                        .iter()
                        .enumerate()
                        .map(|(k, s)| match *s {
                            None => new_unres[k],
                            Some((f, _)) => ever_unresolved[f as usize],
                        })
                        .collect();
                }
                cur = po.tris;
                let ec = edges::boundary_count(&cur, |_| true);
                st.seal_pass_boundary_edges = Some(ec);
                st.boundary_edges_after = ec;
                rep.passes.push(po.stats);
            }
        }
        rep.keep_closed = Some(st);
    }
    if close_on {
        // Undoing just the last cap would leave an enlarged hole. Keep the pre-erosion surface and its trackers.
        let reject_crossings = p.close_reject_crossings && p.close == "outer" && edges::boundary_count(&cur, |_| true) > 0;
        let snap = (p.close_max_hidden_gain > 0.0 || reject_crossings)
            .then(|| (pos.clone(), cur.clone(), attrs.as_deref().cloned(), ever_fill.clone(), ever_unresolved.clone(), parts.clone()));
        let mut cs = close_outer(&mut pos, &mut cur, p, log, attrs.as_deref_mut(), &mut ever_fill, &mut ever_unresolved, n_input_verts, &mut parts)?;
        if let Some((pos0, cur0, ..)) = snap.as_ref().filter(|_| !cs.undone && p.close_max_hidden_gain > 0.0) {
            let (h0, a0) = hidden_area(pos0, cur0)?;
            let (h1, _) = hidden_area(&pos, &cur)?;
            let gain = (h1 - h0) / a0.max(f64::MIN_POSITIVE);
            cs.hidden_area_before = Some(h0);
            cs.hidden_area_after = Some(h1);
            cs.hidden_gain = Some(gain);
            if gain > p.close_max_hidden_gain {
                log(&format!(
                    "close undone: it hid {:.4} of the surface's area (hidden {h0:.6} -> {h1:.6}), above close_max_hidden_gain {}",
                    gain, p.close_max_hidden_gain
                ));
                cs.undone = true;
            }
        }
        if let Some((pos0, cur0, attrs0, ef0, eu0, parts0)) = snap.filter(|_| cs.undone) {
            let restored = TriMesh::new(pos0, cur0);
            let summary = crate::watertight::topo_summary(&restored);
            cs.boundary_edges_after = summary.boundary_edges;
            cs.nonmanifold_edges_after = summary.nonmanifold_edges;
            cs.components_after = summary.components;
            cs.watertight_after = summary.watertight;
            cs.fill_faces = ef0.iter().filter(|x| **x).count();
            let mut used = vec![false; restored.n_verts()];
            for &v in restored.triangles.iter().flatten() {
                used[v as usize] = true;
            }
            (cs.input_vertices, cs.input_vertex_share) = restored_input_share(&used, n_input_verts);
            pos = restored.positions;
            cur = restored.triangles;
            if let (Some(a), Some(a0)) = (attrs.as_deref_mut(), attrs0) {
                *a = a0;
            }
            ever_fill = ef0;
            ever_unresolved = eu0;
            parts = parts0;
        }
        rep.close = Some(cs);
    }
    if fill_mode != crate::fill::FillMode::Minimal && ever_fill.iter().any(|x| *x) {
        // FYM-H1: Liepa refinement (+ fairing) of the final fill patches, once, after the passes: refining inside a
        // pass hands the next pass's visibility test many small fill faces, and re-dropping them re-opens loops
        // the pass then cannot re-seal (measured on hi3dgen-ornate-harp: closed -> 261 open edges).
        let order: Vec<usize> = (0..cur.len()).filter(|&f| !ever_fill[f]).chain((0..cur.len()).filter(|&f| ever_fill[f])).collect();
        let nk = cur.len() - ever_fill.iter().filter(|x| **x).count();
        let mut faces: Vec<[u32; 3]> = order.iter().map(|&f| cur[f]).collect();
        let fs = crate::fill::refine_fair(&mut pos, &mut faces, nk, fill_mode, crate::bounds::MAX_FILL_NEW_VERTS);
        log(&format!(
            "fill {}: {} patches, {} -> {} fill faces, {} new vertices, {} swaps, {} faired ({}, residual {:.1e}, {} reverted)",
            fs.mode, fs.patches, fs.fill_faces_in, fs.fill_faces, fs.refine_new_vertices, fs.relax_swaps, fs.faired_vertices, fs.solver,
            fs.cg_rel_residual, fs.fair_reverted_patches
        ));
        if let Some(a) = attrs.as_deref_mut() {
            let src: Vec<Option<(u32, bool)>> =
                order[..nk].iter().map(|&f| Some((f as u32, false))).chain(std::iter::repeat_n(None, faces.len() - nk)).collect();
            let (next_a, nu) = crate::attrs::clean::carry_pass_tracked_fill(a, &cur, &faces, &src, &pos, false, true)?;
            *a = next_a;
            ever_unresolved = order[..nk].iter().map(|&f| ever_unresolved[f]).chain(nu[nk..].iter().copied()).collect();
        }
        ever_fill = (0..faces.len()).map(|i| i >= nk).collect();
        cur = faces;
        rep.fill = Some(fs);
    }
    if let Some(sa) = &aside {
        // FYM-DG3: the set-aside faces come back last (their tables too); they were never filled
        if let (Some(a), Some(e)) = (attrs.as_deref_mut(), sa.attrs.as_ref()) {
            append_tables(a, e);
        }
        if track_src {
            ever_fill.resize(cur.len() + sa.tris.len(), false);
            ever_unresolved.resize(cur.len() + sa.tris.len(), false);
        }
    }
    if let Some(a) = attrs {
        crate::attrs::clean::record_fill_notes_mode(a, &ever_fill, &ever_unresolved, fill_mode != crate::fill::FillMode::Minimal);
    }
    if let Some((org, saved, labels)) = shift_origin {
        for (i, q) in pos.iter_mut().enumerate() {
            if i < saved.len() && sub(saved[i], org) == *q {
                *q = saved[i];
            } else {
                *q = add(*q, org);
            }
        }
        parts.shift_back(org, &saved, &labels);
    }
    if let Some(sa) = aside {
        let off = pos.len() as u32;
        pos.extend(sa.pos);
        cur.extend(sa.tris.iter().map(|t| t.map(|v| v + off)));
        // FYM-K1: the last pass reports the output face count (contract of clean_g9); the set-aside faces are part of it
        if let Some(last) = rep.passes.last_mut() {
            last.tris_out += sa.tris.len();
        }
    }
    rep.parts_dropped = parts.dropped(&pos, &cur, p.strip_max_tris);
    let mut out = TriMesh::new(pos, cur);
    out.remove_unreferenced();
    rep.tris_out = out.n_faces();
    rep.boundary_edges_final = rep.passes.last().map(|s| s.boundary_edges_final).unwrap_or(0);
    if let Some(k) = &mut rep.keep_closed {
        k.output_watertight = crate::watertight::topo_summary(&out).watertight;
        rep.boundary_edges_final = k.boundary_edges_after;
    }
    if let Some(c) = &rep.close {
        rep.boundary_edges_final = c.boundary_edges_after;
    }
    rep.open_share_of_drop =
        if rep.boundary_edges_after_drop > 0 { rep.boundary_edges_final as f64 / rep.boundary_edges_after_drop as f64 } else { 0.0 };
    rep.kept_share = first_kept as f64 / rep.tris_in.max(1) as f64;
    rep.seconds = t0.elapsed().as_secs_f64();
    Ok((out, rep))
}

// ------------------------------------------------------------------------------------------------ keep_inner_parts (FYM-DG3)

/// The inner parts taken out of the pass input: own positions (bit copies of the welded input), local faces, tables.
struct SetAside {
    pos: Vec<V3>,
    tris: Vec<[u32; 3]>,
    attrs: Option<crate::attrs::WedgeAttrs>,
}

/// FYM-DG3 (`CleanParams::keep_inner_parts`): remove from `cur` (and from `attrs`) every component that diagnose's
/// layers verdict calls an inner part ([`crate::diagnose::layers::inner_part_components`], the shared test) and that is
/// a closed, consistently oriented, positive-volume 2-manifold ([`closed_component_faces`]); return them.
fn set_aside_inner_parts(
    pos: &[V3],
    cur: &mut Vec<[u32; 3]>,
    attrs: Option<&mut crate::attrs::WedgeAttrs>,
) -> crate::Result<(SetAside, InnerPartsStats)> {
    let t0 = Instant::now();
    let (lab, inner, signals) = crate::diagnose::layers::inner_part_components_with_signals(pos, cur);
    let mut st = InnerPartsStats { found: inner.iter().filter(|x| **x).count(), ..Default::default() };
    let mut sa = SetAside { pos: Vec::new(), tris: Vec::new(), attrs: None };
    // FYM-K1 / FYM-K1v: record generated_shell as advisory; under the conservative default (`keep`), closed oriented
    // inner_part components are still set aside and kept (only `inner_parts: drop` removes them).
    st.generated_shell = st.found > 0 && crate::diagnose::layers::generated_shell(&signals);
    if st.found == 0 {
        st.seconds = t0.elapsed().as_secs_f64();
        return Ok((sa, st));
    }
    let et = EdgeTable::build(cur);
    let min_area = degen_area(pos);
    let degen: Vec<bool> = cur.iter().map(|&t| face_nc(pos, t, min_area).2).collect();
    let ccf = closed_component_faces(pos, cur, &et, &degen);
    drop((et, degen));
    let mut ok = inner;
    for (f, &l) in lab.iter().enumerate() {
        if !ccf[f] {
            ok[l as usize] = false;
        }
    }
    st.components = ok.iter().filter(|x| **x).count();
    st.not_oriented = st.found - st.components;
    let out: Vec<bool> = lab.iter().map(|&l| ok[l as usize]).collect();
    st.faces = out.iter().filter(|x| **x).count();
    if st.faces > 0 {
        let mut vmap: HashMap<u32, u32> = HashMap::new();
        for f in (0..cur.len()).filter(|&f| out[f]) {
            let t = cur[f].map(|v| {
                *vmap.entry(v).or_insert_with(|| {
                    sa.pos.push(pos[v as usize]);
                    (sa.pos.len() - 1) as u32
                })
            });
            sa.tris.push(t);
        }
        let next: Vec<[u32; 3]> = (0..cur.len()).filter(|&f| !out[f]).map(|f| cur[f]).collect();
        if let Some(a) = attrs {
            let zf: Vec<crate::zip::ZipFace> = (0..cur.len())
                .filter(|&f| out[f])
                .map(|f| crate::zip::ZipFace { src: f as u32, bary: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] })
                .collect();
            sa.attrs = Some(crate::zip::carry_attrs(a, &zf));
            let src: Vec<Option<(u32, bool)>> = (0..cur.len()).filter(|&f| !out[f]).map(|f| Some((f as u32, false))).collect();
            *a = crate::attrs::clean::carry_pass_tracked(a, cur, &next, &src, pos, false)?.0;
        }
        *cur = next;
    }
    st.seconds = t0.elapsed().as_secs_f64();
    Ok((sa, st))
}

// ------------------------------------------------------------------------------------------------ close: outer (FYM-C1)

/// FYM-C1: one open loop at the start of the closing rounds, classified by what refused its fill.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct LoopCensus {
    pub edges: usize,
    /// the seal's last refusal reason in the first closing round
    pub reason: String,
    /// `crossing_layer` (the loop's rim crosses other kept faces: two layers of the surface intersect there, the
    /// dropped part of this wall lay under the other one), `near_fold` (the fill's piercers lie near the loop but the
    /// rim itself crosses nothing), `through_body` (the fill cuts through a far part of the body), `see_through`
    /// (rays along the fill escape on both sides: a real opening), `unfilled` (no pierced fill was made: unfair or
    /// self-intersecting triangulations only)
    pub class: String,
    pub fill_tris: usize,
    pub pierced_tris: usize,
    pub piercers: usize,
    /// piercing faces within [`CLOSE_NEAR_RINGS`] vertex rings of the loop
    pub piercers_near: usize,
    /// smallest vertex-ring distance of a piercing face from the loop (u32::MAX: none within 64 rings)
    pub piercer_min_ring: u32,
    /// piercing faces in the loop's own edge-connected component
    pub piercers_same_component: usize,
    /// faces of the loop's rim (a vertex on the loop or one ring off) that cross a kept face they share no vertex with
    pub rim_crossing_faces: usize,
    pub planarity: f64,
    pub flatness: f64,
    pub bbox_lo: V3,
    pub bbox_hi: V3,
}

/// FYM-C1: one closing round.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct CloseRound {
    pub forced: bool,
    pub boundary_edges_before: usize,
    pub loops_before: usize,
    pub sealed_loops: usize,
    pub refused_loops: usize,
    pub forced_loops: usize,
    pub forced_pierced_tris: usize,
    pub fill_tris: usize,
    pub boundary_edges_after: usize,
    /// faces removed after the round (MeshFix erosion: near piercers and their vertex ring)
    pub eroded_faces: usize,
    /// faces of debris components the round's post-seal strip removed
    pub stripped_faces: usize,
    pub seconds: f64,
}

/// FYM-C1: what `close: outer | force` did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CloseStats {
    pub mode: String,
    pub boundary_edges_before: usize,
    pub loops_before: usize,
    pub census: Vec<LoopCensus>,
    pub classes: std::collections::BTreeMap<String, usize>,
    pub rounds: Vec<CloseRound>,
    /// the clean-pass report of every closing round
    pub round_passes: Vec<PassStats>,
    pub eroded_faces: usize,
    /// `skin.outer` on the closed result (`outer` only; absent when it changed nothing or was not run)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skin: Option<crate::skin::SkinReport>,
    /// FYM-C3: the local arrangement of the fill faces' self-crossings before `skin.outer` (absent when off / none)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub self_crossings: Option<crate::skin::SelfCrossReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skin_error: Option<String>,
    /// FYM-C3b: the opt-in steps (`close_resolve_fill_crossings`, `close_skin_arrangement`) gave a less watertight
    /// result than the default path, so the default path's result was used (absent otherwise)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optin_fallback: Option<String>,
    /// the post-seal strip rule applied once more at the end (with `strip_after_seal`)
    pub stripped_components: usize,
    pub stripped_faces: usize,
    pub boundary_edges_after: usize,
    pub nonmanifold_edges_after: usize,
    pub components_after: usize,
    pub watertight_after: bool,
    /// faces of the result that are fill faces (any pass or round), and their share
    pub fill_faces: usize,
    /// output vertices that sit exactly on an input vertex position, and their share of all output vertices
    pub input_vertices: usize,
    pub input_vertex_share: f64,
    pub seconds: f64,
    /// FYM-GM4b `close_max_hidden_gain` (absent when off): hidden area (score 0, 64 directions) before and after the
    /// closing, and their difference as a share of the area before
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_area_before: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_area_after: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_gain: Option<f64>,
    /// Restored the pre-close surface because of hidden area or unresolved fill crossings.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub undone: bool,
}

/// FYM-GM4b: (hidden area, total area) of a surface: faces with visibility score 0 over the default 64 directions.
fn hidden_area(pos: &[V3], cur: &[[u32; 3]]) -> crate::Result<(f64, f64)> {
    let m = TriMesh::new(pos.to_vec(), cur.to_vec());
    let vis = crate::visibility::face_visibility(&m, &crate::visibility::VisParams::default())?;
    let (mut h, mut a) = (0.0f64, 0.0f64);
    for (f, t) in cur.iter().enumerate() {
        let ar = 0.5 * norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]));
        a += ar;
        if vis.score[f] == 0.0 {
            h += ar;
        }
    }
    Ok((h, a))
}

/// Vertex -> faces (CSR).
fn vertex_faces(tris: &[[u32; 3]], n: usize) -> (Vec<u32>, Vec<u32>) {
    let mut off = vec![0u32; n + 1];
    for t in tris {
        for &v in t {
            off[v as usize + 1] += 1;
        }
    }
    let mut acc = 0u32;
    for o in off.iter_mut() {
        acc += *o;
        *o = acc;
    }
    let mut fill = off.clone();
    let mut adj = vec![0u32; off[n] as usize];
    for (f, t) in tris.iter().enumerate() {
        for &v in t {
            adj[fill[v as usize] as usize] = f as u32;
            fill[v as usize] += 1;
        }
    }
    (off, adj)
}

/// Vertex rings around `seed` (ring 0 = the seed vertices) up to `max_rings`, at most `cap` vertices: vertex -> ring.
fn vertex_rings(seed: &[u32], tris: &[[u32; 3]], vf: &(Vec<u32>, Vec<u32>), max_rings: u32, cap: usize) -> HashMap<u32, u32> {
    let mut ring: HashMap<u32, u32> = HashMap::new();
    let mut front: Vec<u32> = Vec::new();
    for &v in seed {
        if ring.insert(v, 0).is_none() {
            front.push(v);
        }
    }
    for r in 1..=max_rings {
        let mut next = Vec::new();
        for &v in &front {
            for &f in &vf.1[vf.0[v as usize] as usize..vf.0[v as usize + 1] as usize] {
                for &w in &tris[f as usize] {
                    if let std::collections::hash_map::Entry::Vacant(e) = ring.entry(w) {
                        e.insert(r);
                        next.push(w);
                    }
                }
            }
        }
        if next.is_empty() || ring.len() > cap {
            break;
        }
        front = next;
    }
    ring
}

fn face_ring(t: [u32; 3], ring: &HashMap<u32, u32>) -> u32 {
    t.iter().filter_map(|v| ring.get(v).copied()).min().unwrap_or(u32::MAX)
}

/// The census of the loops one seal-only round refused (on that round's input mesh).
fn loop_census(pos: &[V3], tris: &[[u32; 3]], refused: &[RefusedLoop]) -> Vec<LoopCensus> {
    if refused.is_empty() {
        return Vec::new();
    }
    let vf = vertex_faces(tris, pos.len());
    let et = EdgeTable::build(tris);
    let (lab, _) = edges::face_components(tris, &et, |_| true);
    drop(et);
    let bvh = Bvh::from_parts(pos.to_vec(), tris.to_vec());
    refused
        .iter()
        .map(|r| {
            let ring = vertex_rings(&r.verts, tris, &vf, 64, 4_000_000);
            let comp = r
                .verts
                .iter()
                .find_map(|&v| vf.1.get(vf.0[v as usize] as usize).filter(|_| vf.0[v as usize] < vf.0[v as usize + 1]).map(|&f| lab[f as usize]));
            let rings: Vec<u32> = r.piercers.iter().map(|&f| face_ring(tris[f as usize], &ring)).collect();
            let near = rings.iter().filter(|&&x| x <= CLOSE_NEAR_RINGS as u32).count();
            let same = r.piercers.iter().filter(|&&f| Some(lab[f as usize]) == comp).count();
            // rim: faces with a vertex on the loop or one ring off
            let mut rim: Vec<u32> = ring
                .iter()
                .filter(|e| *e.1 == 0)
                .flat_map(|(&v, _)| vf.1[vf.0[v as usize] as usize..vf.0[v as usize + 1] as usize].iter().copied())
                .collect();
            rim.sort_unstable();
            rim.dedup();
            let rim_cross = rim
                .par_iter()
                .filter(|&&f| {
                    let t = tris[f as usize];
                    let a = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
                    let (lo, hi) = bbox_of(&a);
                    let mut ids = Vec::new();
                    bvh.query_box(lo, hi, &mut ids);
                    ids.iter().any(|&g| {
                        let u = tris[g as usize];
                        !u.iter().any(|x| t.contains(x)) && tri_tri(a, [pos[u[0] as usize], pos[u[1] as usize], pos[u[2] as usize]])
                    })
                })
                .count();
            let class = if r.reason == "see_through" && r.pierced_tris == 0 {
                "see_through"
            } else if r.pierced_tris == 0 {
                "unfilled"
            } else if rim_cross > 0 {
                "crossing_layer"
            } else if 2 * near >= r.piercers.len() {
                "near_fold"
            } else {
                "through_body"
            };
            let pts: Vec<V3> = r.verts.iter().map(|&v| pos[v as usize]).collect();
            let (lo, hi) = bbox_of(&pts);
            let (planarity, flatness) = loop_shape(pos, &r.verts);
            LoopCensus {
                edges: r.verts.len(),
                reason: r.reason.clone(),
                class: class.into(),
                fill_tris: r.fill_tris,
                pierced_tris: r.pierced_tris,
                piercers: r.piercers.len(),
                piercers_near: near,
                piercer_min_ring: rings.iter().copied().min().unwrap_or(u32::MAX),
                piercers_same_component: same,
                rim_crossing_faces: rim_cross,
                planarity,
                flatness,
                bbox_lo: lo,
                bbox_hi: hi,
            }
        })
        .collect()
}

/// Carry the per-face trackers (and the attribute tables) through one face-list change described by `src`
/// (`Some((old face, flipped))` or `None` = a new fill face).
fn carry_trackers(
    attrs: Option<&mut crate::attrs::WedgeAttrs>,
    old: &[[u32; 3]],
    new: &[[u32; 3]],
    src: &[Option<(u32, bool)>],
    pos: &[V3],
    ever_fill: &mut Vec<bool>,
    ever_unresolved: &mut Vec<bool>,
) -> crate::Result<()> {
    let new_unres = match attrs {
        Some(a) => {
            let (next_a, nu) = crate::attrs::clean::carry_pass_tracked(a, old, new, src, pos, false)?;
            *a = next_a;
            nu
        }
        None => vec![false; new.len()],
    };
    *ever_fill = src.iter().map(|s| s.is_none_or(|(f, _)| ever_fill[f as usize])).collect();
    *ever_unresolved = src.iter().enumerate().map(|(k, s)| match *s {
        None => new_unres[k],
        Some((f, _)) => ever_unresolved[f as usize],
    }).collect();
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// added to the opt-in result's defect count: makes the guard of [`close_final`] take the default path
    static FORCE_OPTIN_DEFECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// FYM-C3 / C3b: the last step of `close: outer` with the opt-in guard (see [`close_skin_stage`]).
#[allow(clippy::too_many_arguments)]
fn close_final(
    pos: &mut Vec<V3>,
    cur: &mut Vec<[u32; 3]>,
    mut attrs: Option<&mut crate::attrs::WedgeAttrs>,
    ever_fill: &mut Vec<bool>,
    ever_unresolved: &mut Vec<bool>,
    p: &CleanParams,
    log: &dyn Fn(&str),
    cs: &mut CloseStats,
    mut parts: Option<&mut InputParts>,
) {
    let optin = p.close_resolve_fill_crossings || p.close_skin_arrangement;
    // FYM-C3b guard (opt-in path only): keep what the default path would start from, so a result that is less
    // watertight than the default path's is replaced by the default path's to preserve watertightness
    #[allow(clippy::type_complexity)]
    let backup: Option<(Vec<V3>, Vec<[u32; 3]>, Vec<bool>, Vec<bool>, Option<crate::attrs::WedgeAttrs>)> = optin
        .then(|| (pos.clone(), cur.clone(), ever_fill.clone(), ever_unresolved.clone(), attrs.as_deref().cloned()));
    // the default path of the guard re-indexes from the same start: its own copy of the vertex labels
    let mut bparts = if optin { parts.as_deref().cloned() } else { None };
    close_skin_stage(
        pos,
        cur,
        attrs.as_deref_mut(),
        ever_fill,
        ever_unresolved,
        p.close_resolve_fill_crossings,
        p.close_skin_arrangement,
        log,
        cs,
        parts.as_deref_mut(),
    );
    if let Some((mut bpos, mut bcur, mut bfill, mut bunres, mut battrs)) = backup {
        let d_on = defects_pos(pos, cur);
        #[cfg(test)]
        let d_on = d_on + FORCE_OPTIN_DEFECTS.get();
        close_check("close opt-in result", pos, cur, ever_fill, log);
        if d_on > 0 {
            let mut cs_off = CloseStats::default();
            close_skin_stage(&mut bpos, &mut bcur, battrs.as_mut(), &mut bfill, &mut bunres, false, false, log, &mut cs_off, bparts.as_mut());
            let d_off = defects_pos(&bpos, &bcur);
            log(&format!("close opt-in guard: boundary + non-manifold edges {d_on} (opt-in) vs {d_off} (default path)"));
            if d_off < d_on {
                *pos = bpos;
                *cur = bcur;
                *ever_fill = bfill;
                *ever_unresolved = bunres;
                if let (Some(a), Some(b)) = (parts, bparts) {
                    *a = b;
                }
                if let (Some(a), Some(b)) = (attrs, battrs) {
                    *a = b;
                }
                cs.skin = cs_off.skin;
                cs.skin_error = cs_off.skin_error;
                cs.optin_fallback = Some(format!("opt-in result had {d_on} boundary + non-manifold edges, the default path {d_off}: default path used"));
            }
        }
    }
}

fn write_stage_dump(path: &std::path::Path, pos: &[V3], cur: &[[u32; 3]], fill: &[bool], unres: &[bool]) -> std::io::Result<()> {
    use std::io::Write;
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    w.write_all(&(pos.len() as u64).to_le_bytes())?;
    for q in pos {
        for x in q {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    w.write_all(&(cur.len() as u64).to_le_bytes())?;
    for t in cur {
        for x in t {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    for b in [fill, unres] {
        w.write_all(&(b.len() as u64).to_le_bytes())?;
        w.write_all(&b.iter().map(|&x| x as u8).collect::<Vec<u8>>())?;
    }
    w.flush()
}

/// FYM-C3b diagnosis aid (not a stable API): replay the last step of `close: outer` on a dump written with
/// `FYMESHER_CLOSE_STAGE_DUMP=<path>` (no attributes), with the given opt-in switches. Returns the result and the
/// close report's skin / self-crossing / guard fields.
#[doc(hidden)]
pub fn close_stage_replay(path: &std::path::Path, p: &CleanParams, log: &dyn Fn(&str)) -> std::io::Result<(TriMesh, CloseStats)> {
    let b = std::fs::read(path)?;
    fn bad(m: &str) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("close stage dump: {m}"))
    }
    // read `n` bytes at `*o`, checked against the buffer end (no overflow, no out-of-range slice)
    fn take<'a>(b: &'a [u8], o: &mut usize, n: usize, what: &str) -> std::io::Result<&'a [u8]> {
        let end = o.checked_add(n).filter(|&e| e <= b.len()).ok_or_else(|| bad(&format!("truncated in {what}")))?;
        let s = &b[*o..end];
        *o = end;
        Ok(s)
    }
    // read a u64 count and then the `count * elem` payload bytes; nothing is allocated from an unchecked count
    fn counted<'a>(b: &'a [u8], o: &mut usize, elem: usize, what: &str) -> std::io::Result<(usize, &'a [u8])> {
        let raw = take(b, o, 8, what)?;
        let n = u64::from_le_bytes(<[u8; 8]>::try_from(raw).map_err(|_| bad(what))?);
        let n = usize::try_from(n).map_err(|_| bad(&format!("count too large in {what}")))?;
        let bytes = n.checked_mul(elem).ok_or_else(|| bad(&format!("count too large in {what}")))?;
        let body = take(b, o, bytes, what)?;
        Ok((n, body))
    }
    let mut o = 0usize;
    let (np, pb) = counted(&b, &mut o, 24, "positions")?;
    let mut pos: Vec<V3> = pb
        .as_chunks::<24>()
        .0
        .iter()
        .map(|c| {
            let mut q = [0.0f64; 3];
            for (k, x) in q.iter_mut().enumerate() {
                *x = f64::from_le_bytes(c[k * 8..k * 8 + 8].try_into().unwrap_or([0; 8]));
            }
            q
        })
        .collect();
    let (nt, tb) = counted(&b, &mut o, 12, "faces")?;
    let mut cur: Vec<[u32; 3]> = tb
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| {
            let mut t = [0u32; 3];
            for (k, x) in t.iter_mut().enumerate() {
                *x = u32::from_le_bytes(c[k * 4..k * 4 + 4].try_into().unwrap_or([0; 4]));
            }
            t
        })
        .collect();
    if cur.iter().any(|t| t.iter().any(|&i| i as usize >= np)) {
        return Err(bad("face index out of range"));
    }
    let (nf, fb) = counted(&b, &mut o, 1, "fill flags")?;
    let mut fill: Vec<bool> = fb.iter().map(|&x| x != 0).collect();
    let (nu, ub) = counted(&b, &mut o, 1, "unresolved flags")?;
    let mut unres: Vec<bool> = ub.iter().map(|&x| x != 0).collect();
    if nf != nt || nu != nt {
        return Err(bad("flag count differs from face count"));
    }
    drop(b);
    let mut cs = CloseStats { mode: "outer".into(), ..Default::default() };
    close_final(&mut pos, &mut cur, None, &mut fill, &mut unres, p, log, &mut cs, None);
    let summ = crate::watertight::topo_summary(&TriMesh::new(pos.clone(), cur.clone()));
    cs.boundary_edges_after = summ.boundary_edges;
    cs.nonmanifold_edges_after = summ.nonmanifold_edges;
    cs.components_after = summ.components;
    cs.watertight_after = summ.watertight;
    Ok((TriMesh::new(pos, cur), cs))
}

/// FYM-C3b: boundary + non-manifold edges after the exact position weld (the measure `watertight` uses).
fn defects_pos(pos: &[V3], cur: &[[u32; 3]]) -> usize {
    let s = crate::watertight::topo_summary(&TriMesh::new(pos.to_vec(), cur.to_vec()));
    s.boundary_edges + s.nonmanifold_edges
}

/// FYM-C3b diagnosis aid (`FYMESHER_CLOSE_CHECK=1`; no cost when unset): log the position-space defects of a stage's
/// result, the peak RSS so far, and up to 8 non-manifold or boundary edges with their faces (fill or kept).
fn close_check(tag: &str, pos: &[V3], cur: &[[u32; 3]], ever_fill: &[bool], log: &dyn Fn(&str)) {
    if std::env::var_os("FYMESHER_CLOSE_CHECK").is_none() {
        return;
    }
    let hwm = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|t| t.lines().find(|l| l.starts_with("VmHWM")).map(|l| l.split_whitespace().nth(1).unwrap_or("0").to_string()))
        .unwrap_or_default();
    // the weld of the written file (f32), as `watertight` counts
    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(pos.len());
    let w: Vec<u32> = pos
        .iter()
        .map(|q| {
            let n = ids.len() as u32;
            *ids.entry(crate::watertight::key(q)).or_insert(n)
        })
        .collect();
    let mut ef: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    let mut collapsed = 0usize;
    for (f, t) in cur.iter().enumerate() {
        if w[t[0] as usize] == w[t[1] as usize] || w[t[1] as usize] == w[t[2] as usize] || w[t[0] as usize] == w[t[2] as usize] {
            collapsed += 1;
            continue;
        }
        for i in 0..3 {
            let (a, b) = (w[t[i] as usize], w[t[(i + 1) % 3] as usize]);
            ef.entry((a.min(b), a.max(b))).or_default().push(f as u32);
        }
    }
    let mut bad: Vec<(&(u32, u32), &Vec<u32>)> = ef.iter().filter(|(_, v)| v.len() != 2).collect();
    bad.sort_unstable();
    let nm = bad.iter().filter(|(_, v)| v.len() > 2).count();
    log(&format!(
        "close check [{tag}]: {} faces, {} non-manifold + {} boundary edges, {collapsed} collapsed faces (f32 weld), peak RSS {hwm} kB",
        cur.len(),
        nm,
        bad.len() - nm
    ));
    let vpos = |wv: u32| -> V3 { pos[w.iter().position(|&x| x == wv).unwrap_or(0)] };
    for (e, fs) in bad.iter().take(8) {
        let desc: Vec<String> = fs
            .iter()
            .map(|&f| format!("f{f}{}[{},{},{}]", if ever_fill.get(f as usize).copied().unwrap_or(false) { "(fill)" } else { "" }, cur[f as usize][0], cur[f as usize][1], cur[f as usize][2]))
            .collect();
        log(&format!("close check [{tag}]: edge {:?}-{:?}: {}", vpos(e.0), vpos(e.1), desc.join(" ")));
    }
}

/// FYM-C3 / C3b: the last step of `close: outer`: (opt-in) the forced fills' self-crossings resolved by a local
/// arrangement, then `skin.outer` (opt-in: with the arrangement fallback).
#[allow(clippy::too_many_arguments)]
fn close_skin_stage(
    pos: &mut Vec<V3>,
    cur: &mut Vec<[u32; 3]>,
    mut attrs: Option<&mut crate::attrs::WedgeAttrs>,
    ever_fill: &mut Vec<bool>,
    ever_unresolved: &mut Vec<bool>,
    resolve_fill_crossings: bool,
    skin_arrangement: bool,
    log: &dyn Fn(&str),
    cs: &mut CloseStats,
    mut parts: Option<&mut InputParts>,
) {
    if resolve_fill_crossings && ever_fill.len() == cur.len() {
        // FYM-C3: the forced fills cross kept faces; cut those crossings by a local arrangement and keep the outer
        // boundary of "winding number > 0" (Zhou et al. 2016), so the closed result does not cross itself there
        crate::progress::checkpoint();
        close_check("before fill-crossing resolution", pos, cur, ever_fill, log);
        let m = TriMesh::new(pos.clone(), cur.clone());
        let (res, sx) = crate::skin::resolve_self_crossings(&m, ever_fill);
        drop(m);
        log(&format!(
            "close self-crossings: {} fill crossing pairs, {} regions, {} resolved; {} pairs after",
            sx.pairs_before, sx.regions, sx.regions_resolved, sx.pairs_after
        ));
        if let Some((m2, zf)) = res {
            if let Some(a) = attrs.as_deref_mut() {
                *a = crate::zip::carry_attrs(a, &zf);
            }
            *ever_fill = zf.iter().map(|z| ever_fill[z.src as usize]).collect();
            *ever_unresolved = zf.iter().map(|z| ever_unresolved[z.src as usize]).collect();
            if let Some(ip) = parts.as_deref_mut() {
                ip.remap(pos, &m2.positions, &[]);
            }
            *pos = m2.positions;
            *cur = m2.triangles;
        }
        cs.self_crossings = Some(sx);
        close_check("after fill-crossing resolution", pos, cur, ever_fill, log);
    }
    let m = TriMesh::new(pos.clone(), cur.clone());
    let sp = crate::skin::SkinParams {
        resolve_crossings: skin_arrangement,
        check_f32: resolve_fill_crossings || skin_arrangement,
        ..Default::default()
    };
    match crate::skin::outer_skin_moved(&m, &sp) {
        Ok((m2, zf, srep, moved)) => {
            drop(m);
            if srep.merged + srep.buried_dropped > 0 {
                if let Some(a) = attrs {
                    *a = crate::zip::carry_attrs(a, &zf);
                }
                *ever_fill = zf.iter().map(|z| ever_fill[z.src as usize]).collect();
                *ever_unresolved = zf.iter().map(|z| ever_unresolved[z.src as usize]).collect();
                if let Some(ip) = parts {
                    ip.remap(pos, &m2.positions, &moved);
                }
                *pos = m2.positions;
                *cur = m2.triangles;
            }
            log(&format!(
                "close skin.outer: {} components in, {} merged, {} buried dropped, {} failed pairs",
                srep.components_in, srep.merged, srep.buried_dropped, srep.failed_pairs
            ));
            cs.skin = Some(srep);
        }
        Err(e) => cs.skin_error = Some(e.to_string()),
    }
    if resolve_fill_crossings || skin_arrangement {
        close_check("after skin.outer", pos, cur, ever_fill, log);
    }
}

/// FYM-C1 `close: outer | force`: close the loops the passes left open (see [`CleanParams::close`]).
///
/// Method (named sources): every round is a seal-only clean pass (the T210 seal: Liepa 2003 min-weight
/// triangulation with T210's fairness and pierce checks) over the current surface, every face kept. A loop whose
/// every fill is crossed by kept faces lists those faces; the ones within [`CLOSE_NEAR_RINGS`] vertex rings of the loop
/// and their vertex ring are removed and the merged, bigger hole is filled in the next round (Attene 2010, "A
/// lightweight approach to repairing digitized polygon meshes" (MeshFix): remove intersecting triangles, fill the
/// holes, repeat). The last round (`seal_force`) accepts the least-pierced fill of every loop still refused (else its
/// first triangulation), so the surface ends with 0 boundary edges; the fill faces that cross kept faces are counted.
/// `outer` then runs `skin.outer` ([`crate::skin::outer_skin`]: closed components unioned along their crossing
/// curves, buried ones dropped).
#[allow(clippy::too_many_arguments)]
fn close_outer(
    pos: &mut Vec<V3>,
    cur: &mut Vec<[u32; 3]>,
    p: &CleanParams,
    log: &dyn Fn(&str),
    mut attrs: Option<&mut crate::attrs::WedgeAttrs>,
    ever_fill: &mut Vec<bool>,
    ever_unresolved: &mut Vec<bool>,
    n_input_verts: usize,
    parts: &mut InputParts,
) -> crate::Result<CloseStats> {
    let t0 = Instant::now();
    let mut cs = CloseStats { mode: p.close.clone(), ..Default::default() };
    cs.boundary_edges_before = edges::boundary_count(cur, |_| true);
    let force_only = p.close == "force";
    let rounds = if force_only { 1 } else { CLOSE_ROUNDS };
    // FYM-I14 progress: the closing rounds are one sub-stage; each round's seal-only clean pass runs muted (nest: its
    // own `clean.<pass>` stages and ticks only checkpoint) and the round loop reports with `tick_outer`
    // (inside a caller's nest scope everything stays muted: `tick` then only checkpoints)
    crate::progress::stage("clean.close");
    let top = !crate::progress::muted();
    let _nest = crate::progress::nest();
    for r in 0..rounds {
        if top {
            crate::progress::tick_outer(r, rounds);
        } else {
            crate::progress::tick(r, rounds);
        }
        let tr = Instant::now();
        let b = edges::boundary_count(cur, |_| true);
        if b == 0 {
            break;
        }
        let force = r + 1 == rounds;
        let ps = CleanParams {
            min_escapes: 0,
            strip: false,
            // the erosion leaves islands: sealed, they become debris shells; T210's post-seal strip removes them
            strip_after_seal: p.strip_after_seal,
            repair_k3: false,
            repair_partner: false,
            repair_patches: false,
            keep_closed: false,
            seal_collect_piercers: true,
            seal_force: force,
            ..p.clone()
        };
        let mut po = clean_pass(pos, cur, &ps, log, true, None, None);
        let refused = std::mem::take(&mut po.stats.seal.refused);
        if r == 0 {
            cs.loops_before = po.stats.seal.loops_before;
            cs.census = loop_census(pos, cur, &refused);
            for c in &cs.census {
                *cs.classes.entry(c.class.clone()).or_default() += 1;
            }
        }
        let mut cr = CloseRound {
            forced: force,
            boundary_edges_before: b,
            loops_before: po.stats.seal.loops_before,
            sealed_loops: po.stats.seal.sealed_loops,
            refused_loops: refused.iter().filter(|x| !x.forced).count(),
            forced_loops: po.stats.seal.sealed_forced,
            forced_pierced_tris: po.stats.seal.forced_pierced_tris,
            fill_tris: po.stats.seal.fill_tris,
            boundary_edges_after: po.stats.boundary_edges_final,
            stripped_faces: po.stats.post_seal_stripped_tris,
            ..Default::default()
        };
        // MeshFix erosion: the near piercers of the refused loops (pass-input ids) and their vertex ring
        let mut near: Vec<u32> = Vec::new();
        if !force && cr.boundary_edges_after > 0 {
            let vf = vertex_faces(cur, pos.len());
            for rl in refused.iter().filter(|x| !x.forced && !x.piercers.is_empty()) {
                let ring = vertex_rings(&rl.verts, cur, &vf, CLOSE_NEAR_RINGS as u32, 4_000_000);
                near.extend(rl.piercers.iter().copied().filter(|&f| face_ring(cur[f as usize], &ring) <= CLOSE_NEAR_RINGS as u32));
            }
        }
        carry_trackers(attrs.as_deref_mut(), cur, &po.tris, &po.src, pos, ever_fill, ever_unresolved)?;
        let mut out_of_in = vec![u32::MAX; cur.len()];
        for (k, s) in po.src.iter().enumerate() {
            if let Some((f, _)) = *s {
                out_of_in[f as usize] = k as u32;
            }
        }
        *cur = po.tris;
        cs.round_passes.push(po.stats);
        if !near.is_empty() {
            let mut drop_v: HashSet<u32> = HashSet::new();
            for &f in &near {
                if out_of_in[f as usize] != u32::MAX {
                    drop_v.extend(cur[out_of_in[f as usize] as usize]);
                }
            }
            let keep: Vec<usize> = (0..cur.len()).filter(|&k| !cur[k].iter().any(|v| drop_v.contains(v))).collect();
            if keep.len() < cur.len() {
                cr.eroded_faces = cur.len() - keep.len();
                cs.eroded_faces += cr.eroded_faces;
                let next: Vec<[u32; 3]> = keep.iter().map(|&k| cur[k]).collect();
                let src: Vec<Option<(u32, bool)>> = keep.iter().map(|&k| Some((k as u32, false))).collect();
                carry_trackers(attrs.as_deref_mut(), cur, &next, &src, pos, ever_fill, ever_unresolved)?;
                *cur = next;
            }
        }
        cr.seconds = tr.elapsed().as_secs_f64();
        log(&format!(
            "close round {r}{}: {} loops, {} sealed, {} refused, {} forced ({} pierced fill faces); boundary edges {} -> {}; eroded {} faces",
            if force { " (forced)" } else { "" },
            cr.loops_before, cr.sealed_loops, cr.refused_loops, cr.forced_loops, cr.forced_pierced_tris, cr.boundary_edges_before,
            cr.boundary_edges_after, cr.eroded_faces
        ));
        let stop = force || (cr.eroded_faces == 0 && cr.boundary_edges_after > 0 && r + 2 < rounds);
        cs.rounds.push(cr);
        if stop && !force {
            // nothing to erode: go straight to the forced round
            let ps = CleanParams {
                min_escapes: 0,
                strip: false,
                strip_after_seal: p.strip_after_seal,
                repair_k3: false,
                repair_partner: false,
                repair_patches: false,
                keep_closed: false,
                seal_collect_piercers: true,
                seal_force: true,
                ..p.clone()
            };
            let tr = Instant::now();
            let b = edges::boundary_count(cur, |_| true);
            let mut po = clean_pass(pos, cur, &ps, log, true, None, None);
            let _ = std::mem::take(&mut po.stats.seal.refused);
            let cr = CloseRound {
                forced: true,
                boundary_edges_before: b,
                loops_before: po.stats.seal.loops_before,
                sealed_loops: po.stats.seal.sealed_loops,
                refused_loops: 0,
                forced_loops: po.stats.seal.sealed_forced,
                forced_pierced_tris: po.stats.seal.forced_pierced_tris,
                fill_tris: po.stats.seal.fill_tris,
                boundary_edges_after: po.stats.boundary_edges_final,
                stripped_faces: po.stats.post_seal_stripped_tris,
                eroded_faces: 0,
                seconds: tr.elapsed().as_secs_f64(),
            };
            carry_trackers(attrs.as_deref_mut(), cur, &po.tris, &po.src, pos, ever_fill, ever_unresolved)?;
            *cur = po.tris;
            cs.round_passes.push(po.stats);
            log(&format!("close forced round: {} loops, {} forced; boundary edges {} -> {}", cr.loops_before, cr.forced_loops, b, cr.boundary_edges_after));
            cs.rounds.push(cr);
            break;
        }
        if stop {
            break;
        }
    }
    // input-vertex positions among the referenced vertices (before skin.outer re-indexes)
    let mut used = vec![false; pos.len()];
    for t in cur.iter() {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let input_bits: HashSet<[u64; 3]> =
        (0..n_input_verts.min(pos.len())).filter(|&v| used[v]).map(|v| pos[v].map(f64::to_bits)).collect();
    drop(used);
    if p.close == "outer" {
        if let Some(path) = std::env::var_os("FYMESHER_CLOSE_STAGE_DUMP") {
            // FYM-C3b diagnosis aid: the input of the last step (replayed by `close_stage_replay`)
            if let Err(e) = write_stage_dump(std::path::Path::new(&path), pos, cur, ever_fill, ever_unresolved) {
                log(&format!("close stage dump failed: {e}"));
            }
        }
        close_final(pos, cur, attrs.as_deref_mut(), ever_fill, ever_unresolved, p, log, &mut cs, Some(parts));
    }
    if p.strip_after_seal {
        // T210's post-seal strip once more on the result: non-largest edge-connected components with volume <= 0 or
        // at most `strip_max_tris` faces (debris of the erosion, inverted shells the union left)
        let et = EdgeTable::build(cur);
        let (lab, sizes) = edges::face_components(cur, &et, |_| true);
        drop(et);
        let (lo, hi) = bbox_of(pos);
        let org = mid(lo, hi);
        let mut vol = vec![0.0f64; sizes.len()];
        for (f, t) in cur.iter().enumerate() {
            let (a, b, cc) = (sub(pos[t[0] as usize], org), sub(pos[t[1] as usize], org), sub(pos[t[2] as usize], org));
            vol[lab[f] as usize] += dot(a, cross(b, cc)) / 6.0;
        }
        let bad: Vec<bool> = (0..sizes.len()).map(|l| l > 0 && (vol[l] <= 0.0 || sizes[l] <= p.strip_max_tris)).collect();
        if bad.iter().any(|x| *x) {
            let keep: Vec<usize> = (0..cur.len()).filter(|&f| !bad[lab[f] as usize]).collect();
            cs.stripped_components = bad.iter().filter(|x| **x).count();
            cs.stripped_faces = cur.len() - keep.len();
            let next: Vec<[u32; 3]> = keep.iter().map(|&k| cur[k]).collect();
            let src: Vec<Option<(u32, bool)>> = keep.iter().map(|&k| Some((k as u32, false))).collect();
            carry_trackers(attrs, cur, &next, &src, pos, ever_fill, ever_unresolved)?;
            *cur = next;
            log(&format!("close strip: {} components ({} faces) removed", cs.stripped_components, cs.stripped_faces));
        }
    }
    let mut used = vec![false; pos.len()];
    for t in cur.iter() {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let n_used = used.iter().filter(|x| **x).count();
    cs.input_vertices = (0..pos.len()).filter(|&v| used[v] && input_bits.contains(&pos[v].map(f64::to_bits))).count();
    cs.input_vertex_share = cs.input_vertices as f64 / n_used.max(1) as f64;
    let result = TriMesh::new(pos.clone(), cur.clone());
    // A union can legitimately cut away the pierced cap (e.g. a post through a roof).
    // Test surviving fills: self-crossings within one component never reach the pairwise union.
    if p.close_reject_crossings && !force_only && cs.rounds.iter().any(|r| r.forced_pierced_tris > 0) {
        let crossings = crate::skin::seed_crossing_pairs(&result, ever_fill).len();
        if crossings > 0 {
            log(&format!("warning: close undone: {crossings} fill crossings remain after forced sealing; leaving the opening intact"));
            cs.undone = true;
        }
    }
    let summ = crate::watertight::topo_summary(&result);
    cs.boundary_edges_after = summ.boundary_edges;
    cs.nonmanifold_edges_after = summ.nonmanifold_edges;
    cs.components_after = summ.components;
    cs.watertight_after = summ.watertight;
    cs.fill_faces = ever_fill.iter().filter(|x| **x).count();
    cs.seconds = t0.elapsed().as_secs_f64();
    Ok(cs)
}

// ------------------------------------------------------------------------------------------------ cut_nonmanifold

fn uf_find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        let nx = p[p[x as usize] as usize];
        p[x as usize] = nx;
        x = nx;
    }
    x
}

fn uf_union(p: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (uf_find(p, a), uf_find(p, b));
    if ra != rb {
        p[ra.max(rb) as usize] = ra.min(rb);
    }
}

fn edge_components(tris: &[[u32; 3]], et: &EdgeTable) -> usize {
    let mut fp: Vec<u32> = (0..tris.len() as u32).collect();
    for e in 0..et.len() {
        let inc = et.incidences(e);
        for w in inc.windows(2) {
            uf_union(&mut fp, w[0] >> 2, w[1] >> 2);
        }
    }
    (0..tris.len() as u32).filter(|&f| uf_find(&mut fp, f) == f).count()
}

/// FYM-A13 (`CleanParams::cut_sheets`): the cut of Gueziec, Taubin, Lazarus, Horn 2001 ("Cutting and stitching:
/// converting sets of polygons to manifold surfaces", IEEE TVCG 7(2)) at every singular edge and vertex, stitched back
/// by SHEET: sheets = faces joined across two-face edges. On an edge with more than two faces, a sheet that owns exactly
/// two of them, one running `a -> b` and one `b -> a`, keeps them as its own manifold edge; the faces no sheet can take
/// that way stay joined (the edge keeps them, never a boundary). Then every vertex is split per fan (corners joined
/// across two-face edges, across a sheet's own pair and across the faces left joined), so sheets that touched only at a
/// vertex or at a separated edge become separate edge-connected parts with their own vertex copies (same position).
/// Faces keep their order and corners (a vertex-only remap). Returns what it did.
pub fn cut_sheets(pos: &mut Vec<V3>, tris: &mut [[u32; 3]]) -> SheetCutStats {
    let nf = tris.len();
    let et = EdgeTable::build(tris);
    let mut st = SheetCutStats { components_in: edge_components(tris, &et), ..Default::default() };
    // sheets
    let mut sp: Vec<u32> = (0..nf as u32).collect();
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() == 2 {
            uf_union(&mut sp, inc[0] >> 2, inc[1] >> 2);
        }
    }
    let corner = |f: usize, v: u32| -> u32 { (3 * f + tris[f].iter().position(|&x| x == v).unwrap_or(0)) as u32 };
    // runs a -> b in face f
    let forward = |f: usize, a: u32, b: u32| -> bool {
        let t = tris[f];
        (0..3).any(|k| t[k] == a && t[(k + 1) % 3] == b)
    };
    let mut cp: Vec<u32> = (0..3 * nf as u32).collect();
    let join = |cp: &mut Vec<u32>, f: usize, g: usize, a: u32, b: u32| {
        uf_union(cp, corner(f, a), corner(g, a));
        uf_union(cp, corner(f, b), corner(g, b));
    };
    for e in 0..et.len() {
        let inc = et.incidences(e);
        let (a, b) = crate::edges::unkey(et.keys[e]);
        if inc.len() <= 2 {
            if inc.len() == 2 {
                join(&mut cp, (inc[0] >> 2) as usize, (inc[1] >> 2) as usize, a, b);
            }
            continue;
        }
        st.nonmanifold_edges_in += 1;
        let mut by_sheet: Vec<(u32, usize)> = inc.iter().map(|&i| (uf_find(&mut sp, i >> 2), (i >> 2) as usize)).collect();
        by_sheet.sort_unstable();
        let mut own: Vec<[usize; 2]> = Vec::new();
        let mut rest: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < by_sheet.len() {
            let mut j = i;
            while j < by_sheet.len() && by_sheet[j].0 == by_sheet[i].0 {
                j += 1;
            }
            let g: Vec<usize> = by_sheet[i..j].iter().map(|x| x.1).collect();
            if g.len() == 2 && forward(g[0], a, b) != forward(g[1], a, b) {
                own.push([g[0], g[1]]);
            } else {
                rest.extend(g);
            }
            i = j;
        }
        // the faces left joined must not become a boundary (one face) or an inconsistent two-face edge
        let rest_ok = match rest.len() {
            0 => true,
            1 => false,
            2 => forward(rest[0], a, b) != forward(rest[1], a, b),
            _ => true,
        };
        if own.is_empty() || !rest_ok {
            for w in inc.windows(2) {
                join(&mut cp, (w[0] >> 2) as usize, (w[1] >> 2) as usize, a, b);
            }
            continue;
        }
        st.edge_copies += own.len();
        st.edges_separated += 1;
        for g in &own {
            join(&mut cp, g[0], g[1], a, b);
        }
        for w in rest.windows(2) {
            join(&mut cp, w[0], w[1], a, b);
        }
    }
    // one vertex per corner class; the first class of a vertex keeps its index
    let n0 = pos.len();
    let mut new_id: HashMap<u32, u32> = HashMap::new();
    let mut used_orig = vec![false; n0];
    let mut split_mark = vec![false; n0];
    for (f, t) in tris.iter_mut().enumerate() {
        for (k, tk) in t.iter_mut().enumerate() {
            let v = *tk;
            let r = uf_find(&mut cp, (3 * f + k) as u32);
            let id = *new_id.entry(r).or_insert_with(|| {
                if !used_orig[v as usize] {
                    used_orig[v as usize] = true;
                    v
                } else {
                    split_mark[v as usize] = true;
                    pos.push(pos[v as usize]);
                    (pos.len() - 1) as u32
                }
            });
            *tk = id;
        }
    }
    st.vertex_copies = pos.len() - n0;
    st.vertices_split = split_mark.iter().filter(|&&x| x).count();
    let et2 = EdgeTable::build(tris);
    st.nonmanifold_edges_after = (0..et2.len()).filter(|&e| et2.degree(e) > 2).count();
    st.components_after = edge_components(tris, &et2);
    st
}
/// Edges with more than two faces (by vertex index; faces with a repeated index skipped).
fn nonmanifold_edge_count(tris: &[[u32; 3]]) -> usize {
    let et = EdgeTable::build(tris);
    (0..et.len()).filter(|&e| et.degree(e) > 2).count()
}

/// FYM-A11: per face, "an earlier face has the same three vertices in the same winding" (a doubled face), and the
/// number of vertex sets that occur in BOTH windings (two sheets touching at that triangle).
pub(crate) fn winding_duplicates(tris: &[[u32; 3]]) -> (Vec<bool>, usize) {
    // rotation-normalised key: the smallest vertex first, winding kept
    let rot = |t: [u32; 3]| -> [u32; 3] {
        let i = if t[0] <= t[1] && t[0] <= t[2] {
            0
        } else if t[1] <= t[2] {
            1
        } else {
            2
        };
        [t[i], t[(i + 1) % 3], t[(i + 2) % 3]]
    };
    let mut keys: Vec<([u32; 3], u32)> = tris
        .iter()
        .enumerate()
        .filter(|(_, t)| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .map(|(f, t)| (rot(*t), f as u32))
        .collect();
    keys.par_sort_unstable();
    let mut dup = vec![false; tris.len()];
    for w in keys.windows(2) {
        if w[0].0 == w[1].0 {
            dup[w[1].1 as usize] = true;
        }
    }
    // opposite windings: sorted vertex set with both rotation keys present
    let mut sets: Vec<([u32; 3], bool)> = keys
        .iter()
        .filter(|(_, f)| !dup[*f as usize])
        .map(|(k, _)| {
            let mut s = *k;
            s.sort_unstable();
            (s, k[1] < k[2])
        })
        .collect();
    sets.par_sort_unstable();
    let opp = sets.windows(2).filter(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1).count();
    (dup, opp)
}

/// FYM-A11 (`CleanParams::cut_nonmanifold`): cut every edge with more than two faces into manifold edges (Gueziec,
/// Taubin, Lazarus, Horn 2001, "Cutting and stitching: converting sets of polygons to manifold surfaces", IEEE TVCG
/// 7(2)): the faces around the edge `a < b` are sorted by the angle of their third vertex around the edge (ties: the
/// face that runs `a -> b` first); a face running `b -> a` opens a solid sector and is paired with the next unmatched
/// face counter-clockwise running `a -> b` (circular bracket matching; with alternating windings = the angular
/// neighbour). Then, at each end vertex, the faces are grouped into fans (joined across manifold edges and across the
/// pairs) and every fan but the first gets its own copy of the vertex (same position). Faces keep their order and
/// their corners. An edge with unequal winding counts (a fin) or a degenerate face is left as it is (counted
/// `unpaired`, with the reason). Returns (edges paired, edges unpaired, vertex copies, reasons).
pub fn cut_nonmanifold(pos: &mut Vec<V3>, tris: &mut [[u32; 3]]) -> (usize, usize, usize, CutReasons) {
    let et = EdgeTable::build(tris);
    let mut reasons = CutReasons::default();
    let mut pairs: HashMap<(u64, u32), u32> = HashMap::new();
    let (mut paired, mut unpaired) = (0usize, 0usize);
    let mut touched: Vec<u32> = Vec::new();
    for e in 0..et.len() {
        if et.degree(e) <= 2 {
            continue;
        }
        let (a, b) = edges::unkey(et.keys[e]);
        let (pa, pb) = (pos[a as usize], pos[b as usize]);
        let d = normalize(sub(pb, pa));
        let mut ring: Vec<(f64, bool, u32)> = Vec::with_capacity(et.degree(e));
        let mut e1: Option<V3> = None;
        let mut ok = norm(sub(pb, pa)) > 0.0;
        for &inc in et.incidences(e) {
            let (f, i) = ((inc >> 2) as usize, (inc & 3) as usize);
            let t = tris[f];
            let fwd = t[i] == a; // runs a -> b
            let c = pos[t[(i + 2) % 3] as usize];
            let w = sub(c, pa);
            let u = sub(w, scale(d, dot(w, d)));
            if norm(u) <= 0.0 {
                ok = false;
                break;
            }
            let r = *e1.get_or_insert_with(|| normalize(u));
            let r2 = cross(d, r);
            let mut th = dot(u, r2).atan2(dot(u, r));
            if th < 0.0 {
                th += std::f64::consts::TAU;
            }
            ring.push((th, !fwd, f as u32));
        }
        if !ok {
            reasons.degenerate += 1;
            unpaired += 1;
            continue;
        }
        ring.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let n = ring.len();
        let backs = ring.iter().filter(|r| r.1).count();
        if 2 * backs != n {
            // as many faces run a -> b as b -> a on a closed, consistently wound surface: not here
            reasons.odd += 1;
            unpaired += 1;
            continue;
        }
        // circular bracket matching: a face running b -> a opens a solid sector, the next unmatched face
        // counter-clockwise running a -> b closes it (plain alternation pairs each with its neighbour; nested
        // sectors = solids that share the edge one inside the other)
        let mut partner: Vec<usize> = vec![usize::MAX; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut in_stack = vec![false; n];
        for step in 0..2 * n {
            let j = step % n;
            if partner[j] != usize::MAX {
                continue;
            }
            if ring[j].1 {
                if !in_stack[j] {
                    in_stack[j] = true;
                    stack.push(j);
                }
            } else if let Some(i) = stack.pop() {
                partner[i] = j;
                partner[j] = i;
            }
        }
        if partner.contains(&usize::MAX) {
            reasons.unmatched += 1;
            unpaired += 1;
            continue;
        }
        if (0..n).any(|j| partner[j] != (j + 1) % n && partner[j] != (j + n - 1) % n) {
            reasons.nested += 1;
        }
        let k = et.keys[e];
        for j in 0..n {
            if ring[j].1 {
                let (f, g) = (ring[j].2, ring[partner[j]].2);
                pairs.insert((k, f), g);
                pairs.insert((k, g), f);
            }
        }
        paired += 1;
        touched.push(a);
        touched.push(b);
    }
    drop(et);
    if touched.is_empty() {
        return (paired, unpaired, 0, reasons);
    }
    touched.sort_unstable();
    touched.dedup();
    // faces around each touched vertex (ascending face id)
    let slot: HashMap<u32, usize> = touched.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut around: Vec<Vec<u32>> = vec![Vec::new(); touched.len()];
    for (f, t) in tris.iter().enumerate() {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            continue;
        }
        for &v in t {
            if let Some(&s) = slot.get(&v) {
                around[s].push(f as u32);
            }
        }
    }
    // fan assignment on the ORIGINAL indices, applied afterwards (so every vertex reads the same input)
    let mut moves: Vec<(u32, u32, u32)> = Vec::new(); // (face, old vertex, new vertex)
    let mut split = 0usize;
    for (s, &v) in touched.iter().enumerate() {
        let fs = &around[s];
        let mut local: Vec<(u32, u32)> = Vec::with_capacity(2 * fs.len()); // (other vertex, local face index)
        for (i, &f) in fs.iter().enumerate() {
            for &x in &tris[f as usize] {
                if x != v {
                    local.push((x, i as u32));
                }
            }
        }
        local.sort_unstable();
        let mut dsu = edges::Dsu::new(fs.len());
        let mut i = 0;
        while i < local.len() {
            let mut j = i + 1;
            while j < local.len() && local[j].0 == local[i].0 {
                j += 1;
            }
            if j - i == 2 {
                dsu.union(local[i].1, local[i + 1].1);
            } else if j - i > 2 {
                let k = edges::key(v, local[i].0);
                let grp = &local[i..j];
                for q in grp {
                    if let Some(&g) = pairs.get(&(k, fs[q.1 as usize])) {
                        if let Some(r) = grp.iter().find(|r| fs[r.1 as usize] == g) {
                            dsu.union(q.1, r.1);
                        }
                    }
                }
            }
            i = j;
        }
        let roots: Vec<u32> = (0..fs.len() as u32).map(|i| dsu.find(i)).collect();
        let mut uniq: Vec<u32> = roots.clone();
        uniq.sort_unstable();
        uniq.dedup();
        for &r in uniq.iter().skip(1) {
            let nv = pos.len() as u32;
            pos.push(pos[v as usize]);
            split += 1;
            for (i, &f) in fs.iter().enumerate() {
                if roots[i] == r {
                    moves.push((f, v, nv));
                }
            }
        }
    }
    for (f, v, nv) in moves {
        for x in tris[f as usize].iter_mut() {
            if *x == v {
                *x = nv;
            }
        }
    }
    (paired, unpaired, split, reasons)
}

// ------------------------------------------------------------------------------------------------ keep_closed
fn ekey(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

fn loop_count(bnd: &HashSet<(u32, u32)>) -> usize {
    let mut par: HashMap<u32, u32> = HashMap::new();
    fn find(par: &mut HashMap<u32, u32>, x: u32) -> u32 {
        let mut r = x;
        while let Some(&q) = par.get(&r) {
            if q == r {
                break;
            }
            r = q;
        }
        par.insert(x, r);
        r
    }
    for &(a, b) in bnd {
        par.entry(a).or_insert(a);
        par.entry(b).or_insert(b);
        let (ra, rb) = (find(&mut par, a), find(&mut par, b));
        if ra != rb {
            par.insert(ra, rb);
        }
    }
    let keys: Vec<u32> = par.keys().copied().collect();
    let roots: HashSet<u32> = keys.into_iter().map(|v| find(&mut par, v)).collect();
    roots.len()
}

/// input face id of each restored face (as stored, unflipped)
fn restored_sources(tris0: &[[u32; 3]], restored: &[[u32; 3]]) -> HashMap<[u32; 3], u32> {
    let want: HashSet<[u32; 3]> = restored.iter().flat_map(|t| [*t, [t[0], t[2], t[1]]]).collect();
    let mut m = HashMap::new();
    for (f, t) in tris0.iter().enumerate() {
        if want.contains(t) {
            m.entry(*t).or_insert(f as u32);
        }
    }
    m
}

fn append_tables(a: &mut crate::attrs::WedgeAttrs, e: &crate::attrs::WedgeAttrs) {
    a.uv0.extend_from_slice(&e.uv0);
    a.normal.extend_from_slice(&e.normal);
    a.color0.extend_from_slice(&e.color0);
    a.material.extend_from_slice(&e.material);
    for (x, y) in a.uv_extra.iter_mut().zip(&e.uv_extra) {
        x.extend_from_slice(y);
    }
    a.skin.extend_from_slice(&e.skin);
}

/// FYM-GM1b step 3 (`CleanParams::keep_closed`): the visibility drop never opens the mesh where keeping the wall
/// closes it. `tris0` = the welded input faces, `cur` = the output faces (same vertex ids; ids beyond the input's
/// are fill vertices). Dropped faces = input faces not in the output (as a vertex set); they are grouped into
/// edge-connected regions. A region is put back when every edge on its border is a boundary edge of the output,
/// none of its inner edges is used by the output, and the output faces along its border all agree on the
/// orientation (the region is reversed when they all run the same way as it). Putting such a region back never
/// adds a boundary or a non-manifold edge. Returns `cur` followed by the restored faces, and the counts.
pub fn restore_closing_regions(tris0: &[[u32; 3]], cur: &[[u32; 3]]) -> (Vec<[u32; 3]>, KeepClosedStats) {
    let mut st = KeepClosedStats::default();
    let count = |ts: &[[u32; 3]]| {
        let mut ec: HashMap<(u32, u32), u32> = HashMap::with_capacity(ts.len() * 2);
        for t in ts {
            for i in 0..3 {
                *ec.entry(ekey(t[i], t[(i + 1) % 3])).or_insert(0) += 1;
            }
        }
        ec
    };
    let ec0 = count(tris0);
    st.input_watertight = ec0.values().all(|&c| c == 2);
    let ec = count(cur);
    let bnd: HashSet<(u32, u32)> = ec.iter().filter(|(_, &c)| c == 1).map(|(e, _)| *e).collect();
    st.boundary_edges_before = bnd.len();
    st.loops_before = loop_count(&bnd);
    let mut out = cur.to_vec();
    if bnd.is_empty() {
        st.output_watertight = ec.values().all(|&c| c == 2);
        return (out, st);
    }
    // directed boundary edges of the output: (a, b) as the output face runs it
    let mut bdir: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(bnd.len());
    for t in cur {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            if bnd.contains(&ekey(a, b)) {
                bdir.insert(ekey(a, b), (a, b));
            }
        }
    }
    let sorted = |t: &[u32; 3]| {
        let mut s = *t;
        s.sort_unstable();
        s
    };
    let kept: HashSet<[u32; 3]> = cur.iter().map(sorted).collect();
    let mut seen_drop: HashSet<[u32; 3]> = HashSet::new();
    let dropped: Vec<u32> = (0..tris0.len() as u32)
        .filter(|&f| {
            let t = tris0[f as usize];
            t[0] != t[1] && t[1] != t[2] && t[0] != t[2] && !kept.contains(&sorted(&t)) && seen_drop.insert(sorted(&t))
        })
        .collect();
    // regions: edge-connected dropped faces
    let mut e2f: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (k, &f) in dropped.iter().enumerate() {
        let t = tris0[f as usize];
        for i in 0..3 {
            e2f.entry(ekey(t[i], t[(i + 1) % 3])).or_default().push(k as u32);
        }
    }
    let mut dsu = edges::Dsu::new(dropped.len());
    let mut ekeys: Vec<&(u32, u32)> = e2f.keys().collect();
    ekeys.sort_unstable();
    for e in ekeys {
        let fs = &e2f[e];
        for g in &fs[1..] {
            dsu.union(fs[0], *g);
        }
    }
    let mut regions: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    for k in 0..dropped.len() as u32 {
        regions.entry(dsu.find(k)).or_default().push(k);
    }
    // flood each region from the open loops, face by face, on top of the output's edge counts / directions;
    // a face goes in when no edge gets a third face and its edges that already have one face run opposite to it
    // (else reversed when they all run the same way); a region is kept when it closes loop edges and the open
    // edges it leaves behind are at most 5 % of those it closed (else rolled back)
    let mut cnt: HashMap<(u32, u32), u32> = ec.clone();
    let mut dir: HashMap<(u32, u32), (u32, u32)> = bdir;
    let mut f_of_e: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (k, &f) in dropped.iter().enumerate() {
        let t = tris0[f as usize];
        for i in 0..3 {
            f_of_e.entry(ekey(t[i], t[(i + 1) % 3])).or_default().push(k as u32);
        }
    }
    for ks in regions.values() {
        let touches = ks.iter().any(|&k| {
            let t = tris0[dropped[k as usize] as usize];
            (0..3).any(|i| cnt.get(&ekey(t[i], t[(i + 1) % 3])).copied() == Some(1))
        });
        if !touches {
            continue;
        }
        let inreg: HashSet<u32> = ks.iter().copied().collect();
        let mut added: Vec<[u32; 3]> = Vec::new();
        let mut flipped_first: Option<bool> = None;
        // (edge, count before, direction before) per change, for the roll back
        type Change = ((u32, u32), Option<u32>, Option<(u32, u32)>);
        let mut log: Vec<Change> = Vec::new();
        let mut done: HashSet<u32> = HashSet::new();
        let mut queue: std::collections::VecDeque<u32> = ks.iter().copied().collect();
        let mut guard = 0usize;
        while let Some(k) = queue.pop_front() {
            guard += 1;
            if guard > 8 * ks.len() + 16 || done.contains(&k) {
                if guard > 8 * ks.len() + 16 {
                    break;
                }
                continue;
            }
            let t = tris0[dropped[k as usize] as usize];
            let (mut same, mut opp, mut full) = (0, 0, false);
            for i in 0..3 {
                let (a, b) = (t[i], t[(i + 1) % 3]);
                match cnt.get(&ekey(a, b)).copied().unwrap_or(0) {
                    0 => {}
                    1 => {
                        if dir.get(&ekey(a, b)) == Some(&(a, b)) {
                            same += 1;
                        } else {
                            opp += 1;
                        }
                    }
                    _ => full = true,
                }
            }
            if full || same + opp == 0 || (same > 0 && opp > 0) {
                continue; // not (yet) attached, or it cannot go in: may be retried when a neighbour goes in
            }
            let nt = if same > 0 { [t[0], t[2], t[1]] } else { t };
            flipped_first.get_or_insert(same > 0);
            done.insert(k);
            for i in 0..3 {
                let (a, b) = (nt[i], nt[(i + 1) % 3]);
                log.push((ekey(a, b), cnt.get(&ekey(a, b)).copied(), dir.get(&ekey(a, b)).copied()));
                let c = cnt.entry(ekey(a, b)).or_insert(0);
                *c += 1;
                if *c == 1 {
                    dir.insert(ekey(a, b), (a, b));
                }
                for &g in f_of_e.get(&ekey(a, b)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    if inreg.contains(&g) && !done.contains(&g) {
                        queue.push_back(g);
                    }
                }
            }
            added.push(nt);
        }
        let mut closed = 0usize;
        let mut opened = 0usize;
        let mut seen_e: HashSet<(u32, u32)> = HashSet::new();
        for t in &added {
            for i in 0..3 {
                let e = ekey(t[i], t[(i + 1) % 3]);
                if seen_e.insert(e) {
                    let c = cnt.get(&e).copied().unwrap_or(0);
                    if bnd.contains(&e) && c == 2 {
                        closed += 1;
                    } else if !bnd.contains(&e) && c == 1 {
                        opened += 1;
                    }
                }
            }
        }
        if closed > 0 && opened * 20 <= closed {
            st.flipped_regions += usize::from(flipped_first == Some(true));
            st.restored_regions += 1;
            st.restored_faces += added.len();
            out.extend(added);
        } else {
            // roll back (change log, newest first)
            for (e, c, d) in log.into_iter().rev() {
                match c {
                    Some(c) => cnt.insert(e, c),
                    None => cnt.remove(&e),
                };
                match d {
                    Some(d) => dir.insert(e, d),
                    None => dir.remove(&e),
                };
            }
            st.refused_regions += 1;
        }
    }
    let ec2 = count(&out);
    let bnd2: HashSet<(u32, u32)> = ec2.iter().filter(|(_, &c)| c == 1).map(|(e, _)| *e).collect();
    st.boundary_edges_after = bnd2.len();
    st.loops_after = loop_count(&bnd2);
    st.output_watertight = ec2.values().all(|&c| c == 2);
    (out, st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::halfedge::topology_report;
    use crate::primitives::*;

    fn merge(a: &TriMesh, b: &TriMesh) -> TriMesh {
        let mut m = a.clone();
        let off = m.n_verts() as u32;
        m.positions.extend(b.positions.iter().copied());
        m.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        m
    }
    fn quiet(_: &str) {}

    /// FYM-FIX340: after a re-indexing the part table speaks of the new ids; a part whose vertices are gone from the
    /// array still counts as kept when the output holds its positions again (the set-aside inner parts).
    #[test]
    fn input_parts_follow_a_reindexing() {
        let old: Vec<V3> = (0..9).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut parts = InputParts::of(&[[0, 1, 2], [3, 4, 5], [6, 7, 8]], old.len());
        // part 1 (vertices 3..6) leaves the array, part 2 moves down into its ids
        let new: Vec<V3> = [0, 1, 2, 6, 7, 8].map(|i| old[i]).to_vec();
        parts.remap(&old, &new, &[]);
        let out = [[0, 1, 2], [3, 4, 5]];
        assert_eq!(parts.dropped(&new, &out, 64).map(|d| (d.parts_in, d.parts_kept)), Some((3, 2)));
        // only the last part is left: its new ids must not count for the part that had them before
        assert_eq!(parts.dropped(&new, &out[1..], 64).map(|d| d.parts_kept), Some(1));
        // part 1 is appended again at the end, as a set-aside part is
        let mut with_aside = new.clone();
        with_aside.extend_from_slice(&old[3..6]);
        assert_eq!(parts.dropped(&with_aside, &[[0, 1, 2], [3, 4, 5], [6, 7, 8]], 64), None);
    }

    /// An axis-aligned box as 8 vertices and 12 outward triangles, appended to `m`.
    fn add_box(m: &mut (Vec<V3>, Vec<[u32; 3]>), lo: V3, hi: V3) {
        let o = m.0.len() as u32;
        for i in 0..8 {
            m.0.push([0, 1, 2].map(|k| if i >> k & 1 == 1 { hi[k] } else { lo[k] }));
        }
        for q in [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] {
            m.1.push([q[0] + o, q[1] + o, q[2] + o]);
            m.1.push([q[0] + o, q[2] + o, q[3] + o]);
        }
    }

    fn close_outer_params() -> CleanParams {
        CleanParams { close: "outer".into(), min_escapes: 0, strip: false, strip_after_seal: false, ..Default::default() }
    }

    /// FYM-FIX340b: two boxes with coplanar faces cannot be united unperturbed: the retry moves one box's vertices,
    /// and their part labels have to move with them.
    #[test]
    fn close_outer_perturbed_union_keeps_the_part_labels() {
        let mut m = (Vec::new(), Vec::new());
        add_box(&mut m, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        add_box(&mut m, [0.5, 0.0, 0.0], [1.5, 1.0, 1.0]);
        let (_, rep) = clean(&TriMesh::new(m.0, m.1), &close_outer_params(), &quiet);
        let skin = rep.close.as_ref().unwrap().skin.as_ref().unwrap();
        assert!(skin.perturbed_pairs > 0 && skin.merged == 1, "{skin:?}");
        assert_eq!(rep.parts_dropped, None, "{skin:?}");
    }

    /// FYM-FIX340b: far from the origin the passes run on shifted coordinates; a set-aside inner part is appended at
    /// its original positions and must still be found in the part table.
    #[test]
    fn close_outer_far_from_the_origin_keeps_the_inner_part() {
        let mut m = (Vec::new(), Vec::new());
        let at = |x: f64, y: f64, z: f64| [x + 1000.0, y - 2000.0, z + 3000.0];
        add_box(&mut m, at(0.0, 0.0, 0.0), at(1.0, 1.0, 1.0));
        add_box(&mut m, at(0.71, 0.13, 0.17), at(1.53, 0.87, 0.83));
        add_box(&mut m, at(0.1, 0.1, 0.1), at(0.6, 0.6, 0.6));
        let (_, rep) = clean(&TriMesh::new(m.0, m.1), &close_outer_params(), &quiet);
        assert_eq!(rep.inner_parts_kept.as_ref().map(|i| i.found), Some(1));
        assert_eq!(rep.close.as_ref().unwrap().skin.as_ref().unwrap().merged, 1);
        assert_eq!(rep.parts_dropped, None);
    }

    /// FYM-FIX340b: the guard of the opt-in switches takes the default path's surface; the part table has to be that
    /// path's too. (The two paths rarely disagree on an input vertex's id, so the table itself is compared.)
    #[test]
    fn close_outer_optin_fallback_takes_the_default_paths_part_table() {
        // a box whose top is a spike pushed down through its bottom, which counts as a fill: the opt-in path cuts that
        // crossing itself; a second box overlaps it, so both paths renumber in `skin.outer`
        let mut m = (Vec::new(), Vec::new());
        add_box(&mut m, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        m.1.drain(6..8);
        m.0.push([0.9, -0.6, 1.1]);
        m.1.extend([[2, 6, 8], [6, 7, 8], [7, 3, 8], [3, 2, 8]]);
        add_box(&mut m, [1.71, 0.13, 0.17], [2.53, 0.87, 0.83]);
        let run = |optin: bool| {
            let p = CleanParams { close_resolve_fill_crossings: optin, ..close_outer_params() };
            let (mut pos, mut cur) = (m.0.clone(), m.1.clone());
            let mut fill: Vec<bool> = (0..cur.len()).map(|f| f == 4 || f == 5).collect();
            let mut unres = vec![false; cur.len()];
            let mut parts = InputParts::of(&cur, pos.len());
            let mut cs = CloseStats::default();
            close_final(&mut pos, &mut cur, None, &mut fill, &mut unres, &p, &quiet, &mut cs, Some(&mut parts));
            (pos, parts.of_vertex, cs)
        };
        let (opt_pos, opt_table, opt) = run(true);
        FORCE_OPTIN_DEFECTS.set(1_000_000);
        let (pos, table, cs) = run(true);
        FORCE_OPTIN_DEFECTS.set(0);
        let (def_pos, def_table, _) = run(false);
        assert!(opt.self_crossings.as_ref().unwrap().regions_resolved > 0, "{opt:?}");
        assert!(cs.optin_fallback.is_some(), "{cs:?}");
        // the two paths differ here, so the wrong table would show
        assert_ne!((&opt_pos, &opt_table), (&def_pos, &def_table));
        assert_eq!((pos, table), (def_pos, def_table));
    }

    /// FYM-FIX340b: `close_max_hidden_gain` puts the pre-close surface back; its part table has to come back with it.
    #[test]
    fn close_outer_undone_puts_the_part_table_back() {
        // an open-topped room (faces 6, 7 of a box are its +y side) holding an inward-facing box, a cavity that is
        // seen through the opening and hidden once the room is closed
        let mut m = (Vec::new(), Vec::new());
        add_box(&mut m, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        m.1.drain(6..8);
        add_box(&mut m, [0.3, 0.3, 0.3], [1.7, 1.7, 1.7]);
        let n = m.1.len();
        m.1[n - 12..].iter_mut().for_each(|t| t.swap(1, 2));
        // eight unused vertices, then a box of its own: once `skin.outer` drops the unused ones, this box's new ids
        // are exactly theirs, so a table left re-indexed reads the box as gone
        m.0.extend((0..8).map(|i| [9.0 + i as f64, 9.0, 9.0]));
        add_box(&mut m, [7.0, 0.0, 0.0], [7.5, 0.5, 0.5]);
        // a post through the opening: `skin.outer` unites it with the closed room (and keeps the passes from sealing)
        add_box(&mut m, [1.75, 0.7, 0.7], [1.95, 2.9, 1.3]);
        let p = CleanParams {
            close_max_hidden_gain: 1e-12,
            fix_orientation: false,
            seal_max_edges: 3,
            ..close_outer_params()
        };
        let (_, rep) = clean(&TriMesh::new(m.0, m.1), &p, &quiet);
        let c = rep.close.as_ref().unwrap();
        assert!(c.undone && c.skin.as_ref().unwrap().merged > 0, "{c:?}");
        assert_eq!(rep.parts_dropped, None, "{c:?}");
    }

    /// FYM-FIX340b: moving back from the grid origin gives the unbound positions their original bits, whatever their
    /// sign and size against the origin.
    #[test]
    fn input_parts_shift_back_is_bit_exact() {
        for org in [[0.0, 0.0, 0.0], [1000.0, -2000.0, 3.0e6]] {
            let orig: Vec<V3> = vec![
                [-1.0, 0.5, 1.0],
                [0.0, -0.0, 1000.0],
                [-0.0, 0.0, -0.0],
                [1e-20, -1e-20, 0.1],
                [0.3, -7.25, 2.5e-300],
                [5.0, 5.0, 5.0],
            ];
            let mut parts = InputParts::of(&[[0, 1, 2], [2, 3, 4], [5, 5, 5]], orig.len());
            let labels = parts.of_vertex.clone();
            let shifted: Vec<V3> = orig.iter().map(|&q| sub(q, org)).collect();
            // every vertex leaves the array
            parts.remap(&shifted, &[], &[]);
            parts.shift_back(org, &orig, &labels);
            let bits = |v: &mut Vec<[u64; 3]>| {
                v.sort_unstable();
                v.dedup();
            };
            let mut got: Vec<[u64; 3]> = parts.unbound.iter().map(|(q, _)| q.map(f64::to_bits)).collect();
            let mut want: Vec<[u64; 3]> = orig.iter().map(|q| q.map(f64::to_bits)).collect();
            bits(&mut got);
            bits(&mut want);
            assert_eq!(got, want, "org {org:?} {labels:?}");
        }
    }

    #[test]
    fn fix318_f3_snapshot_reads_back_bit_exact_and_falls_back_to_memory() {
        let odd = f64::from_bits(0x7ff8_0000_dead_beef); // a NaN payload
        let pos: Vec<V3> = vec![[0.0, -0.0, odd], [1.0e-310, f64::INFINITY, -1.5]];
        let tris = vec![[0u32, 1, u32::MAX]];
        let a = crate::attrs::WedgeAttrs {
            uv0: vec![[0.25, -0.0]; 3],
            normal: vec![[0.0, 0.0, 1.0]; 3],
            color0: vec![[1.0, 0.5, 0.25, 0.125]; 3],
            material: vec![7],
            uv_extra: vec![vec![[2.0, 3.0]; 3], Vec::new()],
            notes: vec!["kept".into()],
            ..Default::default()
        };
        let bits = |p: &[V3]| p.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
        let dir = std::env::temp_dir();
        let missing = dir.join(format!("fym_no_such_dir_{}", std::process::id())).join("x");
        for (d, on_disk) in [(dir, true), (missing, false)] {
            for attrs in [None, Some(&a)] {
                let snap = RetrySnapshot::take(&d, &pos, &tris, attrs, &quiet);
                assert_eq!(matches!(snap, RetrySnapshot::Scratch { .. }), on_disk);
                let (p, t, got) = snap.restore().unwrap();
                assert_eq!(bits(&p), bits(&pos));
                assert_eq!(t, tris);
                assert_eq!(got.as_ref(), attrs);
            }
        }
    }

    #[test]
    fn fix328_a_writer_removes_only_the_name_it_still_owns() {
        let p = std::env::temp_dir().join(format!("fym_fix328_owned_{}", std::process::id()));
        std::fs::write(&p, b"x").unwrap();
        // handed on (to the `Scratch`): dropping the writer's guard removes nothing
        let mut g = scratch::Owned(Some(p.clone()));
        assert_eq!(g.take_name(), Some(p.clone()));
        assert_eq!(g.take_name(), None);
        drop(g);
        assert!(p.exists());
        // still owned (an I/O error before `finish`): removed
        drop(scratch::Owned(Some(p.clone())));
        assert!(!p.exists());
    }

    #[test]
    fn fix328_the_drop_note_names_the_counts_and_the_rule() {
        let d = DroppedParts { parts_in: 20, parts_kept: 1, dropped: 19, small: 19, max_faces: 64 };
        assert_eq!(d.note(), "clean: dropped 19 of 20 parts (19 small components of at most 64 triangles); the output keeps 1 part");
        let d = DroppedParts { parts_in: 4, parts_kept: 2, dropped: 2, small: 1, max_faces: 64 };
        assert_eq!(d.note(), "clean: dropped 2 of 4 parts (1 small component of at most 64 triangles, 1 larger component); the output keeps 2 parts");
    }

    /// A closed sphere with spikes: many faces escape only along a later ray, so the memo has entries.
    fn spiky(subdiv: u32, amp: f64) -> TriMesh {
        let mut m = icosphere(1.0, subdiv);
        for (i, p) in m.positions.iter_mut().enumerate() {
            let x = (i as u64).wrapping_mul(2_654_435_761).wrapping_add(12_345) & 0xffff_ffff;
            let k = 1.0 + amp * (((x ^ (x >> 13)) % 1000) as f64 / 1000.0 - 0.5);
            *p = [p[0] * k, p[1] * k, p[2] * k];
        }
        m
    }

    #[test]
    fn fix318_f4_the_last_pass_keeps_no_memo() {
        assert!(escape_memo_on(), "FYMESHER_CLEAN_ESCAPE_MEMO=0 disables the escape memo under test");
        let m = spiky(4, 0.6);
        // passes_stop < 0: no early stop, the last pass is the one the pass count names
        let p = CleanParams { passes: 2, passes_stop: -1.0, ..Default::default() };
        MEMO_CAPACITIES.with_borrow_mut(Vec::clear);
        let _ = clean(&m, &p, &quiet);
        let caps = MEMO_CAPACITIES.with_borrow(Vec::clone);
        assert_eq!(caps.len(), 2);
        assert!(caps[0] > 0, "the fixture must fill the memo in pass 1");
        assert_eq!(caps[1], 0, "the memo of the last pass is never read");
    }

    #[test]
    fn fix318_f4_a_converged_later_pass_keeps_no_memo() {
        assert!(escape_memo_on(), "FYMESHER_CLEAN_ESCAPE_MEMO=0 disables the escape memo under test");
        // the default 4 passes stop early on a mesh with every face visible: the pass that stops the loop must not keep
        // a memo either (a prediction: with faces failing visibility in that pass the memo is still built)
        let m = spiky(4, 0.2);
        MEMO_CAPACITIES.with_borrow_mut(Vec::clear);
        let (_, rep) = clean(&m, &CleanParams::default(), &quiet);
        let caps = MEMO_CAPACITIES.with_borrow(Vec::clone);
        assert!(rep.passes.len() >= 2 && rep.passes.len() < 4, "early stop expected: {} passes", rep.passes.len());
        assert!(caps[0] > 0, "the fixture must fill the memo in pass 1");
        assert!(rep.passes.iter().all(|s| s.dropped == 0 && s.visible_after_k1 == m.n_faces()), "every face visible");
        assert_eq!(*caps.last().unwrap(), 0, "memo kept by the pass that ended the loop: {caps:?}");
    }

    #[test]
    fn fix318_f5_par_map_ticked_holds_one_result_buffer() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            let order: Vec<u32> = (0..1u32 << 19).collect();
            let size = order.len() * std::mem::size_of::<[u8; 16]>();
            let (out, peak) = crate::test_alloc::peak_of(|| par_map_ticked(&order, |x| [x as u8; 16]));
            assert!(out.iter().enumerate().all(|(i, v)| *v == [i as u8; 16]));
            assert!(peak <= size + (64 << 10), "peak {peak} bytes for a result of {size} bytes");
        });
    }

    fn replay_bytes(tag: &str, bytes: &[u8]) -> Option<std::io::Error> {
        let path = std::env::temp_dir().join(format!("fym_close_replay_{}_{}.bin", std::process::id(), tag));
        std::fs::write(&path, bytes).expect("write dump");
        let r = close_stage_replay(&path, &CleanParams::default(), &quiet);
        let _ = std::fs::remove_file(&path);
        r.err()
    }

    fn valid_dump(tag: &str, cur: &[[u32; 3]], fill_len: usize) -> Vec<u8> {
        let pos: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let fill = vec![false; fill_len];
        let unres = vec![false; cur.len()];
        let path = std::env::temp_dir().join(format!("fym_close_dump_{}_{}.bin", std::process::id(), tag));
        write_stage_dump(&path, &pos, cur, &fill, &unres).expect("write dump");
        let b = std::fs::read(&path).expect("read dump");
        let _ = std::fs::remove_file(&path);
        b
    }

    #[test]
    fn close_stage_replay_rejects_bad_dumps() {
        let tet = [[0u32, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        let good = valid_dump("good", &tet, 4);
        assert!(replay_bytes("good", &good).is_none(), "a valid dump must still replay");
        // every strict prefix is a truncated dump
        for n in 0..good.len() {
            let e = replay_bytes("prefix", &good[..n]).unwrap_or_else(|| panic!("prefix {n} accepted"));
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "prefix {n}");
        }
        // huge counts, in each of the four count positions
        let huge = (u64::MAX - 17).to_le_bytes();
        let e = replay_bytes("huge0", &huge).expect("huge position count");
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidData);
        let mut b = good.clone();
        b[..8].copy_from_slice(&huge);
        assert_eq!(replay_bytes("huge1", &b).expect("huge np").kind(), std::io::ErrorKind::InvalidData);
        let nt_at = 8 + 4 * 24;
        let mut b = good.clone();
        b[nt_at..nt_at + 8].copy_from_slice(&huge);
        assert_eq!(replay_bytes("huge2", &b).expect("huge nt").kind(), std::io::ErrorKind::InvalidData);
        let nf_at = nt_at + 8 + 4 * 12;
        let mut b = good.clone();
        b[nf_at..nf_at + 8].copy_from_slice(&huge);
        assert_eq!(replay_bytes("huge3", &b).expect("huge nf").kind(), std::io::ErrorKind::InvalidData);
        // face index out of range
        let bad_idx = [[0u32, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 4]];
        let b = valid_dump("idx", &bad_idx, 4);
        assert_eq!(replay_bytes("idx", &b).expect("index 4 of 4 vertices").kind(), std::io::ErrorKind::InvalidData);
        // flag count differing from the face count
        let b = valid_dump("flags", &tet, 3);
        assert_eq!(replay_bytes("flags", &b).expect("3 flags for 4 faces").kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn boundary_over_base_table_matches_masked_build() {
        // pseudo-random faces over 40 vertices incl. repeated indices and shared/non-manifold edges
        let mut x = 12345u64;
        let mut rnd = |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) % n) as u32
        };
        let tris: Vec<[u32; 3]> = (0..300).map(|_| [rnd(40), rnd(40), rnd(40)]).collect();
        let degen: Vec<bool> = tris.iter().map(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]).collect();
        let base = EdgeTable::build_masked(&tris, |f| !degen[f]);
        for seed in 0..8u32 {
            let keep: Vec<bool> = (0..tris.len()).map(|f| (f as u32).wrapping_mul(2654435761).rotate_left(seed) % 3 != 0).collect();
            let a = edges::boundary_count(&tris, |f| keep[f]);
            let b = boundary_over(&base, |f| keep[f] && !degen[f]);
            assert_eq!(a, b);
        }
        assert_eq!(edges::boundary_count(&tris, |f| !degen[f]), boundary_over(&base, |f| !degen[f]));
    }

    #[test]
    fn double_shell_keeps_the_outer_skin() {
        // outer sphere r=1 (outward), inner sphere r=0.98 (outward too: a voxel double shell)
        let outer = icosphere(1.0, 3);
        let inner = icosphere(0.98, 3);
        let m = merge(&outer, &inner);
        let (out, rep) = clean(&m, &CleanParams::default(), &quiet);
        assert_eq!(out.n_faces(), outer.n_faces(), "{rep:?}");
        let r = topology_report(&out);
        assert!(r.closed_manifold, "{r:?}");
        assert_eq!(r.components, 1);
        // the kept skin is the outer one
        assert!(out.positions.iter().all(|p| (norm(*p) - 1.0).abs() < 1e-9));
    }

    #[test]
    fn inward_facing_outer_skin_is_flipped() {
        let mut s = icosphere(1.0, 2);
        for t in &mut s.triangles {
            t.swap(1, 2);
        }
        let (out, rep) = clean(&s, &CleanParams::default(), &quiet);
        assert_eq!(rep.passes[0].back_only_flipped, s.n_faces());
        let r = topology_report(&out);
        assert!(r.closed_manifold);
        // outward now: positive volume
        let vol: f64 = out.triangles.iter().map(|t| {
            let (a, b, c) = (out.positions[t[0] as usize], out.positions[t[1] as usize], out.positions[t[2] as usize]);
            dot(a, cross(b, c)) / 6.0
        }).sum();
        assert!(vol > 0.0);
    }

    #[test]
    fn holes_are_sealed_and_planar_cap_is_flat() {
        // a cube with one face missing -> 1 loop of 4 edges -> sealed, closed again
        let mut c = cube();
        c.triangles.truncate(10);
        let (out, rep) = clean(&c, &CleanParams::default(), &quiet);
        let r = topology_report(&out);
        assert!(r.closed_manifold, "{r:?} {:?}", rep.passes[0].seal);
        assert_eq!(out.n_faces(), 12);
    }

    #[test]
    fn big_loop_is_filled_by_chord_split() {
        // an open cylinder-like cup: a sphere with a large cap removed (loop of many edges)
        let s = icosphere(1.0, 4);
        let tris: Vec<[u32; 3]> = s
            .triangles
            .iter()
            .copied()
            .filter(|t| {
                let c = scale(add(add(s.positions[t[0] as usize], s.positions[t[1] as usize]), s.positions[t[2] as usize]), 1.0 / 3.0);
                c[2] < 0.6
            })
            .collect();
        let cup = TriMesh::new(s.positions.clone(), tris);
        let p = CleanParams { seal_dp_max: 24, ..Default::default() };
        let (out, rep) = clean(&cup, &p, &quiet);
        let r = topology_report(&out);
        assert_eq!(r.nonmanifold_edges + r.inconsistent_edges + r.degenerate_faces, 0);
        assert!(rep.passes[0].seal.sealed_big >= 1 || rep.passes[0].seal.sealed_small >= 1, "{:?}", rep.passes[0].seal);
        assert_eq!(r.boundary_edges, 0, "{:?}", rep.passes[0].seal);
    }

    /// FYM-H1: an icosphere with the cap z > zc cut off (the hole the seal fills).
    fn h1_cup(zc: f64) -> TriMesh {
        let s = icosphere(1.0, 4);
        let tris: Vec<[u32; 3]> = s
            .triangles
            .iter()
            .copied()
            .filter(|t| {
                let c = scale(add(add(s.positions[t[0] as usize], s.positions[t[1] as usize]), s.positions[t[2] as usize]), 1.0 / 3.0);
                c[2] < zc
            })
            .collect();
        let mut m = TriMesh::new(s.positions.clone(), tris);
        m.remove_unreferenced();
        m
    }

    /// (mean | |p| - 1 | over the output vertices not on the input, min fill angle (deg), fill edge-length CV)
    fn h1_cap_stats(inp: &TriMesh, out: &TriMesh) -> (f64, f64, f64, usize) {
        let old: HashSet<[u64; 3]> = inp.positions.iter().map(|p| p.map(f64::to_bits)).collect();
        let newv: Vec<bool> = out.positions.iter().map(|p| !old.contains(&p.map(f64::to_bits))).collect();
        let d: Vec<f64> = out.positions.iter().zip(&newv).filter(|x| *x.1).map(|x| (norm(*x.0) - 1.0).abs()).collect();
        let dev = d.iter().sum::<f64>() / d.len().max(1) as f64;
        // fill faces = faces not in the input (by position triple)
        let key3 = |m: &TriMesh, t: &[u32; 3]| {
            let mut k = t.map(|v| m.positions[v as usize].map(f64::to_bits));
            k.sort_unstable();
            k
        };
        let inf: HashSet<[[u64; 3]; 3]> = inp.triangles.iter().map(|t| key3(inp, t)).collect();
        let (mut amin, mut lens) = (180.0f64, Vec::new());
        for t in out.triangles.iter().filter(|t| !inf.contains(&key3(out, t))) {
            let p = t.map(|v| out.positions[v as usize]);
            for k in 0..3 {
                let (a, b, c) = (p[k], p[(k + 1) % 3], p[(k + 2) % 3]);
                lens.push(dist(a, b));
                amin = amin.min(dot(normalize(sub(b, a)), normalize(sub(c, a))).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        let m = lens.iter().sum::<f64>() / lens.len().max(1) as f64;
        let cv = (lens.iter().map(|l| (l - m) * (l - m)).sum::<f64>() / lens.len().max(1) as f64).sqrt() / m.max(1e-300);
        (dev, amin, cv, d.len())
    }

    #[test]
    fn h1_fill_modes_close_the_cup_and_fair_follows_the_sphere() {
        let cup = h1_cup(0.6);
        let run = |mode: &str| {
            let p = CleanParams { fill: mode.into(), ..Default::default() };
            let (out, rep) = clean(&cup, &p, &quiet);
            let r = topology_report(&out);
            assert!(r.closed_manifold, "{mode}: {r:?} {:?}", rep.passes[0].seal);
            (out, rep)
        };
        let (om, rm) = run("minimal");
        let (or, rr) = run("refine");
        let (of, rf) = run("fair");
        assert!(rm.fill.is_none());
        let fsr = rr.fill.clone().expect("refine reports fill");
        let fsf = rf.fill.clone().expect("fair reports fill");
        // the passes (and so the topology the seal reached) are those of `minimal`; only the patches differ
        assert_eq!(rr.passes.len(), rm.passes.len());
        assert_eq!(fsr.fill_faces_in, fsf.fill_faces_in);
        assert!(fsr.refine_new_vertices > 10 && fsf.faired_vertices > 10, "{fsr:?} {fsf:?}");
        let (sm, sr, sf) = (h1_cap_stats(&cup, &om), h1_cap_stats(&cup, &or), h1_cap_stats(&cup, &of));
        // refinement: no more sliver fill (edge-length CV down, min angle up)
        assert!(sr.2 < 0.6 * sm.2 && sr.1 > sm.1, "minimal {sm:?} refine {sr:?}");
        // fairing: the new vertices sit much closer to the removed sphere cap than the flat refined ones
        assert!(sf.0 < 0.5 * sr.0, "refine {sr:?} fair {sf:?}");
        assert!(sf.2 < 0.6 * sm.2, "fair keeps the refined spacing: minimal {sm:?} fair {sf:?}");
    }

    #[test]
    fn h1_default_fill_is_minimal_and_absent_from_the_report() {
        let p = CleanParams::default();
        assert_eq!(p.fill, "minimal");
        let v = serde_json::to_value(&p).unwrap();
        assert!(v.get("fill").is_none(), "default params serialise exactly as before");
        let (_, rep) = clean(&h1_cup(0.6), &p, &quiet);
        let v = serde_json::to_value(&rep.passes[0].seal).unwrap();
        assert!(v.get("zipped_slits").is_none());
        assert!(serde_json::to_value(&rep).unwrap().get("fill").is_none());
    }

    #[test]
    fn kl2_close_outer_zips_a_collinear_slit_with_the_default_fill() {
        // FYM-KL2 step 7: `close: outer` must end closed; a 3-edge collinear slit (a degenerate stitch dropped) has no
        // triangulation, and the slit zip (FYM-H1) used to run only under `fill: refine | fair`, so `close: outer`
        // with the default fill opened a closed input (public unirig-tripo-carrot: 2 slit loops, 6 boundary edges,
        // exit 3). Same fixture as h1_collinear_stitch_slit_is_zipped_with_fill_refine.
        let pos = vec![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
            [0.5, 0.5, 0.0],
        ];
        let tris = vec![
            [0, 8, 1], [8, 2, 1], [0, 3, 2], [0, 2, 8],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ];
        let m = TriMesh::new(pos, tris);
        let p = CleanParams { min_escapes: 0, passes: 1, close: "outer".into(), ..Default::default() };
        assert_eq!(p.fill, "minimal");
        let (o, r) = clean(&m, &p, &quiet);
        let t = topology_report(&o);
        assert!(t.closed_manifold && t.boundary_edges == 0, "{t:?} {:?}", r.passes[0].seal);
        assert!(r.passes.iter().map(|x| x.seal.zipped_slits).sum::<usize>() >= 1);
        // the default clean (no close) is unchanged: the slit stays open as before (minimal fill)
        let p0 = CleanParams { min_escapes: 0, passes: 1, ..Default::default() };
        let (o0, _) = clean(&m, &p0, &quiet);
        assert!(topology_report(&o0).boundary_edges > 0);
    }

    #[test]
    fn h1_collinear_stitch_slit_is_zipped_with_fill_refine() {
        // a closed tetra-like solid whose one edge carries a zero-area stitch triangle: the clean drops it as
        // degenerate, which leaves a 3-edge collinear slit that no triangulation can close
        // a unit box whose bottom diagonal 0-2 is split at vertex 8 on one side only
        let pos = vec![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], // bottom
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0], // top
            [0.5, 0.5, 0.0], // on the bottom diagonal 0-2
        ];
        let tris = vec![
            // bottom (facing -z): (0,2,1) split at 8 -> (0,8,1), (8,2,1); (0,3,2) whole; stitch (0,2,8) degenerate
            [0, 8, 1], [8, 2, 1], [0, 3, 2], [0, 2, 8],
            // top
            [4, 5, 6], [4, 6, 7],
            // sides
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ];
        let m = TriMesh::new(pos, tris);
        let p0 = CleanParams { min_escapes: 0, passes: 1, ..Default::default() };
        let (o0, r0) = clean(&m, &p0, &quiet);
        assert!(topology_report(&o0).boundary_edges > 0, "minimal leaves the slit open: {:?}", r0.passes[0].seal);
        let p1 = CleanParams { fill: "refine".into(), ..p0.clone() };
        let (o1, r1) = clean(&m, &p1, &quiet);
        let t1 = topology_report(&o1);
        assert!(t1.closed_manifold, "{t1:?} {:?}", r1.passes[0].seal);
        assert_eq!(r1.passes[0].seal.zipped_slits, 1);
        assert_eq!(o1.n_verts(), 9, "the zip adds no vertex and moves none");
    }

    #[test]
    fn nonmanifold_fin_is_detached() {
        // a closed cube plus a fin sharing one cube edge
        let mut c = cube();
        let n = c.n_verts() as u32;
        let (a, b) = (c.triangles[0][0], c.triangles[0][1]);
        let pa = c.positions[a as usize];
        c.positions.push(add(pa, [0.3, 0.3, 0.3]));
        c.triangles.push([a, b, n]);
        let r0 = topology_report(&c);
        assert_eq!(r0.nonmanifold_edges, 1);
        let p = CleanParams { strip: false, ..Default::default() };
        let (out, _rep) = clean(&c, &p, &quiet);
        let r = topology_report(&out);
        assert_eq!(r.nonmanifold_edges + r.inconsistent_edges + r.degenerate_faces, 0, "{r:?}");
    }

    /// FYM-PERF350: a loop above the DP size searches its fill directions in batches, one per thread; the direction
    /// taken is still the first that passes, so 1 thread (one direction at a time) and 8 give the same mesh. The
    /// fairness threshold moves which direction passes first.
    #[test]
    fn perf350_batched_fill_directions_take_the_sequential_one() {
        // an open tube with a wavy, twisted rim at each end: two loops of 48 edges
        let (n, rings) = (48u32, 4u32);
        let pos: Vec<V3> = (0..rings)
            .flat_map(|r| {
                (0..n).map(move |i| {
                    let a = f64::from(i) / f64::from(n) * std::f64::consts::TAU;
                    let wave = if r == 0 || r == rings - 1 { 0.45 * (3.0 * a).sin() + 0.2 * (5.0 * a).cos() } else { 0.0 };
                    let rad = 1.0 + 0.15 * (4.0 * a).sin();
                    [rad * a.cos(), rad * a.sin(), f64::from(r) * 0.8 + wave]
                })
            })
            .collect();
        let mut tris = Vec::new();
        for r in 0..rings - 1 {
            for i in 0..n {
                let (a, b) = (r * n + i, r * n + (i + 1) % n);
                tris.push([a, b, b + n]);
                tris.push([a, b + n, a + n]);
            }
        }
        let input = TriMesh::new(pos, tris);
        let run = |threads: usize, mean_cos: f64| {
            let p = CleanParams {
                min_escapes: 0,
                passes: 1,
                strip: false,
                seal_dp_max: 8,
                seal_max_edges: 8,
                seal_big_mean_cos: mean_cos,
                ..Default::default()
            };
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let (out, rep) = pool.install(|| clean(&input, &p, &|_| {}));
            (out.positions, out.triangles, format!("{:?}", rep.passes[0].seal.open_reasons))
        };
        let mut distinct = std::collections::BTreeSet::new();
        for mean_cos in [-1.0, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.1] {
            let one = run(1, mean_cos);
            assert!(one == run(8, mean_cos), "mean_cos {mean_cos}: 8 threads differ from 1");
            distinct.insert(format!("{one:?}"));
        }
        assert!(distinct.len() >= 2, "the thresholds must select different fills, got {}", distinct.len());
    }

    #[test]
    fn perf354_random_probe_matches_full_search() {
        let mut seed = 0x354c_u64;
        let mut next = || {
            seed = splitmix(seed);
            seed
        };
        let mut successes = 0;
        for case in 0..4096 {
            let n = 5 + (next() % 12) as u32;
            let q: Vec<_> = (0..n).collect();
            let mut pos: Vec<V3> = q.iter().map(|&i| {
                let a = f64::from(i) * std::f64::consts::TAU / f64::from(n);
                let r = 1.0 + (next() % 8) as f64 / 8.0;
                [r * a.cos(), r * a.sin(), (next() % 9) as f64 / 8.0]
            }).collect();
            match case % 5 {
                0 => pos[1] = pos[0],
                1 => pos[..3].copy_from_slice(&[[1.0, 0.0, 0.0], [1.0, 0.5, 0.0], [1.0, 1.0, 0.0]]),
                _ => {}
            }
            let mut keys = Vec::new();
            let mut added = HashSet::new();
            for i in 0..n {
                keys.push(key(i, (i + 1) % n));
                for j in i + 2..n {
                    match next() % 12 {
                        0 => keys.push(key(i, j)),
                        1 => { added.insert(key(i, j)); }
                        _ => {}
                    }
                }
            }
            keys.sort_unstable();
            let ctx = FillCtx { pos: &pos, new_pos: vec![], keys: &keys, added, journal: vec![], outer: &HashMap::new() };
            let nl = normalize([(next() % 9) as f64 - 4.0, (next() % 9) as f64 - 4.0, 6.0]);
            let min_cos = (next() % 5) as f64 / 10.0;
            let full = search_polygon::<false>(&mut ctx.fork(), &q, 8, nl, min_cos, 0);
            let probe = search_polygon::<true>(&mut ctx.fork(), &q, 8, nl, min_cos, 0);
            assert_eq!(probe.is_some(), full.is_some(), "case {case}, n={n}");
            successes += usize::from(full.is_some());
        }
        assert!((1..4096).contains(&successes));
    }

    #[test]
    fn perf354_probe_preserves_weighted_search_and_edges() {
        let q: Vec<_> = (0..36u32).collect();
        let pos: Vec<_> = q.iter().map(|&i| {
            let a = f64::from(i) * std::f64::consts::TAU / q.len() as f64;
            [a.cos(), a.sin(), 0.35 * (5.0 * a).sin()]
        }).collect();
        let ctx = FillCtx { pos: &pos, new_pos: vec![], keys: &[key(0, 8)], added: HashSet::from([key(7, 26)]), journal: vec![], outer: &HashMap::new() };
        let mut outcomes = HashSet::new();
        for d in candidate_normals(&ctx, &q, newell(&ctx, &q), 24, 90.0) {
            let (mut reference, mut fast) = (ctx.fork(), ctx.fork());
            let expected = search_polygon::<false>(&mut reference, &q, 12, d, 0.001, 0);
            outcomes.insert(expected.is_some());
            assert_eq!(fill_polygon(&mut fast, &q, 12, d, 0.001, true), expected);
            assert_eq!(fast.added, reference.added);
            assert_eq!(fast.journal, reference.journal);
        }
        assert_eq!(outcomes.len(), 2);
    }

    #[test]
    fn perf354_changed_neighbourhood_retries_the_same_loop() {
        let n = 12u32;
        let pos: Vec<V3> = (0..n).map(|i| {
            let a = f64::from(i) * std::f64::consts::TAU / f64::from(n);
            [a.cos(), a.sin(), 0.0]
        }).collect();
        let lp: Vec<_> = (0..n).collect();
        let bvh = Bvh::from_parts(pos.clone(), vec![[0, 1, 2]]);
        let p = CleanParams { seal_dp_max: 8, seal_seethrough: false, ..Default::default() };
        let round = |keys: &[u64], added: HashSet<u64>| {
            let mut ctx = FillCtx { pos: &pos, new_pos: vec![], keys, added, journal: vec![], outer: &HashMap::new() };
            let mut fills = Vec::new();
            seal_loop(&mut ctx, &lp, &p, &bvh, &|_| false, &[], &mut SealStats::default(), &mut vec![], &mut fills);
            fills.len()
        };
        // All diagonals already exist: only the centroid fan works. Removing
        // them next round must allow a DP fill, despite identical positions.
        let blocked: Vec<_> = (0..n).flat_map(|i| (i + 1..n).map(move |j| key(i, j))).collect();
        assert_eq!(round(&blocked, HashSet::new()), 12);
        assert_eq!(round(&[], blocked.iter().copied().collect()), 12);
        assert_eq!(round(&[], HashSet::new()), 10);
    }

    #[test]
    fn clean_is_idempotent_and_deterministic() {
        let outer = icosphere(1.0, 3);
        let inner = icosphere(0.97, 2);
        let m = merge(&outer, &inner);
        let (a, _) = clean(&m, &CleanParams::default(), &quiet);
        let (b, _) = clean(&m, &CleanParams::default(), &quiet);
        assert_eq!(a, b);
        let (c2, rep2) = clean(&a, &CleanParams::default(), &quiet);
        assert_eq!(rep2.passes[0].dropped, 0);
        assert_eq!(c2.n_faces(), a.n_faces());
    }

    #[test]
    fn loops_split_at_pinch_vertex() {
        // two triangles touching at one vertex: two loops, not one figure-eight
        let tris = vec![[0, 1, 2], [0, 3, 4]];
        let loops = trace_loops(&tris, &[true, true]);
        assert_eq!(loops.len(), 2);
        assert!(loops.iter().all(|l| l.len() == 3));
    }

    #[test]
    fn h1v_keep_closed_with_fair_without_attrs_does_not_panic() {
        // D1 regression: keep_closed=true + fill=fair WITHOUT attributes panicked when restore_closing_regions
        // put dropped faces back into `cur` without resizing/remapping `ever_fill`.
        // Component 1: closed box [-2,2]^3 with a narrow 0.02x0.02 shaft plunging to z = -1.8 (2 floor faces unlit ->
        // dropped by visibility, left open at seal_max_edges=3, restored by restore_closing_regions).
        // Component 2: open tetrahedron at x = 5..6 (3 faces -> 3 boundary edges, sealed in pass 0 -> ever_fill has true).
        let pos = vec![
            [-2.0, -2.0, -2.0], [2.0, -2.0, -2.0], [2.0, 2.0, -2.0], [-2.0, 2.0, -2.0],
            [-2.0, -2.0, 2.0], [2.0, -2.0, 2.0], [2.0, 2.0, 2.0], [-2.0, 2.0, 2.0],
            [-0.01, -0.01, 2.0], [0.01, -0.01, 2.0], [0.01, 0.01, 2.0], [-0.01, 0.01, 2.0],
            [-0.01, -0.01, -1.8], [0.01, -0.01, -1.8], [0.01, 0.01, -1.8], [-0.01, 0.01, -1.8],
            [5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0],
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            [4, 5, 9], [4, 9, 8], [5, 6, 10], [5, 10, 9], [6, 7, 11], [6, 11, 10], [7, 4, 8], [7, 8, 11],
            [8, 9, 13], [8, 13, 12], [9, 10, 14], [9, 14, 13], [10, 11, 15], [10, 15, 14], [11, 8, 12], [11, 12, 15],
            [12, 13, 14], [12, 14, 15],
            [16, 18, 17], [16, 17, 19], [17, 18, 19],
        ];
        let m = TriMesh::new(pos.clone(), tris.clone());
        let p = CleanParams {
            keep_closed: true,
            fill: "fair".into(),
            strip: false,
            strip_after_seal: false,
            repair_patches: false,
            seal_max_edges: 3,
            seal_big: false,
            ..Default::default()
        };
        let (out, rep) = clean(&m, &p, &quiet);
        let r = topology_report(&out);
        assert!(r.closed_manifold, "{r:?} {:?}", rep.keep_closed);
        assert_eq!(rep.keep_closed.as_ref().unwrap().restored_faces, 2, "{:?}", rep.keep_closed);

        // Second variant: add an open 4-face square pyramid (missing its 4-edge base > seal_max_edges=3) at x = 8..9
        // so boundary_edges_after == 4 > 0 after restore, exercising the keep_closed seal-only clean_pass too.
        let mut pos2 = pos;
        let b = pos2.len() as u32;
        pos2.extend([[8.0, 0.0, 0.0], [9.0, 0.0, 0.0], [9.0, 1.0, 0.0], [8.0, 1.0, 0.0], [8.5, 0.5, 1.0]]);
        let mut tris2 = tris;
        tris2.extend([[b, b + 1, b + 4], [b + 1, b + 2, b + 4], [b + 2, b + 3, b + 4], [b + 3, b, b + 4]]);
        let m2 = TriMesh::new(pos2, tris2);
        let (out2, rep2) = clean(&m2, &p, &quiet);
        assert_eq!(rep2.keep_closed.as_ref().unwrap().restored_faces, 2);
        assert_eq!(rep2.keep_closed.as_ref().unwrap().seal_pass_boundary_edges, Some(4));
        assert_eq!(topology_report(&out2).boundary_edges, 4);
    }

    #[test]
    fn h1v_weld_grid_huge_f32_coordinates_do_not_saturate() {
        // D3 regression: valid finite f32 coordinates around 2e20 overflowed `(x / w).round() as i64` to i64::MAX,
        // collapsing the entire mesh into 1 vertex and 0 faces.
        let cup = h1_cup(0.6);
        let big = TriMesh::new(
            cup.positions
                .iter()
                .map(|p| [p[0] * 1e20 + 2e20, p[1] * 1e20 - 3e20, p[2] * 1e20 + 5e20])
                .collect(),
            cup.triangles.clone(),
        );
        let (pos, tris) = weld_grid(&big, 1e-6);
        assert_eq!(pos.len(), cup.n_verts(), "huge coordinates must not saturate to one i64 grid cell");
        assert_eq!(tris.len(), cup.n_faces());
        let (out, rep) = clean(&big, &CleanParams { fill: "fair".into(), ..Default::default() }, &quiet);
        assert!(out.n_faces() >= cup.n_faces(), "expected non-collapsed output, got {} faces: {rep:?}", out.n_faces());
        let r = topology_report(&out);
        assert_eq!(r.nonmanifold_edges + r.inconsistent_edges + r.degenerate_faces, 0, "{r:?}");
    }

    #[test]
    fn h1v_multi_pass_refines_once_after_passes_not_inside_each_pass() {
        // Pins H1's post-pass invariant: on a multi-pass input (an open torus hole plus an inner shell dropped in pass 0
        // so pass 1 actually runs), refinement/fairing runs ONCE after the passes, never inside each pass (where pass 1
        // would receive refined fill faces and re-drop occluded inner-torus fill faces).
        let (nu, nv, r_maj, r_min) = (48usize, 24usize, 1.0f64, 0.35f64);
        let mut pos = Vec::new();
        for i in 0..nu {
            let u = std::f64::consts::TAU * i as f64 / nu as f64;
            for j in 0..nv {
                let v = std::f64::consts::TAU * j as f64 / nv as f64;
                let rc = r_maj + r_min * v.cos();
                pos.push([rc * u.cos(), rc * u.sin(), r_min * v.sin()]);
            }
        }
        let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
        let mut tris = Vec::new();
        for i in 0..nu {
            for j in 0..nv {
                // Cut an inner-equator hole (v near pi, i in 0..10) facing the opposite inner wall of the torus
                if i < 10 && (10..14).contains(&j) {
                    continue;
                }
                let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        let mut m = TriMesh::new(pos, tris);
        // Add a hidden inner sphere inside the torus tube at (r_maj, 0, 0) so pass 0 drops > 0 faces and pass 1 runs!
        let mut inner = icosphere(0.15, 2);
        for p in &mut inner.positions {
            p[0] += r_maj;
        }
        m = merge(&m, &inner);
        let (out_min, rep_min) = clean(&m, &CleanParams { fill: "minimal".into(), ..Default::default() }, &quiet);
        let (out_fair, rep_fair) = clean(&m, &CleanParams { fill: "fair".into(), ..Default::default() }, &quiet);
        assert!(rep_min.passes.len() >= 2, "multi-pass premise: {:?}", rep_min.passes.len());
        assert_eq!(rep_fair.passes.len(), rep_min.passes.len());
        assert_eq!(rep_fair.passes[1].tris_in, rep_min.passes[1].tris_in, "pass 1 must not see pre-refined fill faces");
        assert!(topology_report(&out_min).closed_manifold);
        assert!(topology_report(&out_fair).closed_manifold);
        assert!(out_fair.n_faces() > out_min.n_faces() + 20);
    }

    // FYM-STR2 (AUD2 survivor C2, clean.rs `closed_component_faces`): a closed, consistently oriented component of
    // exactly zero signed volume (a double-sided card: one triangle and its reverse) is NOT a closed component; the
    // same card lifted into a tetrahedron (positive volume) is.
    #[test]
    fn str2_closed_component_faces_rejects_a_zero_volume_closed_component() {
        let card_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let card: Vec<[u32; 3]> = vec![[0, 1, 2], [0, 2, 1]];
        let degen = vec![false; card.len()];
        let et = EdgeTable::build_masked(&card, |f| !degen[f]);
        assert_eq!(closed_component_faces(&card_pos, &card, &et, &degen), vec![false, false], "zero volume: not closed");
        // control: an outward tetrahedron (positive volume) is a closed component
        let tet_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let tet: Vec<[u32; 3]> = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        let degen = vec![false; tet.len()];
        let et = EdgeTable::build_masked(&tet, |f| !degen[f]);
        assert_eq!(closed_component_faces(&tet_pos, &tet, &et, &degen), vec![true; 4], "outward tetrahedron");
    }

    // FYM-STR2 (AUD2 survivor C5, clean.rs `fill_fan`): the fan fallback accepts a cap whose faces lie within its cone
    // around the loop normal (cos > min_cos) and refuses one facing away. No other test reaches fill_fan (FYM-AOA2 s5).
    #[test]
    fn str2_fill_fan_accepts_within_its_cone_and_refuses_an_inside_out_cap() {
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let outer = HashMap::new();
        let keys: Vec<u64> = Vec::new();
        let ctx = || FillCtx { pos: &pos, new_pos: Vec::new(), keys: &keys, added: HashSet::new(), journal: Vec::new(), outer: &outer };
        let ccw = [0u32, 1, 2, 3];
        let up = [0.0, 0.0, 1.0];
        // stage 3 (free fan, min_cos = -2.0): every non-degenerate fan is accepted, here a CCW square seen from +z
        let mut c = ctx();
        let r = fill_fan(&mut c, &ccw, up, -2.0).expect("free fan of a square");
        assert_eq!(r.len(), 4);
        assert_eq!(c.new_pos, vec![[0.5, 0.5, 0.0]], "one centroid vertex");
        for t in &r {
            let n = tri_normal_raw(c.p(t[0]), c.p(t[1]), c.p(t[2]));
            assert!(dot(n, up) > 0.0, "fan face {t:?} faces the loop normal");
        }
        // stage 1 (min_cos = -0.2): a loop normal tilted to cos = 0.1 against the fan faces is inside the cone
        let tilted = [(1.0f64 - 0.01).sqrt(), 0.0, 0.1];
        assert!(fill_fan(&mut ctx(), &ccw, tilted, -0.2).is_some(), "cos 0.1 > -0.2: accepted");
        // ... and the same loop wound the other way (an inside-out cap against +z) is refused at stage 1
        let cw = [3u32, 2, 1, 0];
        let mut c = ctx();
        assert!(fill_fan(&mut c, &cw, up, -0.2).is_none(), "inside-out cap refused");
        assert!(c.new_pos.is_empty() && c.journal.is_empty(), "a refused fan adds nothing");
    }
}
