//! Upper and lower bounds on counts, budgets and parameter structs (moved from `fymesher-cli` per FYM-L1b-3 N1 so
//! direct module and driver calls enforce the exact same limits and wording as the CLI before allocating or looping).

#![warn(missing_docs)]

use crate::{Error, Result, TriMesh};

/// FYM-IO1: most entries one PLY element may declare (2^31: vertex indices stay within i32, as for glTF). Every
/// count is also checked against the bytes left in the file before anything is allocated.
pub const PLY_MAX_ELEMENTS: u64 = 1 << 31;
/// `dist` / `mirror-asym --samples`: each sample costs ~59 bytes at peak (5e7 is ~3 GB).
pub const MAX_SAMPLES: u64 = 50_000_000;
/// `bench-score --samples` (per surface and direction): ~150 bytes per sample at peak (both directions: per-sample
/// records and the sorted copies of the quantiles), ~220 with `--design` (four directions). Measured with a 1,280-face
/// reference and a 3,000-face candidate: 1e7 samples 1.57 GB / 6.4 s, with `--design` 2.20 GB / 15.1 s.
pub const MAX_SCORE_SAMPLES: u64 = 10_000_000;
/// `quad --budgets` / bench `props[].budgets`: LODs per run; each one is a full LOD extraction.
pub const MAX_LODS: usize = 16;
/// `close.min_close` / `close.max_close` (closing radius in voxel cells, defaults 1 / 3).
pub const MAX_CLOSE_R: u64 = 16;
/// `seal_dp_max` (clean): loops up to this many edges go through the O(n^3) Liepa DP in one piece (default 160).
pub const MAX_SEAL_DP: u64 = 512;
/// FYM-FIX294 `seal_zip` (clean): the longest loop the minimum-area fill takes (O(n^3) time, about 52 MB of tables
/// per loop at the cap; loops are filled in parallel).
pub const MAX_SEAL_ZIP: usize = 2000;
/// FYM-H1 `fill: refine | fair` (clean seal): vertices the Liepa refinement may add to ONE hole patch.
pub const MAX_FILL_NEW_VERTS_PER_HOLE: usize = 200_000;
/// FYM-H1: vertices the refinement may add over one clean pass (all holes; ~100 B each at peak).
pub const MAX_FILL_NEW_VERTS: usize = 5_000_000;
/// `refit.rounds` (the Hoppe refit of the quad pipeline, default 6).
pub const MAX_REFIT_ROUNDS: u64 = 300;
/// Entries of a list inside JSON params (`scale_ladder`, `walk_guards`, `layout_scales`) or CLI `--set` overrides.
pub const MAX_LIST: usize = 64;
/// Iteration and round counts (`remesh --iterations / --budget-iterations`, `field --thin-bands`).
pub const MAX_ITERATIONS: u64 = 1000;
/// `--params` / `--feature-params` `rings` of the voting detector (cost ~rings^3 per edge; default 2).
pub const MAX_RINGS: usize = 32;
/// Output face budget (`remesh --target-faces / --target-edge / --target-rel`, `quad --budgets`).
pub const MAX_FACES: usize = 10_000_000;
/// Smallest `guide-check --s0` relative to the surface bounding-box diagonal.
pub const S0_MIN_REL: f64 = 1e-4;
/// Largest `guide-check --s0` relative to the surface bounding-box diagonal.
pub const S0_MAX_REL: f64 = 1e6;
/// Maximum allowed `min_angle_deg` guard for guarded isotropic remeshing (equilateral triangle = 60°).
pub const MAX_REMESH_MIN_ANGLE_DEG: f64 = 60.0;
/// Maximum number of largest components protected from culling (`keep_largest`).
pub const MAX_KEEP_LARGEST: u64 = 1024;
/// Maximum per-component triangle floor (`min_component_tris`).
pub const MAX_MIN_COMPONENT_TRIS: u64 = 10_000;

/// Validate the guarded isotropic remesh scalar parameters (`smoothing`, `max_normal_turn_deg`, `min_angle_deg`).
pub fn check_remesh_guarded_params(
    prefix: &str,
    smoothing: Option<f64>,
    max_normal_turn_deg: Option<f64>,
    min_angle_deg: f64,
) -> Result<()> {
    if let Some(w) = smoothing {
        if !(w.is_finite() && (0.0..=1.0).contains(&w)) {
            return Err(Error::Invalid(format!(
                "{prefix}smoothing must be a finite number in 0..=1, got '{w}'"
            )));
        }
    }
    if let Some(a) = max_normal_turn_deg {
        if !(a.is_finite() && (0.0..=180.0).contains(&a)) {
            return Err(Error::Invalid(format!(
                "{prefix}max_normal_turn_deg must be a finite number in 0..=180, got '{a}'"
            )));
        }
    }
    if !(min_angle_deg.is_finite() && (0.0..=MAX_REMESH_MIN_ANGLE_DEG).contains(&min_angle_deg)) {
        return Err(Error::Invalid(format!(
            "{prefix}min_angle_deg must be a finite number in 0..={MAX_REMESH_MIN_ANGLE_DEG}, got '{min_angle_deg}'"
        )));
    }
    Ok(())
}

/// The face budget bound for an input of `n_in` faces: `max(1e7, n_in)`.
pub fn max_faces(n_in: usize) -> usize {
    MAX_FACES.max(n_in)
}

/// Check a face budget (`--target-faces`, `--budgets`) against the input's face count.
pub fn check_faces(flag: &str, n: usize, n_in: usize) -> Result<()> {
    let hi = max_faces(n_in);
    if n > hi {
        return Err(Error::Invalid(format!(
            "{flag} {n} is above the maximum {hi} faces (max(1e7, the input's {n_in} faces); a bigger output needs more than ~4 GB)"
        )));
    }
    Ok(())
}

/// The shortest target edge (mesh units) for an input of `n_in` faces and surface `area`: the edge length that gives
/// `max_faces(n_in)` equilateral triangles (`remesh::edge_for_faces`).
pub fn min_edge(area: f64, n_in: usize) -> f64 {
    crate::remesh::edge_for_faces(area, max_faces(n_in))
}

/// A positive minimum shown with 3 significant digits, rounded up (so the value shown is itself accepted): `1.24e-4`.
pub fn up3(x: f64) -> String {
    if !(x.is_finite() && x > 0.0) {
        return format!("{x}");
    }
    let e = x.log10().floor() as i32;
    let m = (x / 10f64.powi(e) * 100.0).ceil() / 100.0;
    let (m, e) = if m >= 10.0 { (m / 10.0, e + 1) } else { (m, e) };
    format!("{m:.2}e{e}")
}

/// The shorter of `{x}` and `{x:e}` (`1e300`, not 301 digits; `0.02`, not `2e-2`).
pub fn short_f64(x: f64) -> String {
    let (d, e) = (format!("{x}"), format!("{x:e}"));
    if e.len() < d.len() {
        e
    } else {
        d
    }
}

/// Check `guide-check` `s0` against `[1e-4 * diag, 1e6 * diag]`.
pub fn check_s0(flag: &str, s0: f64, diag: f64) -> Result<()> {
    if !(s0.is_finite() && s0 > 0.0) {
        return Err(Error::Invalid(format!("{flag} must be a finite number > 0, got '{s0}'")));
    }
    if !(S0_MIN_REL * diag..=S0_MAX_REL * diag).contains(&s0) {
        let (v, lo, hi) = (short_f64(s0), short_f64(S0_MIN_REL * diag), short_f64(S0_MAX_REL * diag));
        return Err(Error::Invalid(format!(
            "{flag} {v} is outside {lo}..={hi} (1e-4 x .. 1e6 x the surface's bounding-box diagonal)"
        )));
    }
    Ok(())
}

/// Remesh face budget: `--target-faces`, or the faces a `--target-edge` / `--target-rel` asks for on the input's
/// area, at most `max_faces(input faces)`. Checked on the loaded input, before any remesh allocation.
pub fn check_remesh_size(
    m: &TriMesh,
    target_faces: Option<usize>,
    target_edge: Option<f64>,
    target_rel: Option<f64>,
    rel_is_default: bool,
) -> Result<()> {
    let n_in = m.n_faces();
    if let Some(t) = target_faces {
        if t == 0 {
            return Err(Error::Invalid("--target-faces must be a positive integer (>= 1), got '0'".into()));
        }
        check_faces("--target-faces", t, n_in)?;
    }
    if let Some(l) = target_edge {
        if !(l.is_finite() && l > 0.0) {
            return Err(Error::Invalid(format!("target_edge must be > 0, got {l}")));
        }
    }
    if let Some(r) = target_rel {
        if !(r.is_finite() && r > 0.0) {
            return Err(Error::Invalid(format!("target_rel must be > 0, got {r}")));
        }
    }
    let (lmin, diag) = (min_edge(m.area(), n_in), m.bbox_diag());
    let why = format!(
        "the edge that gives max(1e7, the input's {n_in} faces) = {} faces; a shorter one needs more than ~4 GB",
        max_faces(n_in)
    );
    if let Some(l) = target_edge.filter(|&l| l < lmin) {
        return Err(Error::Invalid(format!("--target-edge {} is below the minimum {} ({why})", short_f64(l), up3(lmin))));
    }
    if let Some(r) = target_rel.filter(|&r| r * diag < lmin) {
        let name = if rel_is_default { "the default --target-rel" } else { "--target-rel" };
        return Err(Error::Invalid(format!(
            "{name} {} is below the minimum {} x the bounding-box diagonal ({why}){}",
            short_f64(r),
            up3(lmin / diag),
            if rel_is_default { "; pass --target-edge, --target-rel or --target-faces" } else { "" }
        )));
    }
    Ok(())
}

/// Count fields inside JSON params (`--params`, `--work`, `--rb-params`, `--feature-params`, the bench spec, module
/// params): leaf key -> `(maximum, why)`. A dotted key (`refit.rounds`) matches the end of the path and wins.
pub const PARAM_BOUNDS: &[(&str, u64, &str)] = &[
    ("k1", 4096, "rays per face; the default is 8"),
    ("k2", 4096, "rays per face; the default is 56"),
    ("k3", 4096, "rays per face; the default is 192"),
    ("seal_big_dirs", 4096, "projection directions per loop, like --dirs"),
    ("seal_dp_max", MAX_SEAL_DP, "the fill DP is O(n^3) time, n^2 cells for a loop of n edges; the default is 160"),
    ("min_close", MAX_CLOSE_R, "the closing radius in voxel cells; the default is 1"),
    ("max_close", MAX_CLOSE_R, "the voxel grid is padded by max_close + 3 cells per side; the default is 3"),
    ("max_cells_axis", 640, "the handle-closing voxel grid has axis^3 cells (320 = 33 M cells, 640 = 262 M)"),
    ("k3_rounds", MAX_ITERATIONS, "each round is a pass over the mesh"),
    ("partner_rounds", MAX_ITERATIONS, "each round is a pass over the mesh"),
    ("passes", MAX_ITERATIONS, "each pass is a full clean pass"),
    ("eig_iters", MAX_ITERATIONS, "each step is a sparse solve"),
    ("curv_smooth", MAX_ITERATIONS, "each pass is a smoothing pass over the mesh"),
    ("proxy_smooth", MAX_ITERATIONS, "each pass is a smoothing pass over the mesh"),
    ("thin_chains", MAX_ITERATIONS, "each round is a band-thinning pass"),
    ("thin_rounds", MAX_ITERATIONS, "each round is a band-thinning pass"),
    ("iters", MAX_ITERATIONS, "each iteration is a fairing pass"),
    ("rounds", MAX_ITERATIONS, "each round is a full pass"),
    ("refit.rounds", MAX_REFIT_ROUNDS, "each round is a full Hoppe refit (1000 rounds took 275 s on a 20k-face mesh); the default is 6"),
    ("min_escapes", 1, "a face is seen from a side when at least min_escapes rays escape; only 0 and 1 are implemented, the default is 1"),
    ("iters_coarse", MAX_ITERATIONS, "each iteration is a solver pass"),
    ("iters_fine", MAX_ITERATIONS, "each iteration is a solver pass"),
    ("orient_smooth", MAX_ITERATIONS, "each pass is a smoothing pass"),
    ("flow_rounds", MAX_ITERATIONS, "each round is a flow pass"),
    ("collapse_passes", MAX_ITERATIONS, "each pass is a pass over the mesh"),
    ("flip_fix_rounds", MAX_ITERATIONS, "each round is a pass over the mesh"),
    ("untangle_iters", MAX_ITERATIONS, "each iteration is a pass over the mesh"),
    ("untangle_high_iters", MAX_ITERATIONS, "each iteration is a pass over the mesh"),
    ("project_rounds", MAX_ITERATIONS, "each round is a pass over the mesh"),
    ("taubin_iters", MAX_ITERATIONS, "each iteration is a smoothing pass"),
    ("relax_steps", MAX_ITERATIONS, "each step is a Laplacian pass"),
    ("relax_iters", MAX_ITERATIONS, "each iteration is a relaxation pass"),
    ("smooth_iters", MAX_ITERATIONS, "each iteration is a smoothing pass"),
    ("normal_smooth", MAX_ITERATIONS, "each pass is a smoothing pass"),
    ("repair_rounds", MAX_ITERATIONS, "each round is a repair pass"),
    ("rings", MAX_RINGS as u64, "every edge walks that many vertex rings; the default is 2"),
    ("tangent_hops", MAX_ITERATIONS, "each hop is one step along a feature chain"),
    ("cluster_hops", MAX_ITERATIONS, "each hop is one step along a feature chain"),
    ("ring0", MAX_ITERATIONS, "rings around a defect"),
    ("ring_max", MAX_ITERATIONS, "rings around a defect"),
    ("cap_ring_max", MAX_ITERATIONS, "rings around a cap"),
    ("relax_rings", MAX_ITERATIONS, "rings around the moved vertices"),
    ("spread_rings", MAX_ITERATIONS, "rings of the sizing spread"),
    ("zone_rings", MAX_ITERATIONS, "rings of the crevice zone"),
    ("symmetry_asym_samples", MAX_SAMPLES, "like --samples: ~59 bytes per sample"),
    ("samples", MAX_SAMPLES, "like --samples: ~59 bytes per sample"),
    ("guard_samples", MAX_SAMPLES, "like --samples: ~59 bytes per sample"),
    ("dist_samples", MAX_SAMPLES, "like --samples: ~59 bytes per sample"),
    ("keep_largest", MAX_KEEP_LARGEST, "largest components protected from culling; the default is 1"),
    ("min_component_tris", MAX_MIN_COMPONENT_TRIS, "minimum triangle floor per surviving component; the default is 6"),
    ("max_cap_steps", 64, "capacity escalation steps in the flow integer solver; the default is 16"),
    ("max_subdiv_steps", 64, "subdivision multiplier in flow edge-diff splitting; the default is 12"),
    ("flip_fix_iters", MAX_ITERATIONS, "each iteration is a discrete flip-elimination pass; the default is 20"),
    ("max_hole_edges", 64, "hole DP quadrangulation is O(n^4); the default is 16 (flow::DEFAULT_MAX_HOLE_EDGES)"),
    ("valence_iters", MAX_ITERATIONS, "each iteration is a valence cleanup pass; the default is 16"),
];

/// Count fields that need no bound, with the reason (the audit table of `docs/API.md`).
pub const UNBOUNDED: &[(&str, &str)] = &[
    ("seed", "a seed value, nothing is allocated from it"),
    ("strip_max_tris", "a face-count threshold, never allocates"),
    ("patch_max_faces", "a face-count threshold, never allocates"),
    ("seal_max_edges", "a loop-size threshold: bigger loops are skipped here or go through the DP, which seal_dp_max bounds"),
    ("seal_big_max_edges", "a loop-size threshold, bigger loops are skipped"),
    ("confetti_faces", "a face-count threshold, never allocates"),
    ("refill_max", "a loop-size cap, bigger loops are skipped"),
    ("max_loop_corners", "a threshold"),
    ("min_faces", "a threshold"),
    ("min_loop", "a threshold"),
    ("chi_trigger", "a threshold"),
    ("coarsest", "a level index, capped by the levels that exist"),
    ("flow_max_pops", "a cap on a work queue, never allocates up front"),
    ("predecimate", "a face target of a QEM: above the input's faces it is a no-op"),
    ("work_faces_min", "a face target of a QEM: above the input's faces it is a no-op"),
    ("target_faces", "a face target of a QEM: above the input's faces it is a no-op"),
    ("thin_min_edges", "a chain-length threshold"),
    ("min_chain_edges", "a chain-length threshold"),
    ("walk_len_dominant", "a cap on a path walk, bounded by the mesh"),
];

/// Lower bounds of count fields inside JSON params: a smaller value is a divide by zero or an index out of bounds.
pub const PARAM_MINS: &[(&str, u64, &str)] = &[
    ("k1", 1, "k1 rays per face are cast; 0 divides by zero; the default is 8"),
    ("close.max_cells_axis", 1, "the handle-closing voxel grid needs at least 1 cell per axis (1 works, 0 indexes out of bounds); the default is 320"),
    ("keep_largest", 1, "at least 1 component must be protected from culling; the default is 1"),
    ("min_component_tris", 1, "a surviving component needs at least 1 triangle; the default is 6"),
    ("max_cap_steps", 1, "at least 1 capacity escalation step is needed in the flow integer solver; the default is 16"),
];

/// Lists inside JSON params that must not be empty.
pub const PARAM_NONEMPTY_LISTS: &[&str] = &["scale_ladder"];

/// Lists of lattice spacing factors: each entry needs `MIN_FACTOR <= abs(entry) <= MAX_FACTOR`.
pub const PARAM_FACTOR_LISTS: &[&str] = &["scale_ladder"];
/// Smallest allowed absolute lattice spacing factor.
pub const MIN_FACTOR: f64 = 1e-6;
/// Largest allowed absolute lattice spacing factor.
pub const MAX_FACTOR: f64 = 1e6;

/// Lists inside JSON params: each entry is a full pass, at most `MAX_LIST`.
pub const PARAM_LISTS: &[&str] = &["scale_ladder", "walk_guards", "layout_scales"];

fn find<'a, T>(table: &'a [(&'static str, u64, T)], path: &str) -> Option<&'a (&'static str, u64, T)> {
    table
        .iter()
        .filter(|(k, _, _)| path == *k || path.strip_suffix(k).is_some_and(|p| p.ends_with('.')))
        .max_by_key(|(k, _, _)| k.len())
}

fn walk_params(flag: &str, path: &str, v: &serde_json::Value) -> Result<()> {
    use serde_json::Value;
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                walk_params(flag, &if path.is_empty() { k.clone() } else { format!("{path}.{k}") }, x)?;
            }
        }
        Value::Array(a) => {
            let key = path.rsplit('.').next().unwrap_or(path);
            if PARAM_NONEMPTY_LISTS.contains(&key) && a.is_empty() {
                return Err(Error::Invalid(format!("{flag}: {path} is empty, it needs at least 1 entry")));
            }
            if PARAM_FACTOR_LISTS.contains(&key) {
                if let Some(x) = a.iter().find(|x| !x.as_f64().is_some_and(|f| (MIN_FACTOR..=MAX_FACTOR).contains(&f.abs()))) {
                    return Err(Error::Invalid(format!(
                        "{flag}: {path} has the entry {x}, each entry needs {MIN_FACTOR:e} <= abs(entry) <= {MAX_FACTOR:e} (a lattice spacing factor)"
                    )));
                }
            }
            if PARAM_LISTS.contains(&key) && a.len() > MAX_LIST {
                return Err(Error::Invalid(format!(
                    "{flag}: {path} has {} entries, at most {MAX_LIST} (each entry is a full pass)",
                    a.len()
                )));
            }
        }
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if let Some((_, max, why)) = find(PARAM_BOUNDS, path) {
                    if u > *max {
                        return Err(Error::Invalid(format!("{flag}: {path} {u} is above the maximum {max} ({why})")));
                    }
                }
                if let Some((_, min, why)) = find(PARAM_MINS, path) {
                    if u < *min {
                        return Err(Error::Invalid(format!("{flag}: {path} {u} is below the minimum {min} ({why})")));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Bound every count / list inside a JSON params value.
pub fn check_params_value(flag: &str, v: &serde_json::Value) -> Result<()> {
    walk_params(flag, "", v)
}

/// Bound every count inside a parsed params struct (checked after JSON parse, before anything runs): a one-line
/// error naming `flag` and the field.
pub fn check_params<T: serde::Serialize>(flag: &str, p: &T) -> Result<()> {
    let v = serde_json::to_value(p).map_err(|e| Error::Invalid(format!("{flag}: {e}")))?;
    walk_params(flag, "", &v)
}

/// Reject any object key in `given` that does not exist in `schema_default` (recursive on nested objects whose
/// schema default is also an object). Used by module wrappers around pre-existing `#[serde(default)]` structs so
/// modules obey the `deny_unknown_fields` contract without changing legacy CLI `--params` deserialisation.
pub fn reject_unknown_fields(id: &str, given: &serde_json::Value, schema_default: &serde_json::Value) -> Result<()> {
    fn rec(id: &str, path: &str, given: &serde_json::Value, def: &serde_json::Value) -> Result<()> {
        if let (serde_json::Value::Object(gm), serde_json::Value::Object(dm)) = (given, def) {
            for (k, gv) in gm {
                let Some(dv) = dm.get(k) else {
                    let full = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                    return Err(Error::Invalid(format!("{id}: params: unknown field `{full}`")));
                };
                if dv.is_object() {
                    let sub = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                    rec(id, &sub, gv, dv)?;
                }
            }
        }
        Ok(())
    }
    rec(id, "", given, schema_default)
}
