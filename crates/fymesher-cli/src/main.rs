//! `fymesher` CLI. Every command prints one JSON object on stdout (machine-readable for the MCP server,
//! the Blender add-on and the bench); human notes go to stderr.

/// FYM-F1 (review LA3-1): stderr lines never panic. std's `eprintln!` panics when stderr is closed (`2>&1 | head`
/// after the reader exits: EPIPE, SIGPIPE being ignored), which turned a healthy run into exit 101; this crate-wide
/// shadow (textual `macro_rules!` scope covers every module declared below) writes the same line under the stderr
/// lock and drops a write error, so the run keeps its real exit code (the line is lost, as on a closed stdout).
macro_rules! eprintln {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

mod bake_cmd;
mod bench;
mod budget;
mod bench_score;
mod bounds;
mod diagnose_cmd;
mod pool;
mod progress_cli;
mod router_cmd;
mod uv_cmd;
mod voxel_cmd;

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use fymesher_core::asset::Weld;
use fymesher_core::registry::Writable;
use fymesher_core::{drivers, metrics, Guides, Registry};
use serde_json::json;
use std::path::PathBuf;

const CLI_STALL_RECOVERY_STR: &str =
    if fymesher_core::drivers::decimate::CLI_STALL_RECOVERY { "on" } else { "off" };
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "fymesher", version,
    about = "fymesher: feature-preserving remeshing (isotropic triangles, quad-dominant) for AI-generated meshes.",
    long_about = "fymesher: feature-preserving remeshing (isotropic triangles, quad-dominant) for AI-generated meshes.\n\n\
Inputs: .obj, .glb, .gltf, .ply. Every command prints one JSON object on stdout; human notes and errors go to stderr \
(errors exit with code 2; exit 3 = watertight rule or orientation check failed, output written; exit 4 = budget missed, \
output written; 3 wins over 4).",
    after_help = "Example:\n  fymesher info model.glb\n  fymesher remesh model.glb -o out.obj --target-faces 5000")]
struct Cli {
    /// Progress events (JSON lines, docs/API.md "FYM-P1") to T = stderr | fd:N | append:PATH | PATH; also env FYMESHER_PROGRESS
    #[arg(long, global = true, value_name = "T")]
    progress: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Topology report + quality metrics of a mesh.
    #[command(after_help = "Example:\n  fymesher info model.glb --weld 1e-6")]
    Info {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Weld vertices closer than this (mesh units) before analysis; glTF splits vertices at UV seams. <=0: exact duplicates only.
        #[arg(long, default_value_t = 0.0, value_parser = finite(), allow_hyphen_values = true)]
        weld: f64,
    },
    /// Read-only defect report: components (all, classified), non-manifold edges (faces per edge, clusters), boundary loops, duplicate / degenerate faces, T-junctions, orientation, double walls, self-intersections (opt-in), attributes and a verdict with the cleanup commands that address each finding
    #[command(after_help = "Exit 0 with findings, 2 when the input cannot be read. The input is never written.\n\n\
Example:\n  fymesher diagnose scan.glb --json report.json --mark defects.glb\n  fymesher diagnose scan.glb --self-intersections --visibility")]
    Diagnose(diagnose_cmd::DiagnoseArgs),
    /// Sharp-feature detection summary.
    #[command(after_help = "Example:\n  fymesher features model.obj --mode voting --dump features.json")]
    Features {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Dihedral angle threshold in degrees (dihedral mode).
        #[arg(long, default_value_t = 35.0, value_parser = angle(), allow_hyphen_values = true)]
        angle: f64,
        /// <0: load raw (no weld); 0: exact duplicates; >0: tolerance
        #[arg(long, default_value_t = 0.0, value_parser = finite(), allow_hyphen_values = true)]
        weld: f64,
        /// dihedral (M0) | voting (M1/M2 detector)
        #[arg(long, default_value = "dihedral")]
        mode: String,
        /// VotingParams as JSON (voting mode), e.g. '{"rings":2,"angle_hi":40}'
        #[arg(long)]
        params: Option<String>,
        /// Write the feature edges (sorted vertex pairs) as JSON here.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Guide file (feature strokes added in voting mode), docs/API.md §guides.
        #[arg(long)]
        guides: Option<PathBuf>,
        /// Also report feature_length_per_sqrt_area (feature length / sqrt(area)), which does not depend on tessellation.
        #[arg(long)]
        length_per_area: bool,
    },
    /// S4 cross-field (M2): [pre-decimate] -> features -> 4-RoSy field solve; writes <out>/field_report.json,
    /// <out>/features.json, <out>/field_dirs.f32 (per face x,y,z of one cross direction), <out>/singularities.json
    /// and, when pre-decimated, <out>/work.glb.
    #[command(after_help = "Example:\n  fymesher field model.obj --out field_out --predecimate 20000")]
    Field {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Output directory (created if missing; holds field_report.json, features.json, field_dirs.f32, singularities.json and work.glb).
        #[arg(short, long)]
        out: PathBuf,
        /// Crease-aware QEM pre-decimation target face count before feature detection and field solve (0 = off).
        #[arg(long)]
        predecimate: Option<usize>,
        /// <0: load raw (no weld, e.g. a pinch-split working copy); 0: exact duplicates; >0: tolerance
        #[arg(long, default_value_t = 0.0, value_parser = finite(), allow_hyphen_values = true)]
        weld: f64,
        /// Feature detector: voting (M1/M2 multi-ring detector) | dihedral (M0).
        #[arg(long, default_value = "voting")]
        features: String,
        /// Dihedral angle threshold in degrees (dihedral feature detector / pre-decimation creases).
        #[arg(long, default_value_t = 35.0, value_parser = angle(), allow_hyphen_values = true)]
        feature_angle: f64,
        /// VotingParams as JSON (voting feature detector), e.g. '{"rings":2,"angle_hi":40}'.
        #[arg(long)]
        feature_params: Option<String>,
        /// FieldParams as JSON
        #[arg(long)]
        params: Option<String>,
        /// Guide file (strokes / loops / poles / symmetry / density), docs/API.md §guides.
        #[arg(long)]
        guides: Option<PathBuf>,
        /// rework-1: thin the feature bands (features::thin_bands: dense junctions resolved into chains) before the
        /// solve. 0 = off; N = rounds (at most 1000).
        #[arg(long, default_value_t = 8, value_parser = bounds::count(0, bounds::MAX_ITERATIONS, "each round is a pass over the mesh"), allow_hyphen_values = true)]
        thin_bands: usize,
        /// After thinning, feature components with fewer edges than this are dropped.
        #[arg(long, default_value_t = 3)]
        thin_min_edges: usize,
        /// rework-1: chain-level parallel suppression radius in mean edge lengths (features::suppress_parallel_chains;
        /// 0 = off), applied after thinning.
        #[arg(long, default_value_t = 0.0, value_parser = finite(), allow_hyphen_values = true)]
        parallel_nms: f64,
        /// Accept a work.glb (--predecimate) that breaks the WATERTIGHT RULE (closed input, open output): exit 0 instead
        /// of 3 (the `watertight_check` fields still say so).
        #[arg(long)]
        allow_open: bool,
    },
    /// S1b working copy: pinch-vertex split + crease-aware QEM decimation to N faces.
    #[command(after_help = "Example:\n  fymesher decimate model.obj -o work.glb --target-faces 20000")]
    Decimate {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Output mesh (.obj / .glb).
        #[arg(short, long)]
        output: PathBuf,
        /// Target output face count (>= 1).
        #[arg(long, value_parser = pos_usize, allow_hyphen_values = true)]
        target_faces: usize,
        /// Dihedral crease angle threshold in degrees (FYM-DC1 default 60; before: 35).
        #[arg(long, default_value_t = fymesher_core::drivers::decimate::CLI_CREASE_DEG, value_parser = angle(), allow_hyphen_values = true)]
        crease_deg: f64,
        /// Crease / boundary constraint-plane weight (QEM; FYM-DC1 default 0.5; before: 100).
        #[arg(long, default_value_t = fymesher_core::drivers::decimate::CLI_CREASE_WEIGHT, value_parser = finite(), allow_hyphen_values = true)]
        crease_weight: f64,
        /// Refuse a collapse that turns a face normal by more than this many degrees (FYM-DC1 default 90; before: 60).
        #[arg(long, default_value_t = fymesher_core::drivers::decimate::CLI_MAX_NORMAL_TURN_DEG, value_parser = angle(), allow_hyphen_values = true)]
        max_normal_turn_deg: f64,
        /// When strict QEM stalls above the budget: staged stall recovery (relaxed placements, then topology-simplifying
        /// contractions; a closed mesh stays closed). on (FYM-DC1 default) | off (before DC1: stop above the budget).
        /// The pre-DC1 output: --crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off.
        #[arg(long, default_value = CLI_STALL_RECOVERY_STR, value_parser = ["on", "off"])]
        stall_recovery: String,
        /// Reject late collapses (at most 40000 faces) that increase sampled visible back faces. May miss the budget; not a guarantee against folds.
        #[arg(long, conflicts_with_all = ["work", "keep_components"])]
        guard_folds: bool,
        /// FYM-DC3 (opt-in, default off): no collapse deletes a closed part (vertex-connected component) of the input,
        /// opens it or loses its volume sign (outward-wound stays outward, inward-wound stays inward; nesting is not
        /// checked: a cavity part may end up outside its solid); when the budget needs that, the output stops above it
        /// (a missed budget: exit 4 outside the BH1 tolerance band, exit 0 inside it; an open output's exit 3 first)
        /// and the JSON `keep_components` says so (`target_met`). Fail closed
        /// (FYM-DC3f): a flat closed part, or an output that would still lose / open / flip a part (e.g. at a GLB's f32
        /// precision), is refused with nothing written (exit 2).
        /// Plain QEM with --stall-recovery on only (refused with --work / --weights / --controls / --prepass).
        #[arg(long)]
        keep_components: bool,
        /// rework-1 S1b working copy: WorkParams as JSON (creases dihedral|chains|none, fair, fair_params, ...);
        /// when given, `decimate::working_copy` runs (QEM with the chosen creases + defect fairing) instead of plain QEM.
        #[arg(long, conflicts_with = "weights")]
        work: Option<String>,
        /// External per-face weights / locked vertices / crease edges JSON file
        /// (`{"face_weights":[...], "locked":[...], "crease_edges":[[u,v], ...]}`; vertex ids use input file vertex
        /// order: OBJ 0-based `v` order, glTF/GLB concatenated `POSITION` accessor order; <= 64 MiB; conflicts with --work).
        #[arg(long, conflicts_with = "work")]
        weights: Option<PathBuf>,
        /// FYM-X2 native collapse controls JSON file (`{"version":1, "locked_vertices":[...], "edge_cost":[[a,b,mult|"inf"],...],
        /// "protected_curves":[{"vertices":[...],"closed":bool,"corners":[...]}], "curve_tol":x}`; vertex ids use input
        /// file vertex order: OBJ 0-based `v` order, glTF/GLB concatenated `POSITION` accessor order; <= 64 MiB; no pinch
        /// split; conflicts with --work; see docs/API.md).
        #[arg(long, conflicts_with = "work")]
        controls: Option<PathBuf>,
        /// Accept an output that breaks the WATERTIGHT RULE (closed input, open output): exit 0 instead of 3 (the
        /// `watertight_check` fields still say so).
        #[arg(long)]
        allow_open: bool,
        /// Accept an output with more faces than its budget x (1 + tolerance): exit 0 instead of 4 (the
        /// `budget_missed` / `budget_check` fields still say so; FYM-BH1).
        #[arg(long)]
        allow_over_budget: bool,
        /// Continue to the budget even when a closed part drops below 80 % of its volume (default: such a part is frozen
        /// before it would, the other parts keep reducing, and exit 4 only when no allowed collapse is left; every closed
        /// part, whichever way its faces are wound; open parts are not protected and are counted in the report;
        /// FYM-FIX319, FYM-FIX345). The loss is still reported.
        #[arg(long)]
        allow_volume_loss: bool,
        #[command(flatten)]
        pre: PrepassArgs,
    },
    /// Remesh to one output: feature-preserving isotropic triangles (--mode tri, the default) or one quad LOD (--mode quad|quad-dominant).
    #[command(after_help = "Example:\n  fymesher remesh model.glb -o out.obj --target-faces 5000")]
    Remesh {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Output mesh (.obj / .glb). In quad modes: a directory (created if missing; existing files with the same names are overwritten).
        #[arg(short, long)]
        output: PathBuf,
        /// Target edge length in mesh units; at least the edge that gives max(1e7, input faces) faces.
        #[arg(long, conflicts_with_all = ["target_faces", "target_rel"], value_parser = pos_f64, allow_hyphen_values = true)]
        target_edge: Option<f64>,
        /// Approximate output face budget, at most max(1e7, input faces).
        #[arg(long, conflicts_with = "target_rel", value_parser = pos_usize, allow_hyphen_values = true)]
        target_faces: Option<usize>,
        /// Target edge length as a fraction of the bounding-box diagonal (default 0.01); at least the fraction that gives
        /// max(1e7, input faces) faces.
        #[arg(long, value_parser = pos_f64, allow_hyphen_values = true)]
        target_rel: Option<f64>,
        /// Isotropic remesh passes (default 10), at most 1000.
        #[arg(long, value_parser = bounds::count(0, bounds::MAX_ITERATIONS, "each pass is a full remesh pass"), allow_hyphen_values = true)]
        iterations: Option<usize>,
        /// Feature angle in degrees (default 35); 40 with --guarded.
        #[arg(long, value_parser = angle(), allow_hyphen_values = true)]
        feature_angle: Option<f64>,
        /// Guide file (strokes / loops / density / symmetry / poles), docs/API.md §guides.
        #[arg(long)]
        guides: Option<PathBuf>,
        /// Vertex weld before remeshing (default 0): <=0 welds exact duplicates only (a negative value behaves like 0), >0 welds within that distance.
        #[arg(long, value_parser = finite(), allow_hyphen_values = true)]
        weld: Option<f64>,
        /// Output kind: tri = isotropic triangle remesh (-o is a .obj/.glb file); quad = all-quad mesh; quad-dominant = quads plus a few triangles. Both quad modes write one LOD into the directory -o (<out>/lod0_*) and need --target-faces.
        #[arg(long, default_value = "tri")]
        mode: String,
        /// Feature detector (default voting, dihedral with --guarded): "voting" (M1: multi-ring voting + hysteresis + chain filter) or "dihedral" (M0).
        #[arg(long)]
        features: Option<String>,
        /// Crease-aware QEM pre-decimation to this many faces before the isotropic remesh (0 = off). Default:
        /// automatic, max(40 x the target faces, 60000) (--guarded: clamp(4 N, 2000, max(2 N, 120000))) when the input is
        /// bigger than that.
        #[arg(long)]
        predecimate: Option<usize>,
        /// With --target-faces: re-runs with a corrected edge length until the face count is within 10 %; at most this many re-runs (default 3); 5 with --guarded; at most 1000.
        #[arg(long, value_parser = bounds::count(0, bounds::MAX_ITERATIONS, "each re-run is a full remesh"), allow_hyphen_values = true)]
        budget_iterations: Option<usize>,
        /// FYM-RM1, opt-in, needs --target-faces: the guarded budget remesh (FYM-D2, the settings of builtin:remesh-budget
        /// with 10 passes): sub-resolution parts retired, guarded split / collapse / flip / relax, bracketed edge-length
        /// controller and a final QEM trim, so the face count lands near N where the default stalls above it. Repairs
        /// non-manifold / inconsistent input first (unless --no-repair) and exits 3 (output written) when a closed shell's
        /// orientation changed against its source shell (report orientation_check).
        #[arg(long)]
        guarded: bool,
        /// With --guarded: refuse non-manifold / inconsistently oriented / degenerate input (exit 2) instead of repairing
        /// it first (clean::repair_manifold). Without --guarded such input is always refused (exit 2).
        #[arg(long)]
        no_repair: bool,
        /// Quad extraction backend when --mode is quad|quad-dominant: route-a (permissive) | route-b (GPL patch-layout).
        #[arg(long, default_value = "route-a")]
        backend: String,
        /// Accept an output that breaks the WATERTIGHT RULE (closed input, open output): exit 0 instead of 3 (the
        /// `watertight_check` fields still say so).
        #[arg(long)]
        allow_open: bool,
        /// Accept an output with more faces than its budget x (1 + tolerance): exit 0 instead of 4 (the
        /// `budget_missed` / `budget_check` fields still say so; FYM-BH1).
        #[arg(long)]
        allow_over_budget: bool,
    },
    /// M3 quads: working copy -> cross-field -> backend extraction -> cleanup -> ring-collapse LODs at the budgets ->
    /// Hoppe refit to the input (the cleaned HIGH). Writes lod<k>_v01.glb (triangulated), lod<k>_quads_v01.obj (the
    /// quads) and quad_report.json into --out.
    #[command(after_help = "Example:\n  fymesher quad model.glb --out quad_out --budgets 5000,2000,800")]
    Quad {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Output directory (created if missing; existing files with the same names are overwritten).
        #[arg(short, long)]
        out: PathBuf,
        /// Triangle budgets per LOD, comma separated (each quad counts as two triangles); each at most max(1e7, input faces).
        #[arg(long)]
        budgets: String,
        /// quad | quad-dominant
        #[arg(long, default_value = "quad-dominant")]
        mode: String,
        /// Quad extraction backend: route-a (permissive IM + flow) | route-b (GPL QuadWild + Bi-MDF + QEx).
        #[arg(long, default_value = "route-a")]
        backend: String,
        /// QuadParams as JSON (partial: missing fields take the defaults).
        #[arg(long)]
        params: Option<String>,
        /// Route-B params as JSON (fymesher_quadwild::RouteBParams; partial). Only with --backend route-b.
        #[arg(long)]
        rb_params: Option<String>,
        /// A working copy made earlier (its work_v01.glb): skips the pre-decimation and S1b.
        #[arg(long)]
        work: Option<PathBuf>,
        /// M4 guide file (strokes / loops / poles / symmetry / seams / density, docs/API.md §guides); route A only.
        /// Writes lod<k>_guides_check_v01.json (loop-exists, stroke alignment, poles, mirror) and lod<k>_seams_v01.json.
        #[arg(long)]
        guides: Option<PathBuf>,
        /// Accept an output that breaks the WATERTIGHT RULE (closed input, open output): exit 0 instead of 3 (the
        /// `watertight_check` fields still say so).
        #[arg(long)]
        allow_open: bool,
        /// Accept an output with more faces than its budget x (1 + tolerance): exit 0 instead of 4 (the
        /// `budget_missed` / `budget_check` fields still say so; FYM-BH1).
        #[arg(long)]
        allow_over_budget: bool,
        #[command(flatten)]
        pre: PrepassArgs,
    },
    /// M4 gate check of one output against a guide file: exact loops exist, flow-stroke alignment, poles, mirror identity.
    #[command(after_help = "Example:\n  fymesher guide-check quad_out/lod0_quads_v01.obj --guides guides.json --surface quad_out/work_v01.glb --s0 0.02")]
    GuideCheck {
        /// The output mesh: a quads OBJ (lod<k>_quads_v01.obj) or a GLB (triangles: alignment only means something on quads).
        mesh: PathBuf,
        /// Guide file to check against (strokes / loops / poles / symmetry / seams / density), docs/API.md §guides.
        #[arg(long)]
        guides: PathBuf,
        /// Surface the guide lines are projected on (the run's work_v01.glb).
        #[arg(long)]
        surface: PathBuf,
        /// LOD0 quad edge of the run (quad_report.json report.guides.s0): resampling + extra-loop spacing. An edge
        /// length: > 0, within 1e-4 x .. 1e6 x the surface's bounding-box diagonal.
        #[arg(long, value_parser = pos_f64, allow_hyphen_values = true)]
        s0: f64,
        /// GuideParams as JSON (partial).
        #[arg(long)]
        params: Option<String>,
        /// The run's quad_report.json (rework-2): a symmetry its gate skipped is not checked, and with --lod the loops
        /// the run released on that LOD are not required.
        #[arg(long)]
        report: Option<PathBuf>,
        /// With --report: the LOD (0-based) of that report whose released loops are not required. Needs --report.
        #[arg(long)]
        lod: Option<usize>,
    },
    /// Dense distance between two surfaces (area samples of both + their vertices): Hausdorff, mean, p99 both ways.
    #[command(after_help = "Example:\n  fymesher dist reference.glb candidate.obj --samples 200000")]
    Dist {
        /// Reference mesh (.obj, .glb, .gltf, .ply).
        reference: PathBuf,
        /// Candidate mesh to compare with the reference (.obj, .glb, .gltf, .ply).
        candidate: PathBuf,
        /// Area samples per surface, at most 5e7 (~3 GB).
        #[arg(long, default_value_t = 200000, value_parser = bounds::count(1, bounds::MAX_SAMPLES, "~59 bytes per sample: 5e7 is ~3 GB"), allow_hyphen_values = true)]
        samples: usize,
        /// The candidate is in the benchmark frame: map it back with this bakeref_v01.json ("frame": offset, scale).
        #[arg(long)]
        cand_bench_frame: Option<PathBuf>,
    },
    /// Compare two meshes: Hausdorff / mean distance + quality of the second.
    #[command(after_help = "Example:\n  fymesher score reference.glb candidate.obj")]
    Score {
        /// Reference mesh (.obj, .glb, .gltf, .ply).
        reference: PathBuf,
        /// Candidate mesh to compare with the reference (.obj, .glb, .gltf, .ply).
        candidate: PathBuf,
        /// Weld vertices closer than this before scoring. <=0: exact duplicates only.
        #[arg(long, default_value_t = 0.0, value_parser = finite(), allow_hyphen_values = true)]
        weld: f64,
    },
    /// S1 clean of a raw double-shell HIGH (T210 method): visibility drop, strip, repairs, manifold fix, seal,
    /// passes. Writes the cleaned mesh (.glb / .obj) and, with --report, the full JSON report.
    #[command(after_help = "Example:\n  fymesher clean raw.glb -o clean.glb --report clean_report.json")]
    Clean {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Output cleaned mesh (.obj / .glb).
        #[arg(short, long)]
        output: PathBuf,
        /// Full report (per pass: every step's counts, open loops with reasons, seconds).
        #[arg(long)]
        report: Option<PathBuf>,
        /// Parameter overrides as JSON (any CleanParams field), e.g. '{"passes": 1, "seal": false}'.
        #[arg(long)]
        params: Option<String>,
        /// Accept an output that breaks the WATERTIGHT RULE (closed input, open output): exit 0 instead of 3 (the
        /// `watertight_check` fields still say so).
        #[arg(long)]
        allow_open: bool,
        #[command(flatten)]
        pre: PrepassArgs,
    },
    /// Per-face visibility score (ray escapes towards a set of view directions) and the mesh's hidden share. Prints
    /// the hidden-share report; --scores / --glb / -o write the per-face scores, a coloured GLB and the analysed mesh.
    #[command(after_help = "Score of a face: the share of the view directions from which it is the first thing a camera \
at infinity sees (either side), normalised so a fully exposed one-sided face scores 1 (docs/API.md section 2).\n\n\
Example:\n  fymesher visibility prop.glb --scores scores.json --glb vis.glb\n  fymesher visibility prop.glb --cone z,60 --ground-z 0")]
    Visibility {
        /// Input mesh (.obj, .glb, .gltf, .ply).
        input: PathBuf,
        /// Number of view directions, at most 4096; the full sphere uses antipodal pairs, so it must be even.
        #[arg(long, default_value_t = 64, value_parser = pos_usize, allow_hyphen_values = true)]
        dirs: usize,
        /// Rotates the direction set (deterministic, no random state).
        #[arg(long, default_value_t = 20261201, value_parser = seed_u64, allow_hyphen_values = true)]
        seed: u64,
        /// Only views within a cone: AXIS,DEG with AXIS one of x,y,z,-x,-y,-z or X,Y,Z,DEG (the axis points from the mesh to the camera; z,60 = from above).
        #[arg(long, conflicts_with = "views", allow_hyphen_values = true)]
        cone: Option<String>,
        /// Only these views: a JSON file with a list of at most 4096 [x,y,z] directions (mesh to camera), or {"views": [...]}.
        #[arg(long)]
        views: Option<PathBuf>,
        /// Ground plane height: faces with all vertices within 0.01 (mesh units) of z = Z score 0. Off when not given.
        #[arg(long, allow_hyphen_values = true)]
        ground_z: Option<f64>,
        /// Ray origin offset along the face normal, in mesh units. Default: 1e-4 x the bounding-box diagonal.
        #[arg(long, value_parser = pos_f64, allow_hyphen_values = true)]
        eps: Option<f64>,
        /// Weld vertices closer than this before the component breakdown (<=0: exact duplicates only); faces are never dropped or reordered.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        weld: f64,
        /// Write the per-face scores (input face order) as JSON here.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// Write the mesh with the score as vertex colour (red = hidden, green = seen) and as the float attribute _VISIBILITY.
        #[arg(long)]
        glb: Option<PathBuf>,
        /// Write the analysed (welded) mesh (.obj / .glb); its faces are in the order of the scores.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Accept a written mesh (--glb / -o) that breaks the WATERTIGHT RULE (closed input, open output): exit 0
        /// instead of 3 (the `watertight_check` fields still say so).
        #[arg(long)]
        allow_open: bool,
        #[command(flatten)]
        pre: PrepassArgs,
    },
    /// Validate a guide file.
    #[command(after_help = "Example:\n  fymesher validate-guides guides.json")]
    ValidateGuides {
        /// Guide file (strokes / loops / poles / symmetry / seams / density), docs/API.md §guides.
        guides: PathBuf,
    },
    /// Mirror asymmetry of a surface at a plane: dense two-way
    /// distance between the mesh and its mirror image.
    #[command(after_help = "Example:\n  fymesher mirror-asym model.obj --axis x --offset 0")]
    MirrorAsym {
        /// Mesh to measure (.obj, .glb, .gltf, .ply).
        mesh: PathBuf,
        /// x, y or z
        #[arg(long, default_value = "x")]
        axis: String,
        /// Mirror plane offset along `--axis` in mesh units.
        #[arg(long, default_value_t = 0.0, value_parser = finite(), allow_hyphen_values = true)]
        offset: f64,
        /// Area samples per surface, at most 5e7 (~3 GB).
        #[arg(long, default_value_t = 200000, value_parser = bounds::count(1, bounds::MAX_SAMPLES, "~59 bytes per sample: 5e7 is ~3 GB"), allow_hyphen_values = true)]
        samples: usize,
    },
    /// Voxel remesh of the outer visible shell (closed, manifold), or the voxel + QEM ladder (--budgets).
    #[command(after_help = "Example:\n  fymesher voxel model.glb -o lod.glb --faces 2000\n  fymesher voxel model.glb -o lods/ --budgets 8000,2000,500")]
    Voxel(voxel_cmd::VoxelArgs),
    /// Automatic UV unwrap (charts + LSCM / ARAP + bitmap packing): 0 flipped and 0 overlapping UV triangles,
    /// every UV in [0, 1]; positions, other UV sets, normals and materials pass through. Prints the report.
    #[command(after_help = "Example:\n  fymesher uv model.glb -o unwrapped.glb\n  fymesher uv model.glb -o lightmap.glb --set 1 --texture-size 512 --margin-px 2")]
    Uv(uv_cmd::UvArgs),
    /// Native high-to-low surface baker (MikkTSpace tangents, uniform or surveyed BVH cage, CPU + vendor-neutral WebGPU stage):
    /// writes PNG maps (8 / 16 bit), low_baked.glb and bake_report.json into --out.
    #[command(after_help = "Example:\n  fymesher bake --high high.glb --low low.glb -o maps_out --maps normal,height,color --size 2048\n  fymesher bake --high high.glb --low low.glb -o maps_out --maps basecolor,normal,ao,metalrough,emission --orm")]
    Bake(bake_cmd::BakeArgs),
    /// Benchmark metrics of a candidate against a reference (ROUTER_v02 5.3): visible-weighted two-sided distances,
    /// normal deviation, 32-view silhouettes, a bake proxy, topology. A broken candidate gives a row with a status.
    #[command(after_help = "Example:\n  fymesher bench-score input.glb lod.glb --json\n  fymesher bench-score degraded.glb lod.glb --design clean.glb --json")]
    BenchScore(bench_score::BenchScoreArgs),
    /// M6 bench: run a benchmark spec JSON across props and arms (tri_iso, tri_qem, quad_a, quad_guides,
    /// route_b_lod0), writing resumable per-arm outputs and dense distances.
    #[command(after_help = "Example:\n  fymesher bench bench.json --dry-run")]
    Bench {
        /// Benchmark spec JSON file (the props, arms and budgets to run).
        config: PathBuf,
        /// Print the resolved plan without running any arm.
        #[arg(long)]
        dry_run: bool,
        /// Run only the named prop id or short name.
        #[arg(long)]
        only: Option<String>,
        /// Override the spec's out_dir.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// List registered router modules, their contracts, inputs, outputs and parameter docs.
    #[command(after_help = "Example:\n  fymesher modules --json\n  fymesher modules --kind transform --class any")]
    Modules(router_cmd::ModulesArgs),
    /// List embedded builtin router recipes (`builtin:<NAME>`).
    #[command(after_help = "Example:\n  fymesher recipes --json")]
    Recipes(router_cmd::RecipesArgs),
    /// Execute a linear router recipe JSON file or `builtin:<NAME>` on an input mesh, writing `run.json` and saved outputs to `--out`.
    #[command(after_help = "Example:\n  fymesher run builtin:clean raw.glb -o out_dir\n  fymesher run builtin:decimate model.glb -o out_dir --set decimate.target_faces=20000")]
    Run(router_cmd::RunArgs),
}

/// A path for JSON reports and messages: lossy (U+FFFD for bytes that are not UTF-8), so a non-UTF-8 file name never
/// fails serialisation; the file itself is always opened through the real OsStr path.
fn ps(p: &std::path::Path) -> String {
    p.to_string_lossy().into_owned()
}

fn invalid(s: String) -> fymesher_core::Error {
    fymesher_core::Error::Invalid(s)
}

fn pos_usize(s: &str) -> Result<usize, String> {
    match s.trim().parse::<i64>() {
        Ok(n) if n >= 1 => Ok(n as usize),
        Ok(_) => Err(format!("'{s}' must be a positive integer (>= 1)")),
        Err(_) => Err(format!("'{s}' is not an integer")),
    }
}

/// FYM-P3 / FYM-P5: the fast first stage for huge inputs, one option set shared by every long command (decimate, quad,
/// voxel, clean, visibility, run).
#[derive(clap::Args, Clone, Debug)]
pub struct PrepassArgs {
    /// Fast first stage for huge inputs (FYM-P3/P5): grid vertex clustering with a quadric-optimal representative per
    /// cell (Lindstrom 2000) to about --prepass-faces faces before the command runs; the error bound is in the JSON
    /// (`prepass`). off | on | auto (only when the input has more than --prepass-threshold faces). Default: auto on
    /// visibility without --scores / --glb / -o (measured: FYM-P5 / FYM-P5v), off on the other commands.
    #[arg(long, value_parser = ["off", "on", "auto"])]
    pub prepass: Option<String>,
    /// Pre-pass output face count (>= 1; never below the command's own face budget).
    #[arg(long, default_value_t = 1_500_000, value_parser = pos_usize, allow_hyphen_values = true)]
    pub prepass_faces: usize,
    /// --prepass auto runs only above this input face count.
    #[arg(long, default_value_t = 4_000_000, value_parser = pos_usize, allow_hyphen_values = true)]
    pub prepass_threshold: usize,
    /// Pre-pass crease split (FYM-P5): inside a cell, vertices whose (ring-smoothed) normals differ by more than this
    /// angle keep separate representatives, one per smooth sheet (also keeps the two sides of a thin part apart);
    /// 0 = one representative per cell (FYM-P3).
    #[arg(long, default_value_t = 30.0, value_parser = prepass_angle, allow_hyphen_values = true)]
    pub prepass_crease_deg: f64,
    /// FYM-P5: clamp box of a cell's representative, in cell sizes about the cell centre (1..=4; 1 = the cell, FYM-P3);
    /// the reported error bound is this x the cell diagonal.
    #[arg(long, default_value_t = 1.5, value_parser = prepass_clamp, allow_hyphen_values = true, hide = true)]
    pub prepass_clamp: f64,
    /// Experimental (FYM-P5): skip the position-weld test of the manifold repair (FYM-P3 behaviour), for comparisons.
    #[arg(long, hide = true)]
    pub prepass_no_weld_check: bool,
    /// Experimental (FYM-F1, tests and comparisons): a fixed grid cell size in world units (one pass) instead of the
    /// size derived from --prepass-faces.
    #[arg(long, hide = true, value_parser = pos_f64, allow_hyphen_values = true)]
    pub prepass_cell_size: Option<f64>,
    /// The command's default mode when --prepass is not given: `auto` where FYM-P5's measurement made it the default.
    #[arg(skip)]
    pub default_auto: bool,
}

fn prepass_clamp(s: &str) -> Result<f64, String> {
    match s.trim().parse::<f64>() {
        Ok(x) if (1.0..=4.0).contains(&x) => Ok(x),
        Ok(_) => Err(format!("'{s}' must be between 1 and 4 (cell sizes)")),
        Err(_) => Err(format!("'{s}' is not a number")),
    }
}

fn prepass_angle(s: &str) -> Result<f64, String> {
    match s.trim().parse::<f64>() {
        Ok(x) if x == 0.0 || (x > 0.0 && x < 180.0) => Ok(x),
        Ok(_) => Err(format!("'{s}' must be 0 (off) or an angle in degrees between 0 and 180")),
        Err(_) => Err(format!("'{s}' is not a number")),
    }
}

impl PrepassArgs {
    /// The effective mode: --prepass, else the command's default.
    pub fn mode(&self) -> &str {
        self.prepass.as_deref().unwrap_or(if self.default_auto { "auto" } else { "off" })
    }
    pub fn off(&self) -> bool {
        self.mode() == "off"
    }
    /// The JSON carries a `prepass` object when the option was given or the pre-pass ran (a default `auto` that did not
    /// run leaves the report as it was).
    pub fn report(&self, rep: &Option<fymesher_core::prepass::ClusterReport>) -> bool {
        self.prepass.is_some() || rep.is_some()
    }
    /// Run the pre-pass on `m` when the mode asks for it and `m` has more faces than its target
    /// (`max(--prepass-faces, floor)`): the reduced mesh and its report, `None` when it does not run.
    pub fn reduce_with_plan(
        &self,
        m: &fymesher_core::TriMesh,
        floor: usize,
        input_closed: bool,
        before_run: Option<&dyn Fn()>,
    ) -> fymesher_core::Result<Option<(fymesher_core::TriMesh, fymesher_core::prepass::ClusterReport)>> {
        let on = self.mode() == "on" || (self.mode() == "auto" && m.n_faces() > self.prepass_threshold);
        let target = self.prepass_faces.max(floor);
        if !on || m.n_faces() <= target {
            return Ok(None);
        }
        if let Some(f) = before_run {
            f();
        }
        // FYM-P5v: when an f64 input sits far from the origin (e.g. +10,000 units), `watertight::topo_summary` in world
        // f32 can merge fine triangles and falsely report `input_closed = false`; re-check local topology once.
        let mut input_closed = input_closed;
        if !input_closed {
            let (lo, hi) = m.bbox();
            let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
            let max_abs = (0..3).map(|k| lo[k].abs().max(hi[k].abs())).fold(0.0f64, f64::max);
            if extent > 0.0 && (max_abs as f32 * f32::EPSILON) as f64 > 1e-5 * extent {
                let local = fymesher_core::TriMesh::new(
                    m.positions.iter().map(|q| [q[0] - lo[0], q[1] - lo[1], q[2] - lo[2]]).collect(),
                    m.triangles.clone(),
                );
                input_closed = fymesher_core::watertight::topo_summary(&local).watertight;
            }
        }
        fymesher_core::progress::stage("prepass");
        let (d, rep) = fymesher_core::prepass::cluster_decimate(
            m,
            &fymesher_core::prepass::ClusterParams {
                target_faces: target,
                input_closed,
                crease_deg: (self.prepass_crease_deg > 0.0).then_some(self.prepass_crease_deg),
                clamp_cells: self.prepass_clamp,
                weld_check: !self.prepass_no_weld_check,
                cell_size: self.prepass_cell_size,
                ..Default::default()
            },
        )?;
        eprintln!(
            "note: pre-pass reduced {} -> {} faces (--prepass {}, error bound {}; see prepass in the JSON)",
            rep.faces_in,
            rep.faces_out,
            self.mode(),
            short_f64(rep.error_bound),
        );
        Ok(Some((d, rep)))
    }
    pub fn reduce(
        &self,
        m: &fymesher_core::TriMesh,
        floor: usize,
        input_closed: bool,
    ) -> fymesher_core::Result<Option<(fymesher_core::TriMesh, fymesher_core::prepass::ClusterReport)>> {
        self.reduce_with_plan(m, floor, input_closed, None)
    }
    /// [`Self::reduce`] on an owned mesh with a P1 progress plan name (`<cmd>.prepass`): the plan only gains `"prepass"`
    /// when the pre-pass actually runs, and the original mesh is dropped as soon as the reduced one exists.
    pub fn apply_for(
        &self,
        plan_name: &str,
        m: fymesher_core::TriMesh,
        floor: usize,
        input_closed: bool,
    ) -> fymesher_core::Result<(fymesher_core::TriMesh, Option<fymesher_core::prepass::ClusterReport>)> {
        let (m, rep, _) = self.apply_for_with(plan_name, m, floor, input_closed, |_, _, _| ())?;
        Ok((m, rep))
    }
    /// [`Self::apply_for`]; when the pre-pass runs, `inspect` sees the original and the reduced mesh together (FYM-FIX333).
    pub fn apply_for_with<T>(
        &self,
        plan_name: &str,
        m: fymesher_core::TriMesh,
        floor: usize,
        input_closed: bool,
        inspect: impl FnOnce(&fymesher_core::TriMesh, &fymesher_core::TriMesh, &fymesher_core::prepass::ClusterReport) -> T,
    ) -> fymesher_core::Result<(fymesher_core::TriMesh, Option<fymesher_core::prepass::ClusterReport>, Option<T>)> {
        let set_plan = || fymesher_core::progress::plan(&progress_cli::plan_for(plan_name));
        match self.reduce_with_plan(&m, floor, input_closed, Some(&set_plan))? {
            Some((d, rep)) => {
                let seen = inspect(&m, &d, &rep);
                drop(m);
                Ok((d, Some(rep), Some(seen)))
            }
            None => Ok((m, None, None)),
        }
    }
    /// The `prepass` object of a command's JSON: mode, whether it ran, its face count and error bound (world units:
    /// every input vertex lies within it of its representative), what it means for this command's answer.
    pub fn json(&self, rep: &Option<fymesher_core::prepass::ClusterReport>, meaning: &str) -> serde_json::Value {
        json!({"mode": self.mode(), "ran": rep.is_some(), "threshold": self.prepass_threshold,
               "target_faces": self.prepass_faces, "crease_deg": self.prepass_crease_deg, "clamp_cells": self.prepass_clamp,
               "faces_in": rep.as_ref().map(|r| r.faces_in), "faces_out": rep.as_ref().map(|r| r.faces_out),
               "error_bound": rep.as_ref().map(|r| r.error_bound), "report": rep,
               "attributes": "positions only (the pre-pass carries no UVs, normals or materials)",
               "meaning": meaning})
    }
}

fn seed_u64(s: &str) -> Result<u64, String> {
    s.trim().parse::<u64>().map_err(|_| format!("'{s}' must be an integer in 0..={}", u64::MAX))
}

/// Value parser for an f64 flag: rejects NaN / inf (and values outside `lo..=hi`) with one line naming the flag,
/// e.g. `--weld must be finite, got 'inf'`. Every f64 flag uses it (`finite()` or `angle()`).
#[derive(Clone)]
struct FiniteF64 {
    range: Option<(f64, f64)>,
}

fn finite() -> FiniteF64 {
    FiniteF64 { range: None }
}

/// Angles in degrees: finite and in 0..=180.
fn angle() -> FiniteF64 {
    FiniteF64 { range: Some((0.0, 180.0)) }
}

impl clap::builder::TypedValueParser for FiniteF64 {
    type Value = f64;
    fn parse_ref(&self, _cmd: &clap::Command, arg: Option<&clap::Arg>, value: &std::ffi::OsStr) -> Result<f64, clap::Error> {
        let flag = arg.and_then(|a| a.get_long()).map(|l| format!("--{l}")).unwrap_or_else(|| "value".to_string());
        let v = value.to_string_lossy();
        let bad = |m: String| clap::Error::raw(clap::error::ErrorKind::ValueValidation, m);
        let x: f64 = v.trim().parse().map_err(|_| bad(format!("{flag} expects a number, got '{v}'")))?;
        match self.range {
            Some((lo, hi)) if !(x.is_finite() && (lo..=hi).contains(&x)) => {
                Err(bad(format!("{flag} must be a finite number in {lo}..={hi}, got '{v}'")))
            }
            None if !x.is_finite() => Err(bad(format!("{flag} must be finite, got '{v}'"))),
            _ => Ok(x),
        }
    }
}

fn pos_f64(s: &str) -> Result<f64, String> {
    match s.trim().parse::<f64>() {
        Ok(x) if x.is_finite() && x > 0.0 => Ok(x),
        Ok(_) => Err(format!("'{s}' must be a finite number > 0")),
        Err(_) => Err(format!("'{s}' is not a number")),
    }
}

use bounds::{short_f64, S0_MAX_REL, S0_MIN_REL};

/// Parse a `--params`-style JSON argument; the error names the flag.
fn parse_json<T: serde::de::DeserializeOwned>(flag: &str, s: &str) -> fymesher_core::Result<T> {
    serde_json::from_str(s).map_err(|e| invalid(format!("{flag}: invalid JSON: {e}")))
}

/// The voting detector's params (`--params` / `--feature-params` JSON): `rings` is bounded (bounds::MAX_RINGS).
fn voting_params(flag: &str, s: Option<&str>) -> fymesher_core::Result<fymesher_core::features::VotingParams> {
    let vp: fymesher_core::features::VotingParams = match s {
        Some(s) => parse_json(flag, s)?,
        None => Default::default(),
    };
    bounds::check_params(flag, &vp)?;
    Ok(vp)
}

fn check_exists(what: &str, p: &std::path::Path) -> fymesher_core::Result<()> {
    fymesher_core::io::check_regular_file(what, p)?;
    match std::fs::File::open(p) {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(invalid(format!("{what} '{}' not found", p.display()))),
        Err(e) => Err(invalid(format!("cannot read {what} '{}': {e}", p.display()))),
    }
}

/// Maximum byte size of a `decimate --weights` JSON file (64 MiB), checked before reading into memory.
const MAX_DECIMATE_WEIGHTS_BYTES: u64 = 64 * 1024 * 1024;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DecimateWeightsFile {
    #[serde(default)]
    face_weights: Option<Vec<f32>>,
    #[serde(default)]
    locked: Option<Vec<bool>>,
    #[serde(default)]
    crease_edges: Option<Vec<[u32; 2]>>,
}

/// Read a decimate side file (`--weights` / `--controls`) bounded to `MAX_DECIMATE_WEIGHTS_BYTES` (checked before and
/// while reading).
fn read_decimate_side_file(flag: &str, p: &std::path::Path) -> fymesher_core::Result<Vec<u8>> {
    use std::io::Read;
    check_exists(flag, p)?;
    let meta = std::fs::metadata(p).map_err(at("read", p))?;
    if meta.len() > MAX_DECIMATE_WEIGHTS_BYTES {
        return Err(invalid(format!(
            "{flag} '{}' is {} bytes, above the maximum {MAX_DECIMATE_WEIGHTS_BYTES} bytes",
            p.display(),
            meta.len()
        )));
    }
    let f = std::fs::File::open(p).map_err(at("read", p))?;
    let mut buf = Vec::new();
    f.take(MAX_DECIMATE_WEIGHTS_BYTES + 1).read_to_end(&mut buf).map_err(at("read", p))?;
    if buf.len() as u64 > MAX_DECIMATE_WEIGHTS_BYTES {
        return Err(invalid(format!(
            "{flag} '{}' exceeds the maximum {MAX_DECIMATE_WEIGHTS_BYTES} bytes",
            p.display()
        )));
    }
    Ok(buf)
}

fn load_decimate_weights(p: &std::path::Path) -> fymesher_core::Result<DecimateWeightsFile> {
    let buf = read_decimate_side_file("--weights", p)?;
    fymesher_core::router::check_json_depth(&buf, 8)
        .map_err(|_| invalid(format!("--weights '{}': JSON nesting depth exceeds the maximum 8", p.display())))?;
    serde_json::from_slice(&buf).map_err(|e| invalid(format!("--weights '{}': invalid JSON: {e}", p.display())))
}

/// FYM-X2: the `decimate --controls` file (shape-checked here; ids are checked against the loaded mesh).
fn load_decimate_controls(p: &std::path::Path) -> fymesher_core::Result<fymesher_core::decimate_controls::DecimateControls> {
    let buf = read_decimate_side_file("--controls", p)?;
    let who = format!("--controls '{}'", p.display());
    let c = fymesher_core::decimate_controls::DecimateControls::from_json_slice(&who, &buf)?;
    if c.ids == fymesher_core::decimate_controls::ControlIds::Step {
        return Err(invalid(format!(
            "{who}: \"ids\": \"step\" is for recipe steps (`fymesher run`); `decimate --controls` always uses the input file's vertex order"
        )));
    }
    Ok(c)
}

fn read_json(flag: &str, p: &std::path::Path) -> fymesher_core::Result<serde_json::Value> {
    check_exists(flag, p)?;
    let t = std::fs::read_to_string(p).map_err(|e| invalid(format!("cannot read {flag} '{}': {e}", p.display())))?;
    serde_json::from_str(&t).map_err(|e| invalid(format!("{flag} '{}': invalid JSON: {e}", p.display())))
}

fn load_guides(p: &std::path::Path) -> fymesher_core::Result<Guides> {
    check_exists("guides file", p)?;
    Guides::load(p).map_err(|e| invalid(format!("guides file '{}': {e}", p.display())))
}

/// An IO error that names its path: `cannot write 'out.obj': Permission denied (os error 13)`.
fn at<'a>(verb: &'a str, p: &'a std::path::Path) -> impl FnOnce(std::io::Error) -> fymesher_core::Error + 'a {
    move |e| invalid(format!("cannot {verb} '{}': {e}", p.display()))
}

fn write_file(p: impl AsRef<std::path::Path>, data: impl AsRef<[u8]>) -> fymesher_core::Result<()> {
    let p = p.as_ref();
    fymesher_core::io::refuse_symlink_output(p)?;
    fymesher_core::io::check_output_file("output file", p)?;
    fymesher_core::io::atomic_write_bytes(p, data.as_ref()).map_err(at("write", p))
}

fn make_dir(p: impl AsRef<std::path::Path>) -> fymesher_core::Result<()> {
    let p = p.as_ref();
    fymesher_core::progress::create_dir_all_tracked(p).map_err(at("create directory", p))
}

/// The builtin registry (loaders obj, gltf; writers obj, glb: the CLI's extension wording comes from its order).
fn reg() -> &'static Registry {
    static R: std::sync::OnceLock<Registry> = std::sync::OnceLock::new();
    R.get_or_init(builtin_registry)
}

/// `Registry::builtin`, plus `quad.quadriflow` and its writer with `--features quadriflow`.
fn builtin_registry() -> Registry {
    #[cfg(feature = "quadriflow")]
    {
        Registry::builtin()
            .with(&fymesher_quadriflow::MODULES)
            .with_io(&[], &fymesher_quadriflow::WRITERS)
    }
    #[cfg(not(feature = "quadriflow"))]
    {
        Registry::builtin()
    }
}

/// Write a triangle mesh with the registry's writer for the path's extension (obj / glb; raw core errors).
fn save_tri(p: &std::path::Path, m: &fymesher_core::TriMesh) -> fymesher_core::Result<()> {
    let w = Writable::Tri(m);
    let wr = reg().writer_for(p, &w, None)?;
    fymesher_core::io::refuse_symlink_output(p)?;
    wr.write(p, &w)
}

/// `save_tri` with the path in IO errors.
fn save_mesh(p: &std::path::Path, m: &fymesher_core::TriMesh) -> fymesher_core::Result<()> {
    save_tri(p, m).map_err(|e| match e {
        fymesher_core::Error::Io(e) => at("write", p)(e),
        other => other,
    })
}

/// FYM-FIX222 / FYM-FIX281: geometry-only commands write positions and faces only; name what the input had besides.
pub(crate) fn warn_dropped_attributes(input: &std::path::Path) {
    let names = fymesher_core::attrs::input_attribute_names(input);
    if !names.is_empty() {
        eprintln!("warning: the output keeps positions and faces only; dropped from the input: {}", names.join(", "));
    }
}

/// FYM-WT1: set when a written mesh breaks the WATERTIGHT RULE (closed input, open output, not `open_by_design`) and
/// `--allow-open` was not given; `main` then exits 3 after printing the JSON (the output IS written).
static WATERTIGHT_BROKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// FYM-RM1f: set when `remesh --guarded` wrote an output whose closed-shell orientation check failed; exits 3 like a
/// broken watertight rule (written, not a valid result).
static ORIENTATION_BROKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// FYM-RM1h: exit 3 is armed (watertight rule or orientation check); a later exit-4 line must not advise
/// `--allow-over-budget` as if that flag decided the exit code.
pub(crate) fn exit3_armed() -> bool {
    WATERTIGHT_BROKEN.load(std::sync::atomic::Ordering::SeqCst) || ORIENTATION_BROKEN.load(std::sync::atomic::Ordering::SeqCst)
}

/// Exit code of a run whose output was written but breaks the WATERTIGHT RULE (docs/API.md, exit codes). Exit 4
/// (`budget::EXIT_BUDGET_MISSED`, FYM-BH1): written, but more faces than the budget x (1 + tolerance); 3 wins over 4.
const EXIT_WATERTIGHT_BROKEN: u8 = 3;

/// FYM-WT1: the post-condition of every mesh-writing command: put `c` into the JSON report as `watertight_check`
/// (+ `allow_open`), and on a broken rule print one stderr line and (without --allow-open) arm exit code 3.
pub(crate) fn watertight_post(j: &mut serde_json::Value, c: &fymesher_core::watertight::WatertightCheck, allow_open: bool) {
    let mut v = serde_json::to_value(c).unwrap_or_default();
    v["allow_open"] = json!(allow_open);
    j["watertight_check"] = v;
    if c.broken() {
        // FYM-RM1h: when the orientation check (remesh --guarded) already armed exit 3, --allow-open cannot clear it
        let orient = ORIENTATION_BROKEN.load(std::sync::atomic::Ordering::SeqCst);
        match (allow_open, orient) {
            (true, false) => eprintln!("warning: {} (accepted: --allow-open)", c.message()),
            (true, true) => eprintln!("warning: {} (accepted: --allow-open; the orientation check still exits 3)", c.message()),
            (false, false) => eprintln!("fymesher: {} (exit 3; pass --allow-open to accept it)", c.message()),
            (false, true) => eprintln!(
                "fymesher: {} (exit 3; --allow-open would accept only this rule, the orientation check also exits 3)",
                c.message()
            ),
        }
        if !allow_open {
            WATERTIGHT_BROKEN.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// The file a write to `p` lands on, existing or not: the canonical path when `p` exists; else dangling symlinks are
/// followed (a relative target against the link's directory) and the last name joined to its canonical directory.
/// None when that directory does not resolve or the links loop. Up to 40 links are followed (Linux MAXSYMLINKS: an
/// open follows that many) and the name the last one names is still examined (FYM-DC3i: 41 rounds, 40 hops).
fn write_target(p: &std::path::Path) -> Option<std::path::PathBuf> {
    let mut p = p.to_path_buf();
    for _ in 0..=40 {
        if let Ok(c) = p.canonicalize() {
            return Some(c);
        }
        let parent = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new(".")).to_path_buf();
        match std::fs::read_link(&p) {
            Ok(t) => p = parent.join(t), // `join` keeps an absolute target as is
            Err(_) => return Some(parent.canonicalize().ok()?.join(p.file_name()?)),
        }
    }
    None
}

/// True when `a` and `b` name the same file system object, existing or not: one existing file (unix: same device +
/// inode, so hard links count), or the same `write_target` (`./x` == `x` == `sub/../x`, symlinks and dangling
/// symlinks resolved). The one same-file check of every subcommand.
fn same_path(a: &std::path::Path, b: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(x), Ok(y)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            if (x.dev(), x.ino()) == (y.dev(), y.ino()) {
                return true;
            }
        }
    }
    match (write_target(a), write_target(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// Refuse to write `out` when it is one of the inputs (the source would be silently replaced).
fn refuse_overwrite(inputs: &[&std::path::Path], out: &std::path::Path) -> fymesher_core::Result<()> {
    // an input that does not exist is reported by the loader (`not found`), not here
    match inputs.iter().find(|i| i.exists() && same_path(i, out)) {
        Some(i) if *i == out => Err(invalid(format!("output path is the input file: '{}'", out.display()))),
        Some(i) => Err(invalid(format!("output path is the input file: '{}' is '{}'", out.display(), i.display()))),
        None => Ok(()),
    }
}

/// Load a mesh (.obj / .glb / .gltf) with friendly errors and sanity checks: exists, supported extension, has faces,
/// finite coordinates, non-zero area (`io::load_checked` with the builtin registry; no weld).
fn load_raw(p: &std::path::Path) -> fymesher_core::Result<fymesher_core::TriMesh> {
    fymesher_core::io::load_checked(p, reg())
}

/// Output file: parent directory must exist, extension must be a writer we have.
fn check_output(p: &std::path::Path) -> fymesher_core::Result<()> {
    // the registry's triangle-mesh writers decide (wording: `unsupported output extension for '<p>' (use .obj or .glb)`)
    reg().writer_for(p, &Writable::Tri(&fymesher_core::TriMesh::default()), None)?;
    match p.parent() {
        Some(d) if !d.as_os_str().is_empty() && !d.is_dir() => {
            Err(invalid(format!("output directory '{}' does not exist (create it first)", d.display())))
        }
        _ => Ok(()),
    }
}

/// Optional output file (e.g. --report, --dump): parent directory must exist.
fn check_output_dir_of(p: &std::path::Path) -> fymesher_core::Result<()> {
    match p.parent() {
        Some(d) if !d.as_os_str().is_empty() && !d.is_dir() => {
            Err(invalid(format!("output directory '{}' does not exist (create it first)", d.display())))
        }
        _ => Ok(()),
    }
}

/// `load_raw` + weld: `weld > 0` welds within that tolerance (Err when it collapses the mesh), else exact duplicates.
fn load(p: &std::path::Path, weld: f64) -> fymesher_core::Result<fymesher_core::TriMesh> {
    let raw = load_raw(p)?;
    let loaded = raw.n_faces();
    let m = drivers::load::weld(raw, if weld > 0.0 { Weld::Tol(weld) } else { Weld::Exact })?;
    // FYM-FIX328: the faces the weld drops (two corners on one vertex) are never silent
    if loaded > m.n_faces() {
        eprintln!("note: '{}': the weld dropped {} degenerate face(s) of {loaded}", p.display(), loaded - m.n_faces());
    }
    Ok(m)
}

/// FYM-FIX329: the loader's lines, on stderr as `note:`; the caller puts them into its report's notes, if it has one.
pub(crate) fn say_load_notes() -> Vec<String> {
    let notes = fymesher_core::io::take_load_notes();
    for n in &notes {
        eprintln!("note: {n}");
    }
    notes
}

/// FYM-FIX329: `decimate` splits pinch vertices before it reduces.
fn note_pinch(split: usize) {
    if let Some(n) = fymesher_core::router::notes::pinch(split) {
        eprintln!("note: {n}");
    }
}

use fymesher_core::router::notes::part_count;

/// FYM-FIX295: the recovery's volume limit is never silent. For a run above its budget whose `report` (the decimate
/// stats or the multipart report) counts refusals: one stderr note, and the text for the stop reason.
fn recovery_drift_why(report: Option<&serde_json::Value>, faces_out: usize, target_faces: usize) -> Option<String> {
    let drift = report?["recovery"]["refused_volume_drift"].as_u64().filter(|&n| n > 0)?;
    if faces_out <= target_faces {
        return None;
    }
    let keep = format!("{:.0} %", 100.0 * fymesher_core::decimate::RECOVERY_MIN_VOLUME_RATIO);
    eprintln!(
        "note: stall recovery: target_faces {target_faces} not reached: {faces_out} faces remain ({drift} collapses refused because they would take a component below {keep} of its volume)"
    );
    Some(format!("stall recovery refused collapses that take a component below {keep} of its volume"))
}

/// FYM-FIX303: every report of `fymesher decimate`, for both of its branches: one stderr note when a CLOSED input ends
/// below the recovery's bound of its volume (the output is what it is: report only), then the recovery's own note and
/// stop reason ([`recovery_drift_why`]).
fn decimate_volume_why(report: Option<&serde_json::Value>, closed_input: bool, faces_out: usize, target_faces: usize) -> Option<String> {
    let bound = fymesher_core::decimate::RECOVERY_MIN_VOLUME_RATIO;
    let ratio = report.and_then(|r| r["volume"]["ratio"].as_f64());
    if let Some(ratio) = ratio.filter(|&r| closed_input && r < bound) {
        eprintln!(
            "note: decimation: the output keeps {:.1} % of the closed input's volume (below {:.0} %): check its shape, or raise --target-faces (see volume in the JSON)",
            100.0 * ratio,
            100.0 * bound
        );
    }
    // FYM-FIX329: the stall recovery ran (a `--work` run keeps its decimation stats one level down)
    if let Some(n) = report.and_then(fymesher_core::router::notes::recovery) {
        eprintln!("note: {n}");
    }
    recovery_drift_why(report, faces_out, target_faces)
}

/// FYM-FIX319 / FIX333: the volume bound `fymesher decimate` runs every closed part with.
fn volume_floor(allow_volume_loss: bool) -> Option<f64> {
    (!allow_volume_loss).then_some(fymesher_core::decimate::RECOVERY_MIN_VOLUME_RATIO)
}

/// FYM-FIX333: one line naming the parts the volume bound does not protect, from the stats' `volume_parts`.
fn note_unbound_parts(stats: Option<&serde_json::Value>) {
    let Some(p) = stats.and_then(|s| s.get("volume_parts")) else { return };
    eprintln!("note: decimate: volume stop: {} closed part(s) bound, {} open part(s) not protected", p["bound"], p["open"]);
}

/// FYM-FIX319: why a run stopped at the volume bound, from its stats' `volume_floor` (`None` = it did not). `how` names
/// the switch that continues.
fn volume_stop_why(stats: Option<&serde_json::Value>, how: &str) -> Option<String> {
    let v = stats?.get("volume_floor")?;
    // FYM-FIX345: a model of several parts says how many are frozen and what they hold
    let frozen = match (v["parts_frozen"].as_u64(), v["faces_frozen"].as_u64()) {
        (Some(n), Some(f)) => format!("{n} part(s) frozen at that bound hold {f} faces and no other collapse is allowed; "),
        _ => String::new(),
    };
    Some(format!(
        "stopped before a collapse that would take a closed part below {:.0} % of its volume; {frozen}volume ratio of the lowest part {:.3} at the stop; {how} continues",
        100.0 * v["min_volume_ratio"].as_f64()?,
        v["part_ratio"].as_f64()?
    ))
}

/// FYM-FIX319: `decimate`'s budget post-condition. A run that stopped at the volume bound misses its budget at any
/// overshoot (no 10 % tolerance: it did not do what was asked).
fn decimate_miss(stats: Option<&serde_json::Value>, faces_out: usize, target_faces: usize, why: String) -> Option<budget::Miss> {
    match volume_stop_why(stats, "--allow-volume-loss") {
        Some(stop) => budget::check("output", faces_out, target_faces, 0.0, stop),
        None => budget::check("output", faces_out, target_faces, budget::DEFAULT_TOL, why),
    }
}

/// FYM-FIX312: whole input parts that disappear are never silent, open or closed.
fn note_vanished(v: Option<drivers::decimate::VanishedParts>) {
    if let Some(v) = v {
        eprintln!(
            "note: decimate: {} of {} input part(s) disappeared, holding {:.1} % of the input surface area",
            v.count,
            v.input_parts,
            100.0 * v.area_share
        );
    }
}

/// FYM-FIX303: the `volume` member of the stats: present only when the total or a component is below the bound (like
/// `recovery`, so a run that keeps its shape reports what it did before).
fn volume_loss(v: Option<&fymesher_core::decimate::VolumeReport>) -> fymesher_core::Result<Option<serde_json::Value>> {
    let lost = v.filter(|v| v.below(fymesher_core::decimate::RECOVERY_MIN_VOLUME_RATIO));
    Ok(lost.map(serde_json::to_value).transpose()?)
}

// Open sheets legitimately show backs. Keep the default report sparse, but
// include measured zeroes when the user explicitly requested the guard.
fn warn_folds(closed_input: bool, share: f64) -> bool {
    closed_input && share >= 0.01
}

#[test]
fn decimate_fold_warning_starts_at_one_percent() {
    assert!(!warn_folds(true, 0.009999));
    assert!(warn_folds(true, 0.01));
    assert!(!warn_folds(false, 0.5));
}

fn report_folds(j: &mut serde_json::Value, mesh: &fymesher_core::TriMesh, closed_input: bool, guarded: bool) {
    if !closed_input && !guarded { return; }
    if let Some(share) = fymesher_core::decimate::visible_backface_share(mesh) {
        if guarded || share > 0.0 {
            j["visible_backface_share"] = json!(share);
        }
        if warn_folds(closed_input, share) {
            eprintln!("warning: decimate: {:.2}% of visible samples face backwards; check for folds or reversed winding", 100.0 * share);
        }
    }
}

fn run(cli: Cli) -> fymesher_core::Result<serde_json::Value> {
    // FYM-FIX329: what the loaders dropped or changed is said for every command that did not say it itself; the
    // measurement tools (bench, bench-score) say nothing
    let quiet = matches!(cli.cmd, Cmd::Bench { .. } | Cmd::BenchScore(_));
    let out = run_cmd(cli);
    if quiet {
        fymesher_core::io::take_load_notes();
    } else {
        say_load_notes();
    }
    out
}

fn run_cmd(cli: Cli) -> fymesher_core::Result<serde_json::Value> {
    Ok(match cli.cmd {
        Cmd::Info { input, weld } => {
            // `load` split in two: the faces the weld drops are the difference across it
            let raw = fymesher_core::io::load_checked(&input, reg())?;
            let faces_in = raw.n_faces();
            let m = drivers::load::weld(raw, if weld > 0.0 { Weld::Tol(weld) } else { Weld::Exact })?;
            let mut topology = serde_json::to_value(fymesher_core::topology_report(&m))?;
            if faces_in > m.n_faces() {
                // omitted when 0, so the output for a mesh that loses nothing is unchanged
                topology["dropped_degenerate_faces"] = (faces_in - m.n_faces()).into();
            }
            json!({"input": ps(&input), "topology": topology, "quality": metrics::quality(&m),
                   "bbox_diag": m.bbox_diag(), "area": m.area(), "watertight": fymesher_core::watertight::topo_summary(&m)})
        }
        Cmd::Features { input, angle, weld, mode, params, dump, guides, length_per_area } => {
            let vp = voting_params("--params", params.as_deref())?;
            if let Some(d) = &dump {
                check_output_dir_of(d)?;
                let ins: Vec<&std::path::Path> = [Some(input.as_path()), guides.as_deref()].into_iter().flatten().collect();
                refuse_overwrite(&ins, d)?;
            }
            let m = if weld < 0.0 { load_raw(&input)? } else { load(&input, weld)? };
            let g = guides.as_ref().map(|p| load_guides(p)).transpose()?;
            let t0 = std::time::Instant::now();
            let fs = match mode.as_str() {
                "dihedral" => fymesher_core::detect_features(&m, angle),
                "voting" => fymesher_core::features::detect_features_voting(&m, &vp, g.as_ref()),
                f => return Err(fymesher_core::Error::Invalid(format!("mode {f}: dihedral | voting"))),
            };
            let secs = t0.elapsed().as_secs_f64();
            if let Some(d) = &dump {
                let mut e: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
                e.sort_unstable();
                write_file(d, serde_json::to_string(&json!({"input": ps(&input), "mode": mode, "edges": e}))?)?;
            }
            let mut j = json!({"input": ps(&input), "mode": mode, "angle_deg": angle, "params": params, "faces": m.n_faces(),
                   "feature_edges": fs.edges.len(), "corners": fs.n_corners(), "seconds": secs,
                   "feature_length": fymesher_core::features::feature_length(&m, &fs)});
            // opt-in: the default output is pinned byte for byte by legacy_golden
            if length_per_area {
                j["feature_length_per_sqrt_area"] = fymesher_core::features::feature_length_per_sqrt_area(&m, &fs).into();
            }
            j
        }
        Cmd::Field { input, out, predecimate, weld, features, feature_angle, feature_params, params, guides, thin_bands, thin_min_edges, parallel_nms, allow_open } => {
            let t0 = std::time::Instant::now();
            let vp_checked = voting_params("--feature-params", feature_params.as_deref())?;
            let fp_checked: fymesher_core::field::FieldParams = match &params {
                Some(s) => parse_json("--params", s)?,
                None => Default::default(),
            };
            bounds::check_params("--params", &fp_checked)?;
            let m = if weld < 0.0 { load_raw(&input)? } else { load(&input, weld)? };
            // exactly the files this run writes (work.glb only when pre-decimating), never an input
            let ins: Vec<&std::path::Path> = [Some(input.as_path()), guides.as_deref()].into_iter().flatten().collect();
            let mut writes = vec!["features.json", "field_dirs.f32", "singularities.json", "field_report.json"];
            if predecimate.is_some() {
                writes.push("work.glb");
            }
            for f in writes {
                refuse_overwrite(&ins, &out.join(f))?;
            }
            make_dir(&out)?;
            // FYM-F1 (review LC3): work.glb is a written mesh, so it gets the WATERTIGHT RULE post-condition too
            let wt_in = predecimate.is_some().then(|| fymesher_core::watertight::topo_summary(&m));
            let wt_work: std::cell::Cell<Option<fymesher_core::watertight::WatertightCheck>> = std::cell::Cell::new(None);
            let chain = drivers::field::FieldChain { predecimate, features: &features, feature_angle, thin_bands, thin_min_edges, parallel_nms };
            let src = drivers::field::FieldSources {
                save_work: Box::new(|m: &fymesher_core::TriMesh| {
                    save_mesh(&out.join("work.glb"), m)?;
                    warn_dropped_attributes(&input);
                    if let Some(wi) = &wt_in {
                        wt_work.set(Some(fymesher_core::watertight::watertight_check(wi, m, false)));
                    }
                    Ok(())
                }),
                guides: Box::new(|| guides.as_ref().map(|p| load_guides(p)).transpose()),
                voting: Box::new(move || Ok(vp_checked)),
                params: Box::new(move || Ok(fp_checked)),
            };
            let r = drivers::field_chain(m, &chain, t0, src)?;
            let (m, fs, cf, rep, fp) = (&r.mesh, &r.features, &r.field, &r.report, &r.params);
            let pre = r.predecimate.as_ref().map(|(pinch, st)| json!({"pinch_vertices_split": pinch, "stats": st}));
            let (t_pre, t_feat, feature_edges_raw, thinned, par_dropped) =
                (r.seconds_predecimate, r.seconds_features, r.feature_edges_before_thinning, r.thin_bands_removed, r.parallel_dropped);
            let mut e: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
            e.sort_unstable();
            fymesher_core::progress::stage("write");
            write_file(out.join("features.json"), serde_json::to_string(&json!({"edges": e}))?)?;
            let dirs: Vec<u8> = cf.directions().iter().flat_map(|d| d.iter().flat_map(|&x| (x as f32).to_le_bytes())).collect();
            write_file(out.join("field_dirs.f32"), dirs)?;
            write_file(out.join("singularities.json"), serde_json::to_string(&json!({"singularities": cf.singularities
                .iter().map(|&(v, i)| json!({"vertex": v, "index4": i, "position": m.positions[v as usize]})).collect::<Vec<_>>()}))?)?;
            let full = json!({"input": ps(&input), "faces": m.n_faces(), "predecimate": pre, "seconds_predecimate": t_pre,
                "features": features, "feature_edges": fs.edges.len(), "feature_edges_before_thinning": feature_edges_raw,
                "thin_bands_removed": thinned, "parallel_dropped": par_dropped, "seconds_features": t_feat, "params": fp, "report": rep,
                "seconds_total": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb()});
            write_file(out.join("field_report.json"), serde_json::to_string_pretty(&full)?)?;
            let mut j = json!({"faces": m.n_faces(), "feature_edges": fs.edges.len(), "singularities": rep.singularities,
                   "euler": rep.euler, "euler_min": rep.euler_min_singularities, "align_raw_mean": rep.align_raw.mean_deg,
                   "align_raw_max": rep.align_raw.max_deg, "align_chord_max": rep.align_chord.max_deg,
                   "solve_seconds": rep.seconds_total, "seconds_total": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb()});
            if let Some(c) = wt_work.get() {
                watertight_post(&mut j, &c, allow_open);
            }
            j
        }
        Cmd::Decimate { input, output, target_faces, crease_deg, crease_weight, max_normal_turn_deg, stall_recovery, guard_folds, keep_components, work, weights, controls, allow_open, allow_over_budget, allow_volume_loss, pre } => {
            let t0 = std::time::Instant::now();
            let stall_recovery = stall_recovery == "on";
            // FYM-DC1: the QEM settings this run used (plain / --weights / --controls paths)
            let mut qem = json!({"crease_deg": crease_deg, "crease_weight": crease_weight,
                             "max_normal_turn_deg": max_normal_turn_deg, "stall_recovery": stall_recovery});
            if guard_folds { qem["guard_folds"] = json!(true); }
            if keep_components {
                // FYM-DC3: the guard lives in plain QEM (strict pass 1 since DC3f, and the stall recovery); refuse every mode it would not cover
                let other = if work.is_some() {
                    Some("--work")
                } else if weights.is_some() {
                    Some("--weights")
                } else if controls.is_some() {
                    Some("--controls")
                } else if !pre.off() {
                    Some("--prepass")
                } else if !stall_recovery {
                    Some("--stall-recovery off")
                } else {
                    None
                };
                if let Some(o) = other {
                    return Err(invalid(format!("--keep-components works with plain QEM and --stall-recovery on only (not with {o})")));
                }
                // FYM-DC3g (GPT-DC3fr finding 3): the diagnostic collapse trace is written during the QEM, before the
                // output check; a trace path naming the output (or the input) would leave a file there even when the
                // output is refused. Refuse the alias before any I/O. FYM-DC3i (GPT-DC3runv): fail closed when the
                // destination of the trace or of the output cannot be established (too many links, a loop, an
                // unresolvable directory): there `same_path` falls back to text equality, which a long chain defeats.
                if let Some(t) = std::env::var_os("FYMESHER_DECIMATE_TRACE").map(std::path::PathBuf::from) {
                    for (what, p) in [("FYMESHER_DECIMATE_TRACE", &t), ("-o", &output)] {
                        if write_target(p).is_none() {
                            return Err(invalid(format!(
                                "--keep-components: cannot establish which file {what} '{}' names (a symlink chain longer than 40 or a loop, or a directory that does not resolve); with FYMESHER_DECIMATE_TRACE set the trace and the output must be provably distinct files",
                                p.display()
                            )));
                        }
                    }
                    for (what, p) in [("-o", &output), ("the input", &input)] {
                        if same_path(&t, p) {
                            return Err(invalid(format!(
                                "--keep-components: FYMESHER_DECIMATE_TRACE '{}' names the same file as {what} '{}' (the trace would be written there even when the output is refused)",
                                t.display(),
                                p.display()
                            )));
                        }
                    }
                }
                qem["keep_components"] = json!(true);
            }
            if !pre.off() && (weights.is_some() || controls.is_some() || work.is_some()) {
                return Err(invalid("--prepass works with plain QEM only (not with --weights / --controls / --work: their vertex ids and fairing need the full mesh)".into()));
            }
            if weights.is_some() || controls.is_some() {
                check_output(&output)?;
                let wf = match &weights {
                    Some(wp) => load_decimate_weights(wp)?,
                    None => DecimateWeightsFile { face_weights: None, locked: None, crease_edges: None },
                };
                let ctl = controls.as_deref().map(load_decimate_controls).transpose()?;
                let side: Vec<&std::path::Path> = [Some(input.as_path()), weights.as_deref(), controls.as_deref()].into_iter().flatten().collect();
                refuse_overwrite(&side, &output)?;
                let (mut m, vmap) = drivers::load::load_exact_with_vertex_map(&input, reg())?;
                let ctl = match (&ctl, &controls) {
                    (Some(c), Some(cp)) => {
                        Some(c.remap_and_validate(&format!("--controls '{}'", cp.display()), &vmap, &m)?)
                    }
                    _ => None,
                };
                let who_w = weights
                    .as_deref()
                    .map(|p| format!("--weights '{}'", p.display()))
                    .unwrap_or_else(|| "--weights".to_string());
                let locked = match wf.locked {
                    Some(lk) => {
                        if lk.len() != vmap.len() {
                            return Err(invalid(format!(
                                "{who_w}: locked length {} != input file vertices {}",
                                lk.len(),
                                vmap.len()
                            )));
                        }
                        let mut out_lk = vec![false; m.n_verts()];
                        for (i, &flag) in lk.iter().enumerate() {
                            if flag {
                                let lv = vmap.resolve(&who_w, &format!("locked[{i}]"), i as u32)?;
                                out_lk[lv as usize] = true;
                            }
                        }
                        Some(out_lk)
                    }
                    None => None,
                };
                let crease_edges = match wf.crease_edges {
                    Some(edges) => {
                        let mut set = std::collections::HashSet::with_capacity(edges.len());
                        for (idx, [u, v]) in edges.into_iter().enumerate() {
                            if u == v {
                                return Err(invalid(format!(
                                    "{who_w}: crease_edges[{idx}] = [{u}, {v}] needs two different vertices"
                                )));
                            }
                            let lu = vmap.resolve(&who_w, &format!("crease_edges[{idx}] vertex"), u)?;
                            let lv = vmap.resolve(&who_w, &format!("crease_edges[{idx}] vertex"), v)?;
                            if lu == lv {
                                return Err(invalid(format!(
                                    "{who_w}: crease_edges[{idx}] = [{u}, {v}] collapses to one vertex after exact weld"
                                )));
                            }
                            set.insert(if lu < lv { (lu, lv) } else { (lv, lu) });
                        }
                        Some(set)
                    }
                    None => None,
                };
                // Only split pinch vertices when vertex-indexed inputs are absent; split_pinch_vertices keeps face order.
                let wt_in = fymesher_core::watertight::topo_summary(&m);
                let pinch = if locked.is_none() && crease_edges.is_none() && ctl.is_none() { m.split_pinch_vertices() } else { 0 };
                let dp = fymesher_core::decimate::DecimateParams {
                    target_faces,
                    crease_deg,
                    crease_weight,
                    max_normal_turn_deg,
                    stall_recovery,
                    guard_folds,
                    crease_edges,
                    face_weights: wf.face_weights,
                    locked,
                    controls: ctl,
                    zero_ties_by_length: true, // FYM-D3
                    report_volume: true,
                    volume_floor: volume_floor(allow_volume_loss),
                    ..Default::default()
                };
                let part_areas = drivers::decimate::PartAreas::of(&m);
                let (d, st, det) = fymesher_core::decimate::try_decimate_owned(m, &dp)?;
                fymesher_core::progress::stage("write");
                save_mesh(&output, &d)?;
                warn_dropped_attributes(&input);
                note_vanished(part_areas.vanished(&det.face_alive));
                note_pinch(pinch);
                let mut j = json!({"input": ps(&input), "output": ps(&output), "pinch_vertices_split": pinch, "stats": st, "qem": qem,
                                   "seconds": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb(),
                                   "topology": fymesher_core::topology_report(&d)});
                if let Some(v) = volume_loss(det.volume.as_ref())? {
                    j["stats"]["volume"] = v;
                }
                note_unbound_parts(j.get("stats"));
                // FYM-BH1: a stall above the budget x 1.1 exits 4 (the controls report says why; before: exit 0)
                let fallback = "stalled (no legal collapse left)";
                let mut why = budget::stop_reason_of(j.get("stats"), fallback);
                if let Some(rep) = det.controls {
                    if !rep.budget_reached {
                        eprintln!("note: {}", rep.message);
                        why = rep.message.clone();
                    }
                    j["controls"] = serde_json::to_value(&rep)?;
                }
                if let Some(drift) = decimate_volume_why(j.get("stats"), wt_in.closed(), d.n_faces(), target_faces) {
                    // keep what the controls / the error bound already said
                    why = if why == fallback { drift } else { format!("{why}; {drift}") };
                }
                watertight_post(&mut j, &fymesher_core::watertight::watertight_check(&wt_in, &d, false), allow_open);
                report_folds(&mut j, &d, wt_in.closed(), guard_folds);
                let miss = decimate_miss(j.get("stats"), d.n_faces(), target_faces, why);
                budget::post(&mut j, miss.as_slice(), allow_over_budget);
                return Ok(j);
            }
            let mode = match work {
                Some(w) => {
                    let wp: fymesher_core::decimate::WorkParams = parse_json("--work", &w)?;
                    bounds::check_params("--work", &wp)?;
                    drivers::decimate::DecimateMode::Work(wp)
                }
                None => drivers::decimate::DecimateMode::Plain { crease_deg, crease_weight, max_normal_turn_deg, stall_recovery, guard_folds, volume_floor: None, volume_scale: None },
            };
            check_output(&output)?;
            refuse_overwrite(&[&input], &output)?;
            let t_load = std::time::Instant::now();
            let m = load(&input, 0.0)?;
            let seconds_load = t_load.elapsed().as_secs_f64();
            let wt_in = fymesher_core::watertight::topo_summary(&m);
            // FYM-FIX303: the pre-pass and the working copy do not keep the components apart: compare the whole meshes
            let whole_in = (wt_in.closed() && (!pre.off() || matches!(mode, drivers::decimate::DecimateMode::Work(_))))
                .then(|| fymesher_core::decimate::closed_volume(&m));
            // FYM-FIX319 / FIX333: the bound is on each INPUT part's volume: after a pre-pass, say per face what is left
            let floor = volume_floor(allow_volume_loss);
            let (m, pre_rep, scale) = pre.apply_for_with("decimate.prepass", m, target_faces, wt_in.watertight, |input, reduced, rep| {
                floor.map(|r| fymesher_core::decimate::prepass_volume_scale(input, reduced, rep.max_vertex_shift, r))
            })?;
            let mut mode = mode;
            if let drivers::decimate::DecimateMode::Plain { volume_floor, volume_scale, .. } = &mut mode {
                *volume_floor = floor;
                if let Some(Some((s, lost))) = scale {
                    if lost > 0 {
                        eprintln!("note: decimate: the pre-pass alone takes {lost} closed part(s) below 80 % of their volume (or opens or removes them)");
                    }
                    *volume_scale = Some(s);
                }
            }
            let t_qem = std::time::Instant::now();
            let (r, parts) = if keep_components {
                // FYM-DC3f: the output check runs at the precision the writer stores (OBJ: f64 exactly; GLB: f32)
                let f32_out = !output.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("obj"));
                let (r, parts, chk) = drivers::decimate::decimate_keep_components_bounded(m, target_faces, crease_deg, crease_weight, max_normal_turn_deg, f32_out, floor)
                    .map_err(|e| match e {
                        fymesher_core::Error::Invalid(msg) => invalid(format!("--keep-components: {msg}")),
                        other => other,
                    })?;
                (r, Some((parts, chk)))
            } else {
                (drivers::decimate(m, target_faces, mode), None)
            };
            let seconds_qem = t_qem.elapsed().as_secs_f64();
            let (d, pinch) = (&r.mesh, r.pinch_vertices_split);
            fymesher_core::progress::stage("write");
            save_mesh(&output, d)?;
            warn_dropped_attributes(&input);
            note_vanished(r.vanished);
            note_pinch(pinch);
            if let drivers::decimate::DecimateRun::Work { stats, .. } = &r.run {
                if stats.confetti_faces_dropped > 0 {
                    eprintln!("note: decimate: --work dropped {} face(s) of small components (confetti_faces)", stats.confetti_faces_dropped);
                }
            }
            let mut j = match &r.run {
                drivers::decimate::DecimateRun::Work { params: wp, stats: st } => {
                    json!({"input": ps(&input), "output": ps(&output), "pinch_vertices_split": pinch, "work_params": wp, "work": st,
                           "seconds": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb(),
                           "topology": fymesher_core::topology_report(d)})
                }
                drivers::decimate::DecimateRun::Plain(st) => {
                    json!({"input": ps(&input), "output": ps(&output), "pinch_vertices_split": pinch, "stats": st, "qem": qem,
                           "seconds": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb(),
                           "topology": fymesher_core::topology_report(d)})
                }
            };
            report_folds(&mut j, d, wt_in.closed(), guard_folds);
            let whole = whole_in.filter(|&v| v > 0.0 && (pre_rep.is_some() || matches!(r.run, drivers::decimate::DecimateRun::Work { .. })));
            let volume = match whole {
                Some(v0) => Some(fymesher_core::decimate::closed_volume(d) / v0)
                    .filter(|&r| r < fymesher_core::decimate::RECOVERY_MIN_VOLUME_RATIO)
                    .map(|r| json!({"ratio": r})),
                // an open input through the pre-pass: its components are the pre-pass mesh's, nothing to compare with
                None if pre_rep.is_some() => None,
                None => volume_loss(r.volume.as_ref())?,
            };
            if let Some(v) = volume {
                let key = if j.get("work").is_some() { "work" } else { "stats" };
                j[key]["volume"] = v;
            }
            note_unbound_parts(j.get("stats"));
            let stopped = j.pointer("/stats/volume_floor").is_some();
            if let Some((parts, chk)) = parts {
                let faces_out = d.n_faces();
                let met = faces_out <= target_faces;
                if !met && !stopped {
                    eprintln!(
                        "note: --keep-components: target_faces {target_faces} not reached: {faces_out} faces remain ({} of {} closed parts kept, {} collapses refused because they would delete a part)",
                        parts.closed_parts_out, parts.closed_parts_in, parts.refused_empties_part
                    );
                }
                let mut kc = serde_json::to_value(&parts)?;
                kc["target_faces"] = json!(target_faces);
                kc["faces_out"] = json!(faces_out);
                kc["target_met"] = json!(met);
                kc["output_check"] = serde_json::to_value(&chk)?;
                j["keep_components"] = kc;
            }
            if pre.report(&pre_rep) {
                j["prepass"] = pre.json(&pre_rep, "the QEM ran on the pre-pass result; watertight_check compares the output with the ORIGINAL input");
                j["prepass"]["seconds_load"] = json!(seconds_load);
                j["prepass"]["seconds_qem"] = json!(seconds_qem);
            }
            watertight_post(&mut j, &fymesher_core::watertight::watertight_check(&wt_in, d, false), allow_open);
            let st = j.get("stats").or_else(|| j.get("work"));
            let mut why = budget::stop_reason_of(st, "stalled (no legal collapse left)");
            if let Some(drift) = decimate_volume_why(st, wt_in.closed(), d.n_faces(), target_faces) {
                why = drift;
            }
            let miss = decimate_miss(j.get("stats"), d.n_faces(), target_faces, why);
            budget::post(&mut j, miss.as_slice(), allow_over_budget);
            j
        }
        Cmd::Remesh { input, output, target_edge, target_faces, target_rel, iterations, feature_angle, guides, weld, mode, features, predecimate, budget_iterations, guarded, no_repair, backend, allow_open, allow_over_budget } => {
            if mode == "quad" || mode == "quad-dominant" {
                let ext = output.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
                if matches!(ext.as_deref(), Some("obj" | "glb" | "gltf" | "ply" | "stl" | "fbx" | "usd" | "usdz")) {
                    return Err(fymesher_core::Error::Invalid("quad mode writes a directory of LOD meshes: pass -o <dir> (no extension)".into()));
                }
                let b = target_faces.ok_or_else(|| fymesher_core::Error::Invalid("--mode quad needs --target-faces (triangles)".into()))?;
                // a flag counts as passed when the user typed it, even with its default value
                let mut ignored: Vec<&str> = Vec::new();
                if target_edge.is_some() { ignored.push("--target-edge"); }
                if target_rel.is_some() { ignored.push("--target-rel"); }
                if weld.is_some() { ignored.push("--weld"); }
                if feature_angle.is_some() { ignored.push("--feature-angle"); }
                if iterations.is_some() { ignored.push("--iterations"); }
                if features.is_some() { ignored.push("--features"); }
                if predecimate.is_some() { ignored.push("--predecimate"); }
                if budget_iterations.is_some() { ignored.push("--budget-iterations"); }
                if guarded { ignored.push("--guarded"); }
                if no_repair { ignored.push("--no-repair"); }
                if !ignored.is_empty() {
                    eprintln!("warning: {} ignored in quad mode", ignored.join(", "));
                }
                if backend == "route-b" {
                    if let Some(gp) = guides.as_deref() {
                        match fymesher_core::io::check_regular_file("guides file", gp) {
                            Ok(_) => {}
                            Err(fymesher_core::Error::Invalid(ref m)) if m.ends_with(" not found") => {}
                            Err(e) => return Err(e),
                        }
                        eprintln!("warning: --guides is not used with --backend route-b (route A only)");
                    }
                }
                let dir = output.clone(); // as given: mesh extensions were rejected above, any other dotted name is the directory name
                let (used, unread) = if backend == "route-a" { (guides.as_deref(), None) } else { (None, guides.as_deref()) };
                let report = run_quad(&input, &dir, &[b], "--target-faces", &mode, &backend, None, None, None, used, unread, allow_open, allow_over_budget, None)?;
                return Ok(report);
            }
            if mode != "tri" {
                return Err(fymesher_core::Error::Invalid(format!("mode {mode}: tri | quad | quad-dominant")));
            }
            // FYM-RM1: --guarded = the guarded budget remesh (FYM-D2's `builtin:remesh-budget` settings with the CLI's 10
            // passes); opt-in because it is not better at equal faces on every measured cell (docs/research/rm1)
            if guarded && target_faces.is_none() {
                return Err(invalid("--guarded needs --target-faces (it is the face-budget remesh)".to_string()));
            }
            let budget_mode = guarded;
            let (weld, iterations) = (weld.unwrap_or(0.0), iterations.unwrap_or(10));
            let (feature_angle_opt, features_opt) = (feature_angle, features);
            let (feature_angle, budget_iterations, features) = if budget_mode {
                (feature_angle_opt.unwrap_or(40.0), budget_iterations.unwrap_or(5), features_opt.clone().unwrap_or_else(|| "dihedral".to_string()))
            } else {
                (feature_angle_opt.unwrap_or(35.0), budget_iterations.unwrap_or(3), features_opt.clone().unwrap_or_else(|| "voting".to_string()))
            };
            let t_all = std::time::Instant::now();
            check_output(&output)?;
            let ins: Vec<&std::path::Path> = [Some(input.as_path()), guides.as_deref()].into_iter().flatten().collect();
            refuse_overwrite(&ins, &output)?;
            let m_in = load(&input, weld)?;
            let wt_in = fymesher_core::watertight::topo_summary(&m_in);
            // the default edge (--target-rel 0.01) is checked like a typed one
            let default_rel = (target_edge.is_none() && target_faces.is_none() && target_rel.is_none()).then_some(0.01);
            check_remesh_size(&m_in, target_faces, target_edge, target_rel.or(default_rel), default_rel.is_some())?;
            let mut budget = drivers::remesh::RemeshBudget { target_edge, target_faces, target_rel, iterations, feature_angle,
                features: features.clone(), predecimate, budget_iterations,
                // FYM-RM1f: the input repair is part of the opt-in guarded path only; the default keeps the pre-RM1
                // refusal (exit 2) of non-manifold / inconsistent / degenerate input
                repair_input: budget_mode && !no_repair, ..Default::default() };
            if budget_mode {
                budget.guarded = true;
                budget.smoothing = Some(0.5);
                budget.max_normal_turn_deg = Some(60.0);
                budget.min_angle_deg = 5.0;
                budget.qem_trim = true;
                budget.orientation_guard = true;
            }
            let (r, budget_recovery) = if budget_mode {
                (
                    drivers::remesh_budgeted(m_in, &budget, || guides.as_ref().map(|p| load_guides(p)).transpose(), &|s| eprintln!("{s}"))?,
                    None,
                )
            } else {
                let rec_features = features_opt.as_deref().unwrap_or("dihedral");
                let rec_angle = feature_angle_opt.unwrap_or(40.0);
                drivers::remesh::remesh_budgeted_with_recovery(
                    m_in,
                    &budget,
                    (rec_features, rec_angle),
                    Some(wt_in.watertight),
                    || guides.as_ref().map(|p| load_guides(p)).transpose(),
                    &|s| eprintln!("{s}"),
                )?
            };
            let out = &r.mesh;
            if let Some(rec) = &budget_recovery {
                let tf = target_faces.unwrap_or(0);
                // why the recovery ran
                let cause = match rec.legacy_flattened {
                    Some(f) if rec.legacy_faces <= budget::limit(tf, budget::DEFAULT_TOL) => format!(
                        "legacy remesh flattened {} part(s) holding {:.1} % of the input surface area",
                        f.count,
                        100.0 * f.area_share
                    ),
                    _ => format!("legacy remesh ended over budget ({} faces for target {tf})", rec.legacy_faces),
                };
                let retired_share = if rec.components_retired > 0 {
                    format!(", {:.1} % of the input surface area", 100.0 * rec.retired_area_share)
                } else {
                    String::new()
                };
                if rec.adopted {
                    let trim_note = if rec.qem_trimmed { ", QEM trim" } else { "" };
                    let out_faces = out.n_faces();
                    let verb = if out_faces <= budget::limit(tf, budget::DEFAULT_TOL) { "recovered" } else { "reduced" };
                    eprintln!(
                        "note: {cause}; {verb} with {} (scale-aware feature filter, sub-resolution component retirement, bracketed controller{trim_note}; features={}, feature_angle={}): {} -> {} faces ({} component(s) retired{retired_share})",
                        rec.kind, rec.features, rec.feature_angle, rec.legacy_faces, out_faces, rec.components_retired
                    );
                } else {
                    let reason = rec.rejected_reason.as_deref().unwrap_or("not adopted");
                    eprintln!(
                        "note: {cause}; attempted {} (features={}, feature_angle={}) but kept legacy output: {reason}",
                        rec.kind, rec.features, rec.feature_angle
                    );
                }
            }
            fymesher_core::progress::stage("write");
            save_mesh(&output, out)?;
            warn_dropped_attributes(&input);
            let mut j = json!({"input": ps(&input), "output": ps(&output), "target_edge": r.target_edge, "seconds": r.seconds, "seconds_total": t_all.elapsed().as_secs_f64(),
                   "peak_rss_mb": peak_rss_mb(), "features": features, "pinch_vertices_split": r.pinch_vertices_split, "budget_runs": r.budget_runs,
                   "predecimate": r.predecimate, "stats": r.stats,
                   "topology": fymesher_core::topology_report(out),
                   "quality": metrics::quality(out), "distance_to_input": r.distance_to_input});
            // new members only where the run differs from the pre-RM1 one (a clean input without --guarded keeps the
            // pre-RM1 report bytes)
            if budget_mode {
                j["pipeline"] = json!("guarded-budget");
                j["components_retired"] = json!(r.components_retired);
                j["qem_trimmed"] = json!(r.qem_trimmed);
            }
            if budget_mode || r.repair.is_some() {
                j["repair"] = json!(r.repair);
            }
            if let Some(rec) = &budget_recovery {
                j["budget_recovery"] = json!(rec);
            }
            // FYM-FIX312: parts that came out flat are never silent; above the limit the run exits 4 (no flag accepts
            // it). An adopted recovery has already named the parts it retired.
            let retired_only = |f: &drivers::remesh::FlattenedParts| {
                f.named_by_retirement() && budget_recovery.as_ref().is_some_and(|rec| rec.adopted)
            };
            if let Some(f) = r.flattened.filter(|f| !retired_only(f)) {
                j["flattened_parts"] = json!(f);
                let what = format!(
                    "{} of {} input part(s) came out flat or missing, holding {:.1} % of the input surface area",
                    f.count,
                    f.input_parts,
                    100.0 * f.area_share
                );
                if f.refused() {
                    eprintln!(
                        "fymesher: {what} (limit {:.0} %; exit {}; the output IS written; pass --guarded or raise --target-faces)",
                        100.0 * drivers::remesh::RECOVERY_MAX_RETIRED_AREA_SHARE,
                        budget::EXIT_BUDGET_MISSED
                    );
                    budget::BUDGET_MISSED.store(true, std::sync::atomic::Ordering::SeqCst);
                } else {
                    eprintln!("note: {what}");
                }
            }
            // FYM-FIX331: a part that lost more than a tenth of its area is named with its ratio
            let shrunk = drivers::remesh::shrunk_notes(&r.shrunk);
            if !shrunk.is_empty() {
                let notes: Vec<String> = shrunk.iter().map(|n| format!("remesh: {n}")).collect();
                for n in &notes {
                    eprintln!("note: {n}");
                }
                j["notes"] = json!(notes);
                j["shrunk_parts"] = json!(r.shrunk);
            }
            // FYM-RM1h: arm the orientation exit 3 before the watertight and budget lines are printed, so their advice
            // can say that their flags do not clear it (the stderr order and the report are unchanged)
            if budget_mode && r.orientation.as_ref().is_some_and(|oc| oc.failed()) {
                ORIENTATION_BROKEN.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            watertight_post(&mut j, &fymesher_core::watertight::watertight_check(&wt_in, out, false), allow_open);
            // FYM-RM1f: --guarded does not accept a closed shell whose orientation changed (a new inside-out shell,
            // exposed or nested, or a flipped cavity; FYM-RM1h: a former cavity left exposed, or a lineage that cannot
            // be decided): exit 3, the output IS written (no flag accepts it)
            if budget_mode {
                if let Some(oc) = &r.orientation {
                    j["orientation_check"] = json!(oc);
                    if oc.failed() {
                        eprintln!(
                            "fymesher: orientation check failed: {} closed shell(s) came out inside-out from an outward source shell, {} negative source shell(s) came out positive, {} enclosed negative source shell(s) came out exposed, {} shell(s) of ambiguous lineage (exit 3; the output IS written; no flag accepts it; see orientation_check)",
                            oc.new_inside_out, oc.flipped_negative_source, oc.exposed_negative_source, oc.ambiguous_lineage
                        );
                    }
                }
            }
            // FYM-BH1: --target-faces is "within 10 %" (budget_runs); above budget x 1.1 after the re-runs exits 4
            if let Some(tf) = target_faces {
                let reruns = r.budget_runs.len().saturating_sub(1);
                let legacy_why = || {
                    let fe = r.stats.feature_edges_out;
                    let n_comp = j["topology"]["components"].as_u64().unwrap_or(1);
                    match (fe > 0, n_comp > 1) {
                        (true, true) => format!(
                            "{reruns} budget re-run(s) did not bring the face count within 10 % \
                             ({fe} feature/boundary edges and {n_comp} components kept; \
                             pass --guarded to filter sub-scale features and retire sub-resolution components)"
                        ),
                        (true, false) => format!(
                            "{reruns} budget re-run(s) did not bring the face count within 10 % \
                             ({fe} feature/boundary edges kept; \
                             pass --guarded to filter sub-scale features)"
                        ),
                        (false, true) => format!(
                            "{reruns} budget re-run(s) did not bring the face count within 10 % \
                             ({n_comp} components kept; \
                             pass --guarded to retire sub-resolution components)"
                        ),
                        (false, false) => format!(
                            "{reruns} budget re-run(s) did not bring the face count within 10 % \
                             (pass --guarded for the bracketed budget controller and QEM trim)"
                        ),
                    }
                };
                let why = match (budget_mode, &budget_recovery) {
                    (false, Some(rec)) if rec.adopted => {
                        let trim_note = if rec.qem_trimmed { ", QEM trim" } else { "" };
                        format!(
                            "legacy loop ({} faces) missed; {} (features={}, feature_angle={}, {reruns} re-run(s){trim_note}, {} component(s) retired) reduced to {} faces, still more than 10 % over",
                            rec.legacy_faces, rec.kind, rec.features, rec.feature_angle, rec.components_retired, out.n_faces()
                        )
                    }
                    (false, Some(rec)) => {
                        let reason = rec.rejected_reason.as_deref().unwrap_or("not adopted");
                        format!("{}; {} rejected ({reason})", legacy_why(), rec.kind)
                    }
                    (false, None) => legacy_why(),
                    (true, _) => format!("{reruns} budget re-run(s) did not bring the face count within 10 %"),
                };
                let miss = budget::check("output", out.n_faces(), tf, budget::DEFAULT_TOL, why);
                budget::post(&mut j, miss.as_slice(), allow_over_budget);
            }
            j
        }
        Cmd::Quad { input, out, budgets, mode, backend, params, rb_params, work, guides, allow_open, allow_over_budget, pre } => {
            let b: Vec<usize> = budgets.split(',').map(|x| x.trim().parse::<usize>()).collect::<Result<_, _>>()
                .map_err(|_| invalid(format!("--budgets '{budgets}': expected comma-separated positive integers, e.g. 5000,2000")))?;
            if b.is_empty() || b.contains(&0) {
                return Err(invalid(format!("--budgets '{budgets}': every budget must be >= 1")));
            }
            if b.len() > bounds::MAX_LODS {
                return Err(invalid(format!("--budgets '{budgets}': {} LODs, at most {} (each is a full LOD run)", b.len(), bounds::MAX_LODS)));
            }
            run_quad(&input, &out, &b, "--budgets", &mode, &backend, params.as_deref(), rb_params.as_deref(), work.as_deref(), guides.as_deref(), None, allow_open, allow_over_budget, Some(&pre))?
        }
        Cmd::GuideCheck { mesh, guides, surface, s0, params, report, lod } => {
            let gp: fymesher_core::quad::guided::GuideParams = match params {
                Some(s) => parse_json("--params", &s)?,
                None => Default::default(),
            };
            bounds::check_params("--params", &gp)?;
            if let (Some(k), None) = (lod, &report) {
                return Err(invalid(format!("--lod {k} needs --report (it picks the LOD of that report whose released loops are not required)")));
            }
            let mut g = load_guides(&guides)?;
            let mut rel: Vec<String> = Vec::new();
            if let Some(r) = report {
                let v: serde_json::Value = read_json("--report", &r)?;
                let gr = &v["report"]["guides"];
                if gr["symmetry_gate"]["applied"].as_bool() == Some(false) {
                    g.symmetry = None;
                }
                if let Some(k) = lod {
                    let n = v["report"]["lods"].as_array().map_or(0, |a| a.len());
                    if k >= n {
                        return Err(invalid(format!("--lod {k}: --report '{}' has {n} LODs", r.display())));
                    }
                    rel = v["report"]["lods"][k]["guides"]["released"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                }
            }
            let pm = load_poly(&mesh)?;
            let surf = load_raw(&surface)?;
            // the guide lines are resampled at a fraction of s0: a tiny s0 allocates without bound, one beyond the
            // surface overflows the sample index (from ~1e200)
            let diag = surf.bbox_diag();
            if !(S0_MIN_REL * diag..=S0_MAX_REL * diag).contains(&s0) {
                let (v, lo, hi) = (short_f64(s0), short_f64(S0_MIN_REL * diag), short_f64(S0_MAX_REL * diag));
                return Err(invalid(format!("--s0 {v} is outside {lo}..={hi} (1e-4 x .. 1e6 x the surface's bounding-box diagonal)")));
            }
            let c = fymesher_core::quad::guided::check_lod(&pm, &g, &surf, surf.bbox_diag(), s0, &gp, &rel);
            json!({"mesh": ps(&mesh), "guides": ps(&guides), "released": rel, "check": c})
        }
        Cmd::Dist { reference, candidate, samples, cand_bench_frame } => {
            let a = load(&reference, 0.0)?;
            let mut b = load(&candidate, 0.0)?;
            if let Some(f) = cand_bench_frame {
                let v: serde_json::Value = read_json("--cand-bench-frame", &f)?;
                apply_bench_frame(&mut b.positions, &v["frame"])?;
            }
            json!({"reference": ps(&reference), "candidate": ps(&candidate), "samples": samples,
                   "candidate_faces": b.n_faces(), "distance": metrics::dense_distance(&a, &b, samples),
                   "bbox_diag": a.bbox_diag(), "candidate_bbox": b.bbox()})
        }
        Cmd::MirrorAsym { mesh, axis, offset, samples } => {
            let m = load(&mesh, 0.0)?;
            let pl = fymesher_core::quad::guided::Plane { axis: match axis.as_str() { "x" => 0, "y" => 1, "z" => 2, _ => return Err(fymesher_core::Error::Invalid(format!("--axis {axis}: expected x|y|z"))) }, offset };
            let d = fymesher_core::quad::guided::mirror_asymmetry(&m, &pl, samples);
            let diag = m.bbox_diag();
            json!({"mesh": ps(&mesh), "axis": axis, "offset": offset, "samples": samples, "faces": m.n_faces(), "bbox_diag": diag,
                   "hausdorff_rel": d.hausdorff / diag, "distance": d})
        }
        Cmd::Score { reference, candidate, weld } => {
            let (a, b) = (load(&reference, weld)?, load(&candidate, weld)?);
            json!({"reference": ps(&reference), "candidate": ps(&candidate), "distance": metrics::distance(&a, &b),
                   "quality": metrics::quality(&b), "bbox_diag": a.bbox_diag()})
        }
        Cmd::Clean { input, output, report, params, allow_open, pre } => {
            let t0 = std::time::Instant::now();
            let mut weld_given = false;
            let mut p: fymesher_core::clean::CleanParams = match params {
                Some(s) => {
                    let v: serde_json::Value = parse_json("--params", &s)?;
                    weld_given = v.get("weld").is_some();
                    if let Err(e) = fymesher_core::clean::CleanParams::check_json(&v) {
                        return Err(invalid(format!("--params: {e}")));
                    }
                    parse_json("--params", &s)?
                }
                None => Default::default(),
            };
            bounds::check_params("--params", &p)?;
            if fymesher_core::fill::FillMode::parse(&p.fill).is_none() {
                return Err(invalid(format!("--params: fill must be one of minimal, refine, fair, got '{}'", p.fill)));
            }
            if !fymesher_core::clean::CLOSE_MODES.contains(&p.close.as_str()) {
                return Err(invalid(format!("--params: close must be one of outer, force, none, got '{}'", p.close)));
            }
            if let Err(e) = p.keeps_inner_parts() {
                return Err(invalid(format!("--params: {e}")));
            }
            check_output(&output)?;
            refuse_overwrite(&[&input], &output)?;
            if let Some(r) = &report {
                check_output_dir_of(r)?;
                refuse_overwrite(&[&input], r)?;
                if same_path(r, &output) {
                    return Err(invalid(format!("--report '{}' is the same file as -o '{}'", r.display(), output.display())));
                }
                fymesher_core::io::refuse_symlink_output(r)?;
            }
            // FYM-FIX318c: the retry snapshot goes beside the output when the temp directory is in memory
            fymesher_core::scratch_dir::set_output_dir(output.parent().unwrap_or(std::path::Path::new(".")));
            let raw = load_raw(&input)?; // unwelded: the clean welds on its own grid
            let load_notes = say_load_notes();
            // FYM-FIX211: the default weld cell is relative on a mesh whose bbox diagonal is below 1 (an absolute
            // 1e-6 collapses a small mesh); an explicit --params weld stays absolute
            if !weld_given && raw.n_verts() > 0 {
                let (lo, hi) = raw.bbox();
                let diag = (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt();
                if diag > 0.0 && diag < 1.0 {
                    p.weld *= diag;
                }
            }
            let wt_in = fymesher_core::watertight::topo_summary(&raw);
            let (raw, pre_rep) = pre.apply_for("clean.prepass", raw, 1, wt_in.watertight)?;
            let t_load = t0.elapsed().as_secs_f64();
            // FYM-FIX328b: warnings are kept for the summary's notes too
            let warned = std::cell::RefCell::new(Vec::new());
            let log = |s: &str| {
                eprintln!("[{:8.1}s] {s}", t0.elapsed().as_secs_f64());
                if s.starts_with("warning: ") {
                    warned.borrow_mut().push(s.to_string());
                }
            };
            let faces_in = raw.n_faces();
            let (out, rep) = fymesher_core::clean::clean_owned(raw, &p, &log);
            if faces_in > 0 && out.n_faces() == 0 {
                return Err(fymesher_core::Error::Topology(format!(
                    "clean removed all {faces_in} faces (weld {:e}); nothing written",
                    p.weld
                )));
            }
            fymesher_core::progress::stage("write");
            save_mesh(&output, &out)?;
            warn_dropped_attributes(&input);
            // FYM-FIX328: parts of the input of which nothing is left are named (the output is what it was)
            let parts_note = rep.parts_dropped.map(|d| d.note());
            if let Some(n) = &parts_note {
                eprintln!("note: {n}");
            }
            let topo = fymesher_core::topology_report(&out);
            let secs = t0.elapsed().as_secs_f64();
            let mut summary = json!({"input": ps(&input), "output": ps(&output), "load_seconds": t_load, "seconds": secs,
                "peak_rss_mb": peak_rss_mb(), "tris_in": rep.tris_in, "tris_out": rep.tris_out, "kept_share": rep.kept_share,
                "boundary_edges_after_drop": rep.boundary_edges_after_drop, "boundary_edges_final": rep.boundary_edges_final,
                "open_share_of_drop": rep.open_share_of_drop, "passes": rep.passes.len(),
                "dropped_per_pass": rep.passes.iter().map(|p| p.dropped).collect::<Vec<_>>(),
                "topology": topo});
            if let Some(d) = rep.parts_dropped {
                summary["parts_dropped"] = serde_json::to_value(d)?;
            }
            let notes: Vec<String> = load_notes.into_iter().chain(warned.into_inner()).chain(parts_note).collect();
            if !notes.is_empty() {
                summary["notes"] = json!(notes);
            }
            if pre.report(&pre_rep) {
                summary["prepass"] = pre.json(&pre_rep, "clean ran on the simplified pre-pass surface (vertices shifted up to error_bound), NOT the original input triangles: tris_in, kept_share, the per-pass counts, the boundary edges and topology describe that reduced surface (watertight_check.input_watertight still refers to the ORIGINAL input, while watertight_check.watertight checks the cleaned reduced output)");
            }
            watertight_post(&mut summary, &fymesher_core::watertight::watertight_check(&wt_in, &out, false), allow_open);
            if let Some(r) = report {
                let mut full = serde_json::to_value(&rep)?;
                full["summary"] = summary.clone();
                write_file(&r, serde_json::to_string_pretty(&full)?)?;
            }
            summary
        }
        Cmd::Visibility { input, dirs, seed, cone, views, ground_z, eps, weld, scores, glb, output, allow_open, pre } => {
            // FYM-P5: auto by default only for the hidden-share report (the measured answer); per-face outputs keep the
            // input's faces unless --prepass is given
            let mut pre = pre;
            pre.default_auto = scores.is_none() && glb.is_none() && output.is_none();
            let j = run_visibility(&input, dirs, seed, cone.as_deref(), views.as_deref(), ground_z, eps, weld, scores.as_deref(), glb.as_deref(), output.as_deref(), allow_open, &pre)?;
            if output.is_some() || glb.is_some() {
                warn_dropped_attributes(&input);
            }
            j
        }
        Cmd::ValidateGuides { guides } => {
            let g = load_guides(&guides)?;
            json!({"guides": ps(&guides), "valid": true, "strokes": g.strokes.len(), "loops": g.loops.len(),
                   "density": g.density.len(), "poles": g.poles.len(), "symmetry": g.symmetry.is_some()})
        }
        Cmd::BenchScore(a) => bench_score::run(a)?,
        Cmd::Bench { config, dry_run, only, out } => {
            // bench reports serialise its paths as JSON strings (bench.rs): refuse non-UTF-8 CLI paths up front
            for (flag, p) in [("config", Some(&config)), ("--out", out.as_ref())] {
                if let Some(p) = p.filter(|p| p.to_str().is_none()) {
                    return Err(invalid(format!("bench {flag} '{}': the path must be valid UTF-8", p.display())));
                }
            }
            bench::run_bench(&config, dry_run, only.as_deref(), out.as_deref())?
        }
        Cmd::Diagnose(a) => diagnose_cmd::run(a)?,
        Cmd::Voxel(a) => voxel_cmd::run(a)?,
        Cmd::Uv(a) => uv_cmd::run(a)?,
        Cmd::Bake(a) => bake_cmd::run(a)?,
        Cmd::Modules(a) => router_cmd::run_modules(a)?,
        Cmd::Recipes(a) => router_cmd::run_recipes(a)?,
        Cmd::Run(a) => router_cmd::run_exec(a)?,
    })
}

/// Remesh face budget: `--target-faces`, or the faces a `--target-edge` / `--target-rel` asks for on the input's
/// area, at most bounds::max_faces(input faces). Checked on the loaded input, before any remesh allocation.
fn check_remesh_size(m: &fymesher_core::TriMesh, target_faces: Option<usize>, target_edge: Option<f64>, target_rel: Option<f64>, rel_is_default: bool)
    -> fymesher_core::Result<()> {
    let n_in = m.n_faces();
    if let Some(t) = target_faces {
        bounds::check_faces("--target-faces", t, n_in)?;
    }
    let (lmin, diag) = (bounds::min_edge(m.area(), n_in), m.bbox_diag());
    let why = format!("the edge that gives max(1e7, the input's {n_in} faces) = {} faces; a shorter one needs more than ~4 GB", bounds::max_faces(n_in));
    if let Some(l) = target_edge.filter(|&l| l < lmin) {
        return Err(invalid(format!("--target-edge {} is below the minimum {} ({why})", short_f64(l), bounds::up3(lmin))));
    }
    if let Some(r) = target_rel.filter(|&r| r * diag < lmin) {
        let name = if rel_is_default { "the default --target-rel" } else { "--target-rel" };
        return Err(invalid(format!("{name} {} is below the minimum {} x the bounding-box diagonal ({why}){}", short_f64(r), bounds::up3(lmin / diag),
            if rel_is_default { "; pass --target-edge, --target-rel or --target-faces" } else { "" })));
    }
    Ok(())
}

/// `--cone AXIS,DEG`: AXIS one of x,y,z,-x,-y,-z, or X,Y,Z,DEG.
fn parse_cone(s: &str) -> fymesher_core::Result<fymesher_core::ViewSet> {
    let bad = |why: &str| invalid(format!("--cone '{s}': {why} (expected AXIS,DEG with AXIS one of x,y,z,-x,-y,-z, or X,Y,Z,DEG; e.g. z,60)"));
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    let num = |x: &str| x.parse::<f64>().ok().filter(|v| v.is_finite());
    let (axis, deg) = match parts.as_slice() {
        [a, d] => {
            let ax = match a.to_ascii_lowercase().as_str() {
                "x" | "+x" => [1.0, 0.0, 0.0],
                "-x" => [-1.0, 0.0, 0.0],
                "y" | "+y" => [0.0, 1.0, 0.0],
                "-y" => [0.0, -1.0, 0.0],
                "z" | "+z" => [0.0, 0.0, 1.0],
                "-z" => [0.0, 0.0, -1.0],
                _ => return Err(bad("unknown axis")),
            };
            (ax, num(d).ok_or_else(|| bad("the angle is not a finite number"))?)
        }
        [x, y, z, d] => {
            let ax = [num(x), num(y), num(z)];
            let ax = [ax[0].ok_or_else(|| bad("X is not a finite number"))?, ax[1].ok_or_else(|| bad("Y is not a finite number"))?,
                      ax[2].ok_or_else(|| bad("Z is not a finite number"))?];
            if ax.iter().all(|&c| c == 0.0) {
                return Err(bad("the axis is the zero vector"));
            }
            (ax, num(d).ok_or_else(|| bad("the angle is not a finite number"))?)
        }
        _ => return Err(bad("wrong number of fields")),
    };
    if !(deg > 0.0 && deg <= 180.0) {
        return Err(bad("the half angle must be in (0, 180] degrees"));
    }
    Ok(fymesher_core::ViewSet::Cone { axis, half_angle_deg: deg })
}

/// `--views FILE`: a JSON list of [x,y,z] or {"views": [...]}.
fn load_views(p: &std::path::Path) -> fymesher_core::Result<fymesher_core::ViewSet> {
    let v = read_json("--views", p)?;
    let list = v.get("views").unwrap_or(&v);
    let bad = |why: String| invalid(format!("--views '{}': {why} (expected a JSON list of [x,y,z] directions, or {{\"views\": [...]}})", p.display()));
    let arr = list.as_array().ok_or_else(|| bad("not a list".into()))?;
    if arr.is_empty() {
        return Err(bad("the list is empty".into()));
    }
    let cap = fymesher_core::visibility::MAX_DIRS;
    if arr.len() > cap {
        return Err(bad(format!("{} directions, at most {cap}", arr.len())));
    }
    let mut dirs = Vec::with_capacity(arr.len());
    for (i, d) in arr.iter().enumerate() {
        let c: Vec<f64> = d.as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
        if c.len() != 3 || d.as_array().map(|a| a.len()) != Some(3) {
            return Err(bad(format!("entry {i} is not [x,y,z]")));
        }
        if c.iter().any(|x| !x.is_finite()) || c.iter().all(|&x| x == 0.0) {
            return Err(bad(format!("entry {i} is not a usable direction (zero or non-finite)")));
        }
        dirs.push([c[0], c[1], c[2]]);
    }
    Ok(fymesher_core::ViewSet::Views { dirs })
}

#[allow(clippy::too_many_arguments)]
fn run_visibility(
    input: &std::path::Path,
    dirs: usize,
    seed: u64,
    cone: Option<&str>,
    views: Option<&std::path::Path>,
    ground_z: Option<f64>,
    eps: Option<f64>,
    weld: f64,
    scores: Option<&std::path::Path>,
    glb: Option<&std::path::Path>,
    output: Option<&std::path::Path>,
    allow_open: bool,
    pre: &PrepassArgs,
) -> fymesher_core::Result<serde_json::Value> {
    use fymesher_core::visibility as vis;
    let t0 = std::time::Instant::now();
    // flags and outputs first: nothing is loaded or written when one of them is wrong
    if let Some(z) = ground_z {
        if !z.is_finite() {
            return Err(invalid(format!("--ground-z {z}: must be a finite number")));
        }
    }
    if !weld.is_finite() {
        return Err(invalid(format!("--weld {weld}: must be a finite number")));
    }
    let view_set = match (cone, views) {
        (Some(c), _) => parse_cone(c)?,
        (None, Some(p)) => load_views(p)?,
        (None, None) => {
            if !dirs.is_multiple_of(2) || dirs > vis::MAX_DIRS {
                return Err(invalid(format!(
                    "--dirs {dirs}: the full sphere needs an even number of directions, at most {} (antipodal pairs)",
                    vis::MAX_DIRS
                )));
            }
            fymesher_core::ViewSet::Sphere
        }
    };
    if cone.is_some() && dirs > vis::MAX_DIRS {
        return Err(invalid(format!("--dirs {dirs}: at most {}", vis::MAX_DIRS)));
    }
    if let Some(s) = scores {
        check_output_dir_of(s)?;
    }
    if let Some(g) = glb {
        let ext = g.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext != "glb" {
            return Err(invalid(format!("--glb '{}': the coloured mesh is written as .glb", g.display())));
        }
        check_output_dir_of(g)?;
    }
    if let Some(o) = output {
        check_output(o)?;
    }
    let outs: Vec<(&str, &std::path::Path)> =
        [("--scores", scores), ("--glb", glb), ("-o", output)].into_iter().filter_map(|(f, p)| p.map(|p| (f, p))).collect();
    for (i, (f, p)) in outs.iter().enumerate() {
        // a missing input is reported by the loader (`not found`), as in refuse_overwrite
        if input.exists() && same_path(p, input) {
            return Err(invalid(format!("{f} '{}' is the input file; choose another output path", p.display())));
        }
        if let Some(v) = views.filter(|v| v.exists() && same_path(p, v)) {
            return Err(invalid(format!("{f} '{}' is the --views file '{}'; choose another output path", p.display(), v.display())));
        }
        if p.is_dir() {
            return Err(invalid(format!("{f} '{}' is a directory, expected a file", p.display())));
        }
        for (g, q) in &outs[..i] {
            if same_path(p, q) {
                return Err(invalid(format!("{g} and {f} name the same file '{}'", p.display())));
            }
        }
    }
    let p = vis::VisParams { dirs, seed, eps, views: view_set, ground_z, ..Default::default() };
    let writes_mesh = glb.is_some() || output.is_some();
    let (r, pre_rep, fallback, wt_in) = if pre.off() {
        let r = drivers::visibility_checked(input, &p, weld, reg(), t0)?;
        // the written mesh is the welded input itself: its own summary is the input's
        let wt_in = writes_mesh.then(|| fymesher_core::watertight::topo_summary(&r.mesh));
        (r, None, None, wt_in)
    } else {
        // FYM-P5: the same steps as visibility_checked with the pre-pass between the weld and the ray casting
        drivers::visibility::check_views(&p)?;
        let raw = fymesher_core::io::load_checked(input, reg())?;
        let t_load = t0.elapsed().as_secs_f64();
        let m = drivers::load::weld(raw, Weld::KeepFaces(weld))?;
        let t_weld = t0.elapsed().as_secs_f64();
        let wt_in = fymesher_core::watertight::topo_summary(&m);
        let set_plan = || fymesher_core::progress::plan(&progress_cli::plan_for("visibility.prepass"));
        let (m, rep, fallback) = match pre.reduce_with_plan(&m, 1, wt_in.watertight, Some(&set_plan))? {
            None => (m, None, None),
            // FYM-F1 (review LA1-2): visibility has no watertight gate of its own, so a pre-pass result that is not
            // clean (the manifold repair gave up, or a closed input came out open) is not used: the direct path runs
            Some((d, rep)) => match prepass_unclean(&rep, &d, wt_in.watertight) {
                None => {
                    drop(m);
                    (d, Some(rep), None)
                }
                Some(why) => {
                    eprintln!("note: the pre-pass result is not clean ({why}): visibility runs on the input mesh instead");
                    drop(d);
                    (m, Some(rep), Some(why))
                }
            },
        };
        if rep.is_some() {
            fymesher_core::progress::stage("compute");
        }
        let ev = drivers::visibility::visibility_on_mesh(&m, &p, t0)?;
        let r = drivers::visibility::VisOut { mesh: m, vis: ev.vis, hidden: ev.hidden, t_load, t_weld, t_vis: ev.t_vis, t_rep: ev.t_rep };
        (r, rep, fallback, Some(wt_in))
    };
    const VIS_MEANING_REDUCED: &str = "visibility ran on the pre-pass result: faces, the per-face scores (--scores, --glb, -o) and the hidden share refer to the REDUCED mesh (face_order prepass_output), not to the input faces";
    const VIS_MEANING_FALLBACK: &str = "the pre-pass result was not clean (see fallback): visibility ran on the input mesh, so faces, the per-face scores and the hidden share refer to the input faces (face_order input)";
    let reduced = pre_rep.is_some() && fallback.is_none();
    let pre_json = |pre_rep: &Option<fymesher_core::prepass::ClusterReport>| {
        let mut o = pre.json(pre_rep, if fallback.is_some() { VIS_MEANING_FALLBACK } else { VIS_MEANING_REDUCED });
        if let Some(why) = &fallback {
            o["fallback"] = json!(why);
        }
        o
    };
    let (m, v, h) = (&r.mesh, &r.vis, &r.hidden);
    let (t_load, t_weld, t_vis, t_rep) = (r.t_load, r.t_weld, r.t_vis, r.t_rep);
    let mut hash = None;
    if let Some(s) = scores {
        let mut f = std::fs::File::open(input).map_err(|e| invalid(format!("cannot read input file '{}': {e}", input.display())))?;
        let hx = format!("{:016x}", vis::fnv1a64(&mut f).map_err(|e| invalid(format!("cannot read input file '{}': {e}", input.display())))?);
        let doc = json!({"format": "fymesher-visibility-scores/1", "input": ps(input), "input_fnv1a64": hx, "faces": m.n_faces(),
            "face_order": if reduced { "prepass_output" } else { "input" }, "directions": v.directions, "views_per_side_max": v.views_per_side_max, "params": vis::params_json(&p, v), "weld": weld,
            "score": v.score});
        let mut doc = doc;
        if pre.report(&pre_rep) {
            doc["prepass"] = pre_json(&pre_rep);
        }
        fymesher_core::io::refuse_symlink_output(s).map_err(|e| invalid(format!("--scores: {e}")))?;
        fymesher_core::io::check_output_file("--scores file", s)?;
        fymesher_core::io::atomic_write_bytes(s, serde_json::to_string(&doc)?.as_bytes())
            .map_err(|e| invalid(format!("cannot write --scores '{}': {e}", s.display())))?;
        hash = Some(hx);
    }
    if let Some(g) = glb {
        fymesher_core::io::refuse_symlink_output(g)?;
        vis::save_visibility_glb(g, m, v).map_err(|e| invalid(format!("cannot write --glb '{}': {e}", g.display())))?;
    }
    if let Some(o) = output {
        save_tri(o, m).map_err(|e| invalid(format!("cannot write -o '{}': {e}", o.display())))?;
    }
    let t_all = t0.elapsed().as_secs_f64();
    let r2 = |x: f64| (x * 1000.0).round() / 1000.0;
    Ok(json!({"input": ps(input), "faces": m.n_faces(), "vertices": m.n_verts(), "weld": weld, "params": vis::params_json(&p, v),
        "directions": v.directions, "views_per_side_max": v.views_per_side_max, "hidden_share": h,
        "scores": scores.map(ps), "glb": glb.map(ps), "output": output.map(ps), "input_fnv1a64": hash,
        "work_bytes_per_face": vis::WORK_BYTES_PER_FACE,
        "seconds": {"load": r2(t_load), "weld": r2(t_weld - t_load), "visibility": r2(t_vis - t_weld), "report": r2(t_rep - t_vis),
                    "write": r2(t_all - t_rep), "total": r2(t_all)},
        "peak_rss_mb": peak_rss_mb()}))
    .map(|mut j| {
        if pre.report(&pre_rep) {
            j["prepass"] = pre_json(&pre_rep);
        }
        // FYM-F1 (review LC3): the written mesh (--glb / -o) gets the WATERTIGHT RULE post-condition
        if let (true, Some(wi)) = (writes_mesh, &wt_in) {
            watertight_post(&mut j, &fymesher_core::watertight::watertight_check(wi, m, false), allow_open);
        }
        j
    })
}

/// FYM-F1 (review LA1-2): why a pre-pass result is not clean, None when it is: the manifold repair gave up
/// (`bad_edges_last > 0`), or a closed (watertight) input came out not watertight.
fn prepass_unclean(rep: &fymesher_core::prepass::ClusterReport, d: &fymesher_core::TriMesh, input_closed: bool) -> Option<String> {
    if rep.bad_edges_last > 0 {
        return Some(format!("the manifold repair gave up with {} bad edges", rep.bad_edges_last));
    }
    if input_closed {
        let s = fymesher_core::watertight::topo_summary(d);
        if !s.watertight {
            return Some(format!(
                "a closed input came out open: {} boundary, {} non-manifold, {} inconsistent edges",
                s.boundary_edges, s.nonmanifold_edges, s.inconsistent_edges
            ));
        }
    }
    None
}

/// A polygon mesh from an OBJ (`v` + `f` lines; `f a/b/c` takes the vertex index) or, for any other file, the triangles.
/// Face indices follow the OBJ rules of the core loader (tobj): 1..=N (a vertex defined later in the file counts),
/// negative = relative to the vertices read so far (-1 = the last one). Anything else (0, out of range, not an
/// integer) and a face with fewer than 3 vertices is an error naming the line.
fn load_poly(path: &std::path::Path) -> fymesher_core::Result<fymesher_core::quad::poly::PolyMesh> {
    drivers::load::load_poly(path, reg())
}

pub(crate) fn save_poly_obj(path: &std::path::Path, pm: &fymesher_core::quad::poly::PolyMesh) -> fymesher_core::Result<()> {
    use std::io::Write;
    fymesher_core::io::refuse_symlink_output(path)?;
    fymesher_core::io::check_output_file("output file", path)?;
    fymesher_core::io::atomic_write(path, |f| {
        let mut w = std::io::BufWriter::new(f);
        for p in &pm.positions {
            writeln!(w, "v {} {} {}", p[0], p[1], p[2])?;
        }
        for face in &pm.obj_faces() {
            let s: Vec<String> = face.iter().map(|v| (v + 1).to_string()).collect();
            writeln!(w, "f {}", s.join(" "))?;
        }
        w.flush()
    })
    .map_err(at("write", path))
}

fn select_backend(name: &str, rb_params: Option<&str>) -> fymesher_core::Result<Box<dyn fymesher_core::quad::QuadBackend>> {
    let _ = rb_params;
    match name {
        "route-a" => Ok(Box::new(fymesher_core::quad::RouteA)),
        "route-b" => {
            #[cfg(feature = "route-b")]
            {
                let rbp: fymesher_quadwild::RouteBParams = match rb_params {
                    Some(s) => parse_json("--rb-params", s)?,
                    None => Default::default(),
                };
                bounds::check_params("--rb-params", &rbp)?;
                Ok(Box::new(fymesher_quadwild::RouteB::with_params(rbp)))
            }
            #[cfg(not(feature = "route-b"))]
            {
                Err(fymesher_core::Error::Invalid(
                    "backend route-b requires building fymesher-cli with --features route-b (GPL-3.0-or-later)".into(),
                ))
            }
        }
        other => Err(fymesher_core::Error::Invalid(format!("backend {other}: route-a | route-b"))),
    }
}

/// What `out` is when it exists as something other than a directory: a file (also given as `afile/`) or a dangling
/// symlink. None: a directory (or a symlink to one), or nothing yet.
fn out_is_not_a_dir(out: &std::path::Path) -> Option<&'static str> {
    // components() drops trailing separators portably (`afile/` -> `afile`; metadata("afile/") is ENOTDIR on unix)
    let trimmed: std::path::PathBuf = out.components().collect();
    match std::fs::metadata(&trimmed) {
        Ok(m) if m.is_dir() => None,
        Ok(_) => Some("is a file"),
        Err(_) if std::fs::symlink_metadata(&trimmed).is_ok_and(|m| m.file_type().is_symlink()) => {
            Some("is not a directory (dangling symlink)")
        }
        Err(_) => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_quad(
    input: &std::path::Path,
    out: &std::path::Path,
    budgets: &[usize],
    budget_flag: &str,
    mode: &str,
    backend: &str,
    params: Option<&str>,
    rb_params: Option<&str>,
    work: Option<&std::path::Path>,
    guides: Option<&std::path::Path>,
    unread: Option<&std::path::Path>,
    allow_open: bool,
    allow_over_budget: bool,
    pre: Option<&PrepassArgs>,
) -> fymesher_core::Result<serde_json::Value> {
    use fymesher_core::quad;
    let pre = pre.filter(|p| !p.off());
    if pre.is_some() && work.is_some() {
        return Err(invalid("--prepass: not with --work (the working copy was made from the full input; pass the input instead)".into()));
    }
    if let Some(what) = out_is_not_a_dir(out) {
        return Err(invalid(format!("quad mode writes a directory: {} {what}", out.display())));
    }
    // exactly the files this run writes into `out` (below), never one of the inputs nor a file named on the command
    // line that this run ignores (`unread`: remesh route B's --guides)
    let ins: Vec<&std::path::Path> = [Some(input), work, guides, unread].into_iter().flatten().collect();
    let mut writes: Vec<std::path::PathBuf> = vec![out.join("quad_report.json")];
    if work.is_none() {
        writes.push(out.join("work_v01.glb"));
    }
    for k in 0..budgets.len() {
        writes.push(out.join(format!("lod{k}_v01.glb")));
        writes.push(out.join(format!("lod{k}_quads_v01.obj")));
        if guides.is_some() {
            writes.push(out.join(format!("lod{k}_guides_check_v01.json")));
            writes.push(out.join(format!("lod{k}_seams_v01.json")));
        }
    }
    // route B without a working copy also writes route_b_report.json and its own LODs under raw/
    #[cfg(feature = "route-b")]
    if backend == "route-b" && work.is_none() {
        writes.push(out.join("route_b_report.json"));
        writes.push(out.join("raw").join("quad_report.json"));
        for k in 0..budgets.len() {
            writes.push(out.join("raw").join(format!("lod{k}_v01.glb")));
            writes.push(out.join("raw").join(format!("lod{k}_quads_v01.obj")));
        }
    }
    for w in &writes {
        refuse_overwrite(&ins, w)?;
    }
    let t0 = std::time::Instant::now();
    let be = select_backend(backend, rb_params)?;
    let mut qp: quad::QuadParams = match params {
        Some(s) => {
            let raw: serde_json::Value = parse_json("--params", s)?;
            quad::reject_unknown_params("--params", &raw)?;
            serde_json::from_value(raw).map_err(|e| invalid(format!("--params: invalid JSON: {e}")))?
        }
        None => Default::default(),
    };
    bounds::check_params("--params", &qp)?;
    if !qp.close.skin_max_area_ratio.is_finite() || qp.close.skin_max_area_ratio < 0.0 {
        return Err(invalid(format!(
            "--params: close.skin_max_area_ratio must be finite and >= 0, got {}",
            qp.close.skin_max_area_ratio
        )));
    }
    if !matches!(qp.work_mode.as_str(), "s1b" | "qem" | "as_is") {
        return Err(invalid(format!("--params: work_mode '{}': expected s1b | qem | as_is", qp.work_mode)));
    }
    quad::validate_flow_params("--params", &qp.flow)?;
    qp.mode = mode.parse()?;
    if let Some(gp) = guides {
        if backend != "route-a" {
            return Err(fymesher_core::Error::Invalid("--guides: route A only (M4; route B is parked at game budgets)".into()));
        }
        qp.guides = Some(load_guides(gp)?);
    }
    let mut high = load(input, 0.0)?;
    // FYM-FIX329: counted on the input as loaded (the orientation may drop faces, the pre-pass replaces it)
    let parts_in = part_count(&high);
    // FYM-FIX332: a wrong winding is put right before anything reads the input, and said
    let mut orient_notes = Vec::new();
    if let Some((m, note)) = drivers::quad::orient_input(&high, "input") {
        high = m;
        orient_notes.push(note);
    }
    let wt_in = fymesher_core::watertight::topo_summary(&high);
    for &b in budgets {
        bounds::check_faces(budget_flag, b, high.n_faces())?;
    }
    let (mut high, pre_rep) = match pre {
        Some(p) => p.apply_for("quad.prepass", high, budgets.iter().copied().max().unwrap_or(0), wt_in.watertight)?,
        None => (high, None),
    };
    // the pre-pass can change a winding: what it returns is judged again
    if pre_rep.is_some() {
        if let Some((m, note)) = drivers::quad::orient_input(&high, "pre-pass result") {
            high = m;
            orient_notes.push(note);
        }
    }
    let mut w = work.map(load_raw).transpose()?;
    if let Some((m, note)) = w.as_ref().and_then(|w| drivers::quad::orient_input(w, "working copy")) {
        w = Some(m);
        orient_notes.push(note);
    }
    make_dir(out)?;
    #[cfg(feature = "route-b")]
    let (lods, rep, wm, lod_checks) = if backend == "route-b" && w.is_none() {
        // route B: each LOD quantised directly at its budget + the per-LOD guard against route A (reported)
        let rbp: fymesher_quadwild::RouteBParams = match rb_params {
            Some(s) => parse_json("--rb-params", s)?,
            None => Default::default(),
        };
        let (l, r, wm, ch, raw) = fymesher_quadwild::driver::remesh_lods_raw(&high, budgets, &qp, &rbp)?;
        write_file(out.join("route_b_report.json"), serde_json::to_string_pretty(&json!({"params": rbp, "lods": ch}))?)?;
        // route B's own LODs (before the guard), so one run gives both arms: <out>/raw/lod<k>_v01.glb (+ quads, report)
        let rd = out.join("raw");
        make_dir(&rd)?;
        let mut rl = Vec::new();
        for (k, x) in raw.iter().enumerate() {
            if let Some((pm, lr)) = x {
                save_mesh(&rd.join(format!("lod{k}_v01.glb")), &pm.triangulate())?;
                save_poly_obj(&rd.join(format!("lod{k}_quads_v01.obj")), pm)?;
                rl.push(json!(lr));
            } else {
                rl.push(serde_json::Value::Null);
            }
        }
        write_file(rd.join("quad_report.json"), serde_json::to_string_pretty(&json!({"report": {"lods": rl}}))?)?;
        let checks = drivers::quad::guide_checks(&l, &r, &wm, &qp);
        (l, r, wm, checks)
    } else {
        let a = drivers::quad::run_route_a_oriented(&high, w, budgets, &qp, be.as_ref())?;
        (a.lods, a.report, a.work, a.checks)
    };
    #[cfg(not(feature = "route-b"))]
    let (lods, rep, wm, lod_checks) = {
        let _ = rb_params;
        let a = drivers::quad::run_route_a_oriented(&high, w, budgets, &qp, be.as_ref())?;
        (a.lods, a.report, a.work, a.checks)
    };
    thin_wall_hint(input, &wm, &rep, budgets, wt_in.watertight);
    // FYM-FIX334: route A lays one lattice spacing over the whole model (no per-part sizing): `remesh --mode quad`
    // names a part a LOD shrank, as `--mode tri` does
    let mut shrunk_notes = Vec::new();
    // FYM-FIX346: the parts the notes are about, listed in the summary (the note past 8 parts points there)
    let mut shrunk_listed = Vec::new();
    if budget_flag == "--target-faces" {
        for (k, l) in lods.iter().enumerate() {
            let lt = l.triangulate();
            let mut shrunk = drivers::remesh::shrunk_parts(&high, &lt, &[]);
            for p in &shrunk {
                let mut e = json!(p);
                e["lod"] = json!(k);
                shrunk_listed.push(e);
            }
            // a part with nothing left is left to the FIX329 count notes below only when they can show it
            drivers::remesh::drop_counted_vanished(&mut shrunk, part_count(&lt));
            shrunk_notes.extend(drivers::remesh::shrunk_notes(&shrunk).into_iter().map(|n| format!("quad: LOD {k}: {n}")));
        }
    }
    // FYM-FIX329: a stage with fewer vertex-connected parts than the one before it is said
    let mut part_notes = orient_notes;
    part_notes.append(&mut shrunk_notes);
    let parts_work = part_count(&wm);
    if parts_work < parts_in {
        part_notes.push(format!("quad: the working copy has {parts_work} part(s), the input {parts_in} (parts were dropped or merged)"));
    }
    for (k, l) in lods.iter().enumerate() {
        let n = part_count(&l.triangulate());
        if n < parts_work {
            part_notes.push(format!("quad: LOD {k} has {n} part(s), the working copy {parts_work} (parts were dropped or merged)"));
        }
    }
    for n in &part_notes {
        eprintln!("note: {n}");
    }
    fymesher_core::progress::stage("write");
    let mut files = Vec::new();
    let mut wt = fymesher_core::watertight::WatertightCheck::default();
    if work.is_none() {
        save_mesh(&out.join("work_v01.glb"), &wm)?;
        // FYM-F3 (LD1-N1): the working copy is a written mesh too; it goes through the same rule as every LOD
        // (folded in only when it breaks the rule, so a run whose working copy is fine reports the same bytes as before)
        let c = fymesher_core::watertight::watertight_check(&wt_in, &wm, false);
        if c.broken() {
            wt.merge(&c);
        }
    }
    let mut wt_lods = Vec::new();
    for (k, l) in lods.iter().enumerate() {
        let g = out.join(format!("lod{k}_v01.glb"));
        let lt = l.triangulate();
        save_mesh(&g, &lt)?;
        let c = fymesher_core::watertight::watertight_check(&wt_in, &lt, false);
        wt.merge(&c);
        wt_lods.push(c);
        let o = out.join(format!("lod{k}_quads_v01.obj"));
        save_poly_obj(&o, l)?;
        files.push(json!({"glb": ps(&g), "quads_obj": ps(&o)}));
    }
    // M4: the gate check of every LOD against the guides (computed by drivers::quad::guide_checks); files + summary
    let mut checks = Vec::new();
    for (k, c) in &lod_checks {
        let k = *k;
        write_file(out.join(format!("lod{k}_guides_check_v01.json")), serde_json::to_string_pretty(&c)?)?;
        write_file(out.join(format!("lod{k}_seams_v01.json")), serde_json::to_string_pretty(&quad::guided::seams_json(c))?)?;
        checks.push(json!({"lod": k, "exact_loops_all_exist": c.exact_loops_all_exist,
            "exact_loops": c.exact_loops.iter().map(|x| (x.id.clone(), x.exists)).collect::<Vec<_>>(),
            "extra_loops": c.extra_loops.iter().map(|x| (x.id.clone(), x.exists)).collect::<Vec<_>>(),
            "features": c.feature_strokes.iter().map(|x| (x.id.clone(), x.exists)).collect::<Vec<_>>(),
            "flow_mean_deg": c.flow_mean_deg, "flow_p95_deg": c.flow_p95_deg,
            "poles": c.poles.iter().map(|x| (x.valence, x.nearest_irregular_valence, x.matched)).collect::<Vec<_>>(),
            "mirror": c.mirror.as_ref().map(|m| json!({"identical": m.identical, "max_vertex_dist": m.max_vertex_dist,
                "faces_matched": m.faces_matched, "faces": m.faces}))}));
    }
    // quad_report.json stays byte-identical to the router's quad.lod_dir file (router_l1b4_builtin_golden) when `--prepass`
    // is omitted (`pre` is `None`); when `--prepass` is used, `quad_report.json` also records `prepass`.
    const QUAD_PRE_MEANING: &str = "the quad run (working copy, LODs, refit) used the pre-pass result as its HIGH; quad_report.json distances refer to it; watertight_check compares every LOD with the ORIGINAL input";
    let mut full = json!({"input": ps(input), "budgets": budgets, "params": qp, "report": rep, "files": files,
                          "seconds": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb()});
    if let Some(p) = pre.filter(|p| p.report(&pre_rep)) {
        full["prepass"] = p.json(&pre_rep, QUAD_PRE_MEANING);
    }
    let mut probe = json!({});
    watertight_post(&mut probe, &wt, allow_open);
    write_file(out.join("quad_report.json"), serde_json::to_string_pretty(&full)?)?;
    let lods_s: Vec<serde_json::Value> = rep.lods.iter().map(|l| json!({"lod": l.lod, "budget": l.budget, "tris": l.tris,
        "quads": l.quads, "tri_faces": l.tri_faces, "quad_share": l.quad_share, "nonmanifold": l.check.nonmanifold_edges,
        "inconsistent": l.check.inconsistent_edges, "degenerate": l.check.degenerate_faces, "pinch": l.check.pinch_vertices,
        "boundary": l.check.boundary_edges, "flipped_vs_high": l.flipped_vs_high, "tri_fallback": l.tri_fallback,
        "irregular_share": l.irregular_share,
        "watertight": wt_lods.get(l.lod).map(|c| c.watertight), "opened": wt_lods.get(l.lod).map(|c| c.opened)})).collect();
    // FYM-Q5: a LOD outside [(1 - BUDGET_TOL) x budget, budget] is named on stderr and in the summary (only then: the
    // summary of a run that meets every budget is unchanged)
    let mut lods_s = lods_s;
    for l in &rep.lods {
        if let Some(m) = &l.budget_miss {
            eprintln!("quad: LOD {} has {} triangles for budget {} (ratio {:.3}; {}; it was reduced from {} triangles)", l.lod, l.tris, l.budget, m.ratio, m.reason, m.tris_in);
            if let Some(j) = lods_s.get_mut(l.lod) {
                j["budget_miss"] = json!(m);
            }
        }
    }
    Ok(json!({"input": ps(input), "out": ps(out), "mode": mode, "backend": rep.backend, "work_faces": rep.work_faces, "scale_search": rep.scale_search,
              "lods": lods_s, "guide_checks": checks, "seconds": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb(),
              "watertight_check": probe["watertight_check"].clone()}))
    .map(|mut j| {
        if !part_notes.is_empty() {
            j["notes"] = json!(part_notes);
        }
        if !shrunk_listed.is_empty() {
            j["shrunk_parts"] = json!(shrunk_listed);
        }
        if !rep.budgets_missed.is_empty() {
            j["budgets_missed"] = json!(rep.budgets_missed);
        }
        if !rep.chain_order.is_empty() {
            j["chain_order"] = json!(rep.chain_order);
        }
        if let Some(p) = pre {
            j["prepass"] = p.json(&pre_rep, QUAD_PRE_MEANING);
        }
        // FYM-BH1: a LOD with more triangles than its budget x (1 + quad::BUDGET_TOL) exits 4 (under-budget LODs are
        // reported by the band above, never refused)
        let misses: Vec<budget::Miss> = rep.lods.iter().filter_map(|l| {
            let why = l.budget_miss.as_ref().map(|m| m.reason.to_string()).unwrap_or_else(|| "over_budget".into());
            budget::check(format!("LOD {}", l.lod), l.tris, l.budget, quad::BUDGET_TOL, why)
        }).collect();
        budget::post(&mut j, &misses, allow_over_budget);
        warn_dropped_attributes(input);
        j
    })
}

/// FYM-Q7b: `thin_wall_hint` speaks when at least this share of the working copy's area is a double-walled shell.
const THIN_WALL_MIN_SHARE: f64 = 0.25;
/// FYM-Q7b: the budget the closed-shell hint proposes puts the quad spacing at about this many wall gaps.
const THIN_WALL_SPACING_GAPS: f64 = 3.0;

/// FYM-Q7b: one stderr line (no other effect) when the working copy is a thin double-walled shell whose median wall
/// gap (`diagnose`'s layer pass, `layers::thin_shell`) is below the quad lattice spacing: route A's quads then fold
/// through the wall (docs/status/FYM-Q7b.md: no projection rule fixes a wall several times thinner than the quads).
/// The line names the command to run first: `clean` for an open input (quad's close stage made the shell), a finer first
/// budget for a closed double skin.
fn thin_wall_hint(input: &std::path::Path, wm: &fymesher_core::TriMesh, rep: &fymesher_core::quad::QuadReport, budgets: &[usize], input_closed: bool) {
    let spacing = rep.extraction.scale;
    if spacing.is_nan() || spacing <= 0.0 || budgets.is_empty() {
        return;
    }
    let Some((share, gap)) = fymesher_core::diagnose::layers::thin_shell(wm) else { return };
    if share < THIN_WALL_MIN_SHARE || gap.is_nan() || gap <= 0.0 || gap >= spacing {
        return;
    }
    let head = format!(
        "quad: hint: the working copy is a thin double-walled shell ({:.0} % of its area; median wall gap {:.3e} = 1/{:.1} of the quad spacing {:.3e}); quads fold through walls thinner than their spacing",
        100.0 * share,
        gap,
        spacing / gap,
        spacing
    );
    let given = budgets.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(",");
    if !input_closed {
        eprintln!("{head}. The input is open (quad closed it into that shell): run `fymesher clean {} -o <cleaned.glb>` first, then `fymesher quad <cleaned.glb> --budgets {given}`", ps(input));
    } else {
        let top = *budgets.iter().max().unwrap_or(&0) as f64;
        let first = (top * (spacing / (THIN_WALL_SPACING_GAPS * gap)).powi(2)).ceil() as usize;
        if first as f64 <= top {
            return;
        }
        // measured (FYM-Q7b, sweatshirt 2,500 / 10,000): only an extraction at about 3 wall gaps per quad stays off the
        // other wall; a coarser LOD reduced from it folds again (11100,2500: the 2,500 LOD keeps SI 0.26)
        eprintln!("{head}. Quads stay on their own wall at about {THIN_WALL_SPACING_GAPS} wall gaps per quad: `fymesher quad {} --budgets {first}`; coarser budgets (also LODs reduced from a finer one) still fold (given: --budgets {given})", ps(input));
    }
}

/// Numeric flags take hyphen values (`--weld -1e-3`), so `--weld -o x.obj` would take `-o` as the value and clap's
/// error would then name the wrong token (`unexpected argument 'x.obj'`). Name the flag instead. The flag set is read
/// from the clap definition: every `allow_hyphen_values` option is numeric.
fn numeric_flag_followed_by_flag(args: &[std::ffi::OsString]) -> Option<String> {
    let cmd = <Cli as clap::CommandFactory>::command();
    let numeric: Vec<String> = cmd
        .get_subcommands()
        .flat_map(|sc| sc.get_arguments())
        .filter(|a| a.is_allow_hyphen_values_set())
        .filter_map(|a| a.get_long().map(|l| format!("--{l}")))
        .collect();
    for w in args.windows(2) {
        let (Some(flag), Some(next)) = (w[0].to_str(), w[1].to_str()) else { continue };
        if flag == "--" {
            break;
        }
        // a flag-looking token (`--x`, or `-` + a letter, but not `-inf` / `-nan`); a malformed number such as
        // `-1,5` is left to the value parser ('expects a number')
        let flag_like = next.starts_with("--") || next.chars().nth(1).is_some_and(|c| c.is_ascii_alphabetic()) && next.starts_with('-');
        if numeric.iter().any(|n| n == flag) && flag_like && next.trim().parse::<f64>().is_err() {
            return Some(format!("{flag} needs a number, got the flag '{next}'"));
        }
    }
    None
}

/// Peak resident set (VmHWM from `/proc/self/status`) of this process, in MB.
/// The kB value is divided by 1024, so the unit is MiB, called MB here.
/// Returns 0.0 on ANY failure: `/proc/self/status` unreadable or missing
/// (e.g. non-Linux), no `VmHWM:` line, or an unparsable value. 0.0 is
/// therefore a fallback and cannot be told apart from a real zero reading.
pub(crate) fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

fn main() -> ExitCode {
    // a panic is a bug, not user error: one line, no backtrace dump, non-zero exit (101)
    std::panic::set_hook(Box::new(|info| {
        let msg = info.payload().downcast_ref::<&str>().map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned()).unwrap_or_default();
        eprintln!("fymesher: internal error (please report; the input may be unsupported): {}", msg.lines().next().unwrap_or(""));
        fymesher_core::progress::finish_from_panic(101, msg.lines().next().unwrap_or(""));
    }));
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if let Some(m) = numeric_flag_followed_by_flag(argv.get(1..).unwrap_or_default()) {
        eprintln!("fymesher: {m} (see --help)");
        return ExitCode::from(2);
    }
    let parsed = Cli::command()
        .try_get_matches_from(&argv)
        .and_then(|m| Cli::from_arg_matches(&m).map(|c| (c, m.subcommand_name().unwrap_or("").to_string())));
    let (cli, cmd_name) = match parsed {
        Ok(c) => c,
        Err(e) => {
            if !e.use_stderr() {
                let _ = e.print(); // --help / --version
                return ExitCode::SUCCESS;
            }
            use clap::error::ErrorKind;
            let t = e.to_string();
            match e.kind() {
                // value errors: one actionable line
                ErrorKind::ValueValidation | ErrorKind::InvalidValue => {
                    let first = t.lines().next().unwrap_or("").trim_start_matches("error: ");
                    eprintln!("fymesher: {first} (see --help)");
                }
                // name the missing argument(s): join clap's indented continuation lines
                ErrorKind::MissingRequiredArgument => {
                    let mut lines = t.lines();
                    let head = lines.next().unwrap_or("").trim_start_matches("error: ").trim_end_matches(':');
                    let args: Vec<&str> = lines.take_while(|l| !l.trim().is_empty()).map(str::trim).collect();
                    eprintln!("fymesher: {head}: {} (see --help)", args.join(", "));
                }
                // bare `fymesher` (full help + subcommand list), unknown flag/subcommand ("did you mean" tips): clap's own text
                _ => {
                    let _ = e.print();
                }
            }
            return ExitCode::from(2);
        }
    };
    use std::io::Write;
    // FYM-P1: SIGINT / SIGTERM cancel at the next checkpoint (exit 130); progress events only with --progress
    if let Err(m) = progress_cli::setup(cli.progress.as_deref(), &cmd_name, &argv) {
        let _ = writeln!(std::io::stdout().lock(), "{}", json!({"error": m}));
        eprintln!("fymesher: {m}");
        return ExitCode::from(2);
    }
    #[cfg(debug_assertions)]
    {
        if let Ok(d) = std::env::var("FYMESHER_DEBUG_TEST_CHDIR") {
            let _ = std::env::set_current_dir(d);
        }
        if let Ok(ms) = std::env::var("FYMESHER_DEBUG_TEST_STALL_MS") {
            if let Ok(n) = ms.parse::<u64>() {
                std::thread::sleep(std::time::Duration::from_millis(n));
            }
        }
        if let Ok(msg) = std::env::var("FYMESHER_DEBUG_TEST_PANIC") {
            panic!("{msg}");
        }
    }
    // FYM-FIX343: before any parallel work. The note waits for a successful run: a refused command keeps its one line.
    let pool_note = pool::start();
    let code = match run(cli) {
        Ok(v) => {
            if let Some(note) = &pool_note {
                eprintln!("{note}");
            }
            let body = serde_json::to_string_pretty(&v).unwrap();
            // the watertight rule wins over a missed budget (both mean "written, inspect it")
            let ok = if exit3_armed() {
                ExitCode::from(EXIT_WATERTIGHT_BROKEN)
            } else if budget::armed() {
                ExitCode::from(budget::EXIT_BUDGET_MISSED)
            } else {
                ExitCode::SUCCESS
            };
            match writeln!(std::io::stdout().lock(), "{body}") {
                Ok(()) => ok,
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => ok,
                Err(e) => {
                    let _ = writeln!(std::io::stderr().lock(), "fymesher: cannot write stdout: {e}");
                    ExitCode::from(2)
                }
            }
        }
        Err(e) => {
            let msg = match &e {
                fymesher_core::Error::Invalid(m) => m.clone(),
                other => other.to_string(),
            };
            let _ = writeln!(std::io::stdout().lock(), "{}", json!({"error": msg}));
            let _ = writeln!(std::io::stderr().lock(), "fymesher: {msg}");
            fymesher_core::progress::finish(2, Some(&msg));
            return ExitCode::from(2);
        }
    };
    // A stdout write failure can override a latched result. Report the actual exit code.
    let n = if code == ExitCode::SUCCESS {
        0
    } else if code == ExitCode::from(EXIT_WATERTIGHT_BROKEN) {
        i32::from(EXIT_WATERTIGHT_BROKEN)
    } else if code == ExitCode::from(budget::EXIT_BUDGET_MISSED) {
        i32::from(budget::EXIT_BUDGET_MISSED)
    } else {
        2
    };
    fymesher_core::progress::finish(n, if n == 2 { Some("cannot write stdout") } else { None });
    code
}

/// Map candidate positions from the bench frame back to source units (`p / scale + offset`), all-or-nothing.
/// Rejects a non-finite or non-positive scale, an offset that is not exactly 3 finite numbers, a non-finite mapped
/// vertex, mapped coordinates too large for the squared-distance metrics, and a mapped bbox axis whose extent collapses
/// (or is too small for squared distances to stay normal) while the input extent on that axis was positive.
fn apply_bench_frame(positions: &mut [[f64; 3]], fr: &serde_json::Value) -> fymesher_core::Result<()> {
    use fymesher_core::Error::Invalid;
    const MAX_COORD: f64 = 1e150; // squares and sums of squares stay far below f64::MAX
    const MIN_EXTENT: f64 = 1e-150; // squares stay normal (>= 1e-300)
    let sc = fr["scale"].as_f64().filter(|s| s.is_finite() && *s > 0.0).ok_or_else(|| Invalid("frame.scale must be a finite number > 0".into()))?;
    let off: Vec<f64> = match fr["offset"].as_array() {
        Some(a) if a.len() == 3 => a.iter().filter_map(|y| y.as_f64()).filter(|y| y.is_finite()).collect(),
        _ => Vec::new(),
    };
    if off.len() != 3 {
        return Err(Invalid("frame.offset must be exactly 3 finite numbers".into()));
    }
    let mut mapped = Vec::with_capacity(positions.len());
    let (mut lo0, mut hi0) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let (mut lo1, mut hi1) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in positions.iter() {
        let mut q = [0.0; 3];
        for k in 0..3 {
            q[k] = p[k] / sc + off[k];
            if !q[k].is_finite() || q[k].abs() > MAX_COORD {
                return Err(Invalid(format!("frame (scale {sc:e}) maps a vertex outside the range the distance metrics can handle")));
            }
            lo0[k] = lo0[k].min(p[k]);
            hi0[k] = hi0[k].max(p[k]);
            lo1[k] = lo1[k].min(q[k]);
            hi1[k] = hi1[k].max(q[k]);
        }
        mapped.push(q);
    }
    for k in 0..3 {
        if hi0[k] - lo0[k] > 0.0 {
            let e = hi1[k] - lo1[k];
            if !e.is_finite() || e < MIN_EXTENT {
                return Err(Invalid(format!("frame (scale {sc:e}) collapses the candidate bounding box (axis {k} extent {e:e})")));
            }
        }
    }
    positions.copy_from_slice(&mapped);
    Ok(())
}

#[cfg(test)]
mod bounds_unit {
    use super::*;

    #[test]
    fn bench_frame_validation_and_overflow() {
        let base = vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]];
        let run = |fr: serde_json::Value| {
            let mut p = base.clone();
            let r = apply_bench_frame(&mut p, &fr);
            (r, p)
        };
        for sc in [1e-300, 1e308, 1e-320, 0.0, -1.0] {
            let (r, p) = run(json!({"scale": sc, "offset": [0.0, 0.0, 0.0]}));
            assert!(r.is_err(), "scale {sc}");
            assert_eq!(p, base, "atomic: unchanged on error, scale {sc}");
        }
        let (r, p) = run(json!({"scale": 1.0, "offset": [0.0, null, 0.0]}));
        assert!(r.is_err());
        assert_eq!(p, base);
        assert!(run(json!({"scale": 1.0, "offset": [0.0, 0.0]})).0.is_err());
        for sc in [2.0, 0.5] {
            let (r, p) = run(json!({"scale": sc, "offset": [1.0, 2.0, 3.0]}));
            assert!(r.is_ok());
            assert_eq!(p[1], [1.0 / sc + 1.0, 2.0 / sc + 2.0, 3.0 / sc + 3.0]);
        }
    }

    #[test]
    fn remesh_edge_at_the_minimum_is_accepted_below_it_refused() {
        let m = fymesher_core::primitives::icosphere(1.0, 2);
        let lmin = bounds::min_edge(m.area(), m.n_faces());
        assert!(check_remesh_size(&m, None, Some(lmin), None, false).is_ok());
        assert!(check_remesh_size(&m, None, Some(lmin * (1.0 - 1e-9)), None, false).is_err());
        let rel = lmin / m.bbox_diag();
        assert!(check_remesh_size(&m, None, None, Some(rel * (1.0 + 1e-9)), false).is_ok());
        assert!(check_remesh_size(&m, None, None, Some(rel * (1.0 - 1e-9)), false).is_err());
    }
}

#[cfg(test)]
mod objfan_tests {
    fn read_back(name: &str, positions: Vec<[f64; 3]>, faces: Vec<Vec<u32>>) -> fymesher_core::TopologyReport {
        let pm = fymesher_core::quad::poly::PolyMesh { positions, faces };
        let p = std::env::temp_dir().join(format!("objfan_{name}_{}.obj", std::process::id()));
        super::save_poly_obj(&p, &pm).unwrap();
        let mut m = fymesher_core::io::load_obj(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        m.weld(0.0);
        fymesher_core::topology_report(&m)
    }
    #[test]
    fn convex_quad_triangle_doublet_reads_back_manifold() {
        let v = vec![[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[0.,0.,1.],[1.,0.,1.],[1.,1.,1.],[0.,1.,1.],[0.6,0.4,1.]];
        let f = vec![vec![0,3,2,1], vec![0,1,5,4], vec![1,2,6,5], vec![2,3,7,6], vec![3,0,4,7],
                     vec![4,5,6], vec![4,8,6,7], vec![6,8,4]];
        let r = read_back("convex", v, f);
        assert_eq!((r.nonmanifold_edges, r.boundary_edges, r.inconsistent_edges), (0, 0, 0), "{r:?}");
    }
    #[test]
    fn concave_mirrored_quad_pair_reads_back_manifold() {
        let v = vec![[0.,0.18709960585839427,0.5],[0.,0.3,0.5],[0.11171301432301814,0.27821345754480753,0.42190768869906237],[0.,0.2987102116204715,0.4593024913952047],[-0.11171301432301814,0.27821345754480753,0.42190768869906237]];
        let r = read_back("concave", v, vec![vec![0,1,2,3], vec![3,4,1,0]]);
        assert_eq!((r.nonmanifold_edges, r.boundary_edges, r.inconsistent_edges), (0, 4, 0), "{r:?}");
    }
}
