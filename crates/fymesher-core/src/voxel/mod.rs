//! L4a: voxel remesh (signed distance -> surface nets -> projection) and the voxel-and-collapse ladder `vc_ours`
//! (voxel remesh once, then QEM to each budget). Plain functions, typed params / reports / errors.
//!
//! **Pipeline** ([`voxel_remesh`]):
//! 1. *Grid*: cell size `s` from [`Resolution`]; nodes at `lo + (i, j, k) s`, `pad` empty layers around the
//!    input's box. Everything runs in grid space `(p - lo) / s` (f64): the result does not depend on where the
//!    mesh sits (+1e6 offsets) or its units (x 0.001), up to rounding.
//! 2. *Sign* (`sdf.rs`): every node line parallel to x, y and z gets its signed triangle crossings (an exact-sign
//!    2D edge test with a symbolic tie-break, so a line through a shared edge or vertex is counted once: watertight
//!    on shared edges, seam-split copies included). The winding number at a node is the running sum along the line.
//!    A line whose crossings do not sum to zero (it passes a hole, a lone sheet or an inconsistent fold) is *leaky*
//!    and abstains; a node is inside when more non-abstaining axes say winding != 0 than say 0 (non-zero rule: a
//!    union of overlapping or self-intersecting closed parts, inverted parts included). Why not the generalised
//!    winding number: it is the more principled answer for open input, but needs a hierarchical (dipole) tree over
//!    the triangles for speed, i.e. a second BVH (`bvh.rs` is read-only in this lane), and its 0.5 threshold still
//!    keeps the cavity of an inverted inner skin; the three line sums cost O(crossings), are exact on closed input
//!    and the vote repairs holes seen along one or two axes. Why not plain ray parity with a majority over several
//!    directions: parity makes the overlap of two closed parts *outside* along every direction (two crossings), so
//!    a union of overlapping boxes gets an interior hole.
//! 3. *Cavities*: outside nodes not 6-connected to the grid border become inside (the inside of a double shell,
//!    an inverted inner skin, enclosed bubbles), so the result is the OUTER visible shell.
//!    *Thin shells* (a hollow double wall, mean thickness `2 |V| / A` below one cell): the flood reaches the hollow
//!    through holes and open sides. With [`VoxelParams::solid`] the enclosed nodes are filled too
//!    ([`sdf::fill_enclosed`]: lines that turn with the body, so the answer does not depend on how the input is
//!    turned). Without it nothing is filled; the report says when the surface is in pieces that the fill would join.
//! 4. *Band distance*: unsigned distance from the BVH of the visible input faces (`face_visibility` score > 0;
//!    all faces when visibility is off or finds none), only at the corner nodes of the cells the surface crosses,
//!    clamped to `band` cells, signed by step 2-3.
//! 5. *Extraction* (`extract.rs`): naive surface nets, one vertex per sheet per cell (split vertices where a
//!    cell holds several sheets), quads split along the shorter diagonal. Always closed and edge-manifold; no
//!    pinch vertices; consistently oriented outward.
//! 6. *Sharp features* (`sharp`, default off): each vertex moves to the minimiser of the QEF of its edge
//!    crossings and the normals of the nearest input faces (Ju et al. 2002 style, truncated pseudo-inverse around
//!    the mass point), a target only when it stays within its cell (+ half a cell); the move goes through the guard.
//! 7. *Projection* (`project`, default on): each vertex moves to its closest point on the visible input when that is
//!    within `project_max_cells` and the face's normal agrees with the vertex normal (cos >= `project_normal_min`),
//!    through the guard (`project_rounds` passes; a vertex short of its target retries from where it is).
//!
//! **Move guard** (`guard.rs`, L4ar; steps 6 and 7, vertices in index order, deterministic): a tentative move is
//! kept only when every incident face keeps cos > 0.1 to its surface-nets normal and a non-zero area, no edge of an
//! incident face becomes a fold (normal cos < -0.9), the vertex stays 1e-3 cell from every vertex it shares no face
//! with, and no incident face touches or crosses another face; otherwise it backs off to 1/2, 1/4, 1/8 of the move
//! and stays put when none passes. Surface nets output has no self-intersection, so neither has the result
//! (tested with exact predicates; the guard itself uses a tolerant floating-point test that errs towards refusing).
//!
//! **Memory bound.** Two estimates, both before any grid allocation, each a typed error above its bound. (1) Output
//! faces: `3 x visible area / cell^2` (the resolution rule) against [`VoxelParams::max_faces`]; peak memory is about
//! 200 bytes per output face for a single shell (about 4.0 GB at 19.2 M faces). (2) Sign stage: it allocates per line
//! crossing of ALL input faces, hidden ones included, estimated in one O(n) pass as
//! `sum over faces of (|n_x| + |n_y| + |n_z|) x area / cell^2` against [`VoxelParams::max_crossings`] (3e8: about 11
//! bytes per crossing measured). (3) Surface cells: closed parts that no ray sees (a cloud of bubbles) still make output
//! and pass (1) and (2), so after the sign stage the ACTUAL surface cell count (about 2 faces each, 1.96-2.05 measured) is
//! checked against `max_faces` too. Together, hidden geometry cannot raise the peak past what the bounds allow.
//!
//! **Thin parts.** A plate keeps a node layer inside along every axis line iff it is at least 1 cell thick, and its
//! inside nodes stay 6-connected (no tear) at any orientation iff it is at least sqrt(2) = 1.42 cells thick (worst
//! case: normal along a face diagonal; along a space diagonal 1.15 suffices). Thinner parts can vanish or break.
//! **Open input.** A lone open sheet encloses nothing and vanishes; a hole is closed where the other axes agree:
//! an open hemisphere becomes a closed half ball (its rim is capped by a flat-ish disk).

pub mod extract;
pub mod guard;
pub mod sdf;

use crate::bvh::Bvh;
use crate::decimate::{decimate, DecimateParams, DecimateStats};
use crate::math::*;
use crate::mesh::TriMesh;
use crate::visibility::{face_visibility, VisParams};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
pub use sdf::SignMethod;

/// Grid resolution.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resolution {
    /// Explicit cell size (mesh units).
    Cell(f64),
    /// About this many surface-nets triangles: `cell = sqrt(1.5 * 2 * A / n)` (A = visible input area; a surface nets
    /// surface has about (|nx| + |ny| + |nz|) A / s^2 quads, 1.5 on average over directions, 2 triangles each),
    /// clamped to [`VoxelParams::min_cell_rel`, `max_cell_rel`] x the longest box side.
    Faces(usize),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoxelParams {
    pub resolution: Resolution,
    /// Distance clamp in cells (the band where the distance is stored: corner nodes of the surface cells).
    pub band: f64,
    pub sign: SignMethod,
    /// Fill enclosed outside regions (hidden cavities and inner shells vanish). Default on.
    pub fill_cavities: bool,
    /// The input is a solid body: fill the hollow of a thin shell (see [`fill_thin_shell`]). Default off; needs
    /// `fill_cavities`.
    pub solid: bool,
    /// Project the vertices onto the visible input (step 7).
    pub project: bool,
    pub project_max_cells: f64,
    pub project_normal_min: f64,
    pub project_rounds: usize,
    /// Use `face_visibility` to restrict distance and projection targets to faces some camera sees.
    pub visibility: bool,
    /// View directions of that visibility pass (even, >= 2).
    pub vis_dirs: usize,
    /// QEF sharp-feature placement (step 6). Default off.
    pub sharp: bool,
    /// `Resolution::Faces` clamps (fractions of the longest box side).
    pub min_cell_rel: f64,
    pub max_cell_rel: f64,
    /// Refuse a grid with more nodes than this along an axis (an explicit `Cell` that is too fine).
    pub max_nodes_axis: usize,
    /// Empty node layers around the input box (>= 2).
    pub pad: usize,
    /// Refuse a cell whose estimated face count (`3 x visible area / cell^2`) is above this (memory bound).
    pub max_faces: usize,
    /// Refuse a cell whose estimated line crossings over ALL input faces, hidden ones included
    /// (`sum of (|n_x| + |n_y| + |n_z|) x area / cell^2`), is above this (sign stage memory bound, about 11 bytes each measured).
    pub max_crossings: usize,
}

impl Default for VoxelParams {
    fn default() -> Self {
        VoxelParams {
            resolution: Resolution::Faces(50_000),
            band: 2.0,
            sign: SignMethod::AxisVote,
            fill_cavities: true,
            solid: false,
            project: true,
            project_max_cells: 1.5,
            project_normal_min: 0.3,
            project_rounds: 2,
            visibility: true,
            vis_dirs: 16,
            sharp: false,
            min_cell_rel: 0.0025,
            max_cell_rel: 0.02,
            max_nodes_axis: 2048,
            pad: 2,
            max_faces: 20_000_000,
            max_crossings: 300_000_000,
        }
    }
}

/// What [`voxel_remesh`] did (counts, sizes, memory, seconds).
#[derive(Clone, Debug, Default, Serialize)]
pub struct VoxelReport {
    pub faces_in: usize,
    pub visible_faces_in: usize,
    /// area share of the input faces no camera sees (score == 0); 0 when visibility is off
    pub hidden_area_share_in: f64,
    pub visible_area_in: f64,
    pub resolution_rule: String,
    pub cell: f64,
    /// cell / longest box side
    pub cell_rel: f64,
    /// true when `Resolution::Faces` hit a clamp
    pub cell_clamped: bool,
    /// faces the memory bound expected (`3 x visible area / cell^2`)
    pub estimated_faces: f64,
    /// line crossings the sign stage expected over all faces (`sum of (|n_x| + |n_y| + |n_z|) x area / cell^2`)
    pub estimated_crossings: f64,
    /// world position of grid node (0, 0, 0); vertex `p` is in cell `floor((p - grid_origin) / cell)`
    pub grid_origin: [f64; 3],
    pub dims: [usize; 3],
    pub nodes: u64,
    pub bricks: usize,
    /// bricks with per-node sign data (a triangle touches them, or their lines disagree)
    pub active_bricks: usize,
    /// nodes in those bricks
    pub active_nodes: u64,
    pub crossings: [usize; 3],
    pub leaky_lines: [usize; 3],
    pub cavity_nodes_filled: u64,
    /// mean wall thickness of the input, `2 |V| / A`, in cells; below [`THIN_WALL_CELLS`] the input is a thin shell
    pub wall_cells: f64,
    /// nodes filled by `solid` in a thin shell (see `sdf::fill_enclosed` for the open-line test)
    pub shell_nodes_filled: u64,
    /// without `solid`: the number of pieces of a thin shell's surface that `solid` would make fewer (0: no such
    /// problem)
    pub thin_shell_pieces: usize,
    /// with `thin_shell_pieces`: the number of pieces `solid` would leave
    pub thin_shell_pieces_solid: usize,
    /// output components whose signed volume is not positive (inverted or flat fragments: a defect of the output)
    pub nonpositive_components: usize,
    pub conflict_fills: usize,
    pub surface_cells: usize,
    pub band_nodes: usize,
    pub split_cells: usize,
    pub vertices: usize,
    pub faces_out: usize,
    /// QEF moves kept whole / backed off (1/2, 1/4 or 1/8 kept) / refused by the guard
    pub sharp_moved: usize,
    pub sharp_backed_off: usize,
    pub sharp_rejected: usize,
    /// projection moves kept whole / backed off, summed over the rounds; vertices still short of their target after
    /// the last round; vertices without a projection target in the first round
    pub projected: usize,
    pub projection_backed_off: usize,
    pub projection_rejected: usize,
    pub not_projected: usize,
    /// refused tries of the move guard, by the first rule each broke (sharp and projection together)
    pub guard: guard::GuardStats,
    pub pinch_split: usize,
    pub components: usize,
    pub closed_manifold: bool,
    /// heap bytes of the sparse structures at their peak (sign bricks + line crossings + band + surface cells)
    pub sdf_bytes: usize,
    /// sdf_bytes / active_nodes
    pub bytes_per_active_node: f64,
    pub seconds_visibility: f64,
    pub seconds_sign: f64,
    pub seconds_extract: f64,
    pub seconds_project: f64,
    pub seconds: f64,
}

/// An input whose mean wall is thinner than this (cells) is a thin shell (see [`fill_thin_shell`]).
pub const THIN_WALL_CELLS: f64 = 1.0;

/// Fill what a thin shell encloses. With `solid` the fill is applied. Without it nothing changes, and the report
/// says when the surface is in several pieces that the fill would make fewer.
fn fill_thin_shell(
    sg: &mut sdf::SignGrid,
    cols: &[sdf::Columns; 3],
    (gpos, tris): (&[V3], &[[u32; 3]]),
    solid: bool,
    rep: &mut VoxelReport,
) {
    let before = if solid { 0 } else { extract::pieces(sg, &extract::surface_cells(sg)) };
    if !solid && before <= 1 {
        return;
    }
    let mut filled = sg.clone();
    let nodes = sdf::fill_enclosed(&mut filled, cols, gpos, tris);
    if nodes == 0 {
        return;
    }
    // pockets the filled nodes now close off
    let cavities = sdf::fill_cavities(&mut filled, cols);
    if solid {
        rep.shell_nodes_filled = nodes;
        rep.cavity_nodes_filled += cavities;
        *sg = filled;
    } else {
        // Simulate the same tunnel repair as a real --solid run, without charging its fills to this run.
        if let Ok(cells) = resolve_conflicts(&mut filled, cols, true, &mut VoxelReport::default()) {
            rep.thin_shell_pieces_solid = extract::pieces(&filled, &cells);
        }
    }
}

/// What is said when a thin shell breaks into `pieces` and [`VoxelParams::solid`] is off.
pub fn thin_shell_note(pieces: usize, with_solid: usize) -> String {
    let solid = if with_solid == 1 { "leaves one piece".to_string() } else { format!("leaves {with_solid} pieces") };
    format!("the wall is thinner than a cell and the surface is in {pieces} pieces: `--solid` {solid}, more faces or a finer cell keeps a thin shell")
}

/// What is said when an output has `n` components with zero or negative volume.
pub fn fragments_note(n: usize) -> String {
    format!("the output has {n} broken fragment(s) with zero or negative volume (inverted or flat), usually from parts thinner than a cell; check it before use")
}

/// Resolve sub-cell tunnels before counting or extracting the surface.
fn resolve_conflicts(
    sg: &mut sdf::SignGrid, cols: &[sdf::Columns; 3], fill_cavities: bool, rep: &mut VoxelReport,
) -> crate::Result<Vec<(u64, u8)>> {
    let mut cells = extract::surface_cells(sg);
    for _round in 0..64 {
        let conf = extract::conflict_nodes(sg, &cells);
        if conf.is_empty() {
            return Ok(cells);
        }
        for id in &conf {
            let q = sg.g.node_ijk(*id);
            if sg.set_inside(q[0], q[1], q[2]) {
                rep.conflict_fills += 1;
            }
        }
        if fill_cavities {
            rep.cavity_nodes_filled += sdf::fill_cavities(sg, cols);
        }
        cells = extract::surface_cells(sg);
    }
    if !extract::conflict_nodes(sg, &cells).is_empty() {
        return Err(crate::Error::Topology("voxel remesh: sub-cell tunnels remain after 64 fill rounds".into()));
    }
    Ok(cells)
}

fn invalid(s: String) -> crate::Error {
    crate::Error::Invalid(s)
}

fn validate(m: &TriMesh) -> crate::Result<()> {
    if m.triangles.is_empty() {
        return Err(invalid("voxel remesh: the input has no faces".into()));
    }
    crate::visibility::check_finite(m)?;
    if m.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= m.positions.len())) {
        return Err(invalid("voxel remesh: a face references a missing vertex".into()));
    }
    if m.area().partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(invalid(format!("voxel remesh: the input is degenerate (all {} faces have zero area)", m.n_faces())));
    }
    Ok(())
}

fn check_params(p: &VoxelParams) -> crate::Result<()> {
    let bad = |s: &str| Err(invalid(format!("voxel params: {s}")));
    match p.resolution {
        Resolution::Cell(c) if !(c.is_finite() && c > 0.0) => return bad("cell must be a finite number > 0"),
        Resolution::Faces(0) => return bad("target faces must be >= 1"),
        _ => {}
    }
    if !(p.band.is_finite() && p.band > 0.0) {
        return bad("band must be > 0");
    }
    if !(p.min_cell_rel > 0.0 && p.max_cell_rel >= p.min_cell_rel && p.max_cell_rel.is_finite()) {
        return bad("need 0 < min_cell_rel <= max_cell_rel");
    }
    if p.pad < 2 {
        return bad("pad must be >= 2");
    }
    if p.max_nodes_axis < 16 {
        return bad("max_nodes_axis must be >= 16");
    }
    if p.max_crossings < 4 {
        return bad("max_crossings must be >= 4");
    }
    if p.max_faces < 4 {
        return bad("max_faces must be >= 4");
    }
    if !(p.project_max_cells.is_finite() && p.project_max_cells >= 0.0) {
        return bad("project_max_cells must be >= 0");
    }
    Ok(())
}

/// Bounding box of the vertices used by faces.
fn face_bbox(m: &TriMesh) -> (V3, V3) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for t in &m.triangles {
        for &v in t {
            let q = m.positions[v as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
    }
    (lo, hi)
}

/// The cell size [`Resolution::Faces`] gives for `area` and the box's longest side, and whether a clamp bit.
pub fn cell_for_faces(area: f64, longest: f64, faces: usize, p: &VoxelParams) -> (f64, bool) {
    let raw = (3.0 * area / faces.max(1) as f64).sqrt();
    let (lo, hi) = (p.min_cell_rel * longest, p.max_cell_rel * longest);
    let c = raw.clamp(lo, hi);
    (c, c != raw)
}

/// The input faces `voxel_remesh` builds its distance and projection targets from: those seen from outside when
/// `p.visibility` is on (all faces when it is off, or when none is seen).
pub fn visible_faces(m: &TriMesh, p: &VoxelParams) -> crate::Result<Vec<bool>> {
    if p.visibility {
        let v = face_visibility(m, &VisParams { dirs: p.vis_dirs, ..Default::default() })?;
        let visible: Vec<bool> = v.score.iter().map(|&s| s > 0.0).collect();
        if visible.contains(&true) {
            return Ok(visible);
        }
    }
    Ok(vec![true; m.n_faces()])
}

/// Voxel remesh of `m`: closed, edge-manifold, outward-oriented surface of the outer shell (module docs).
/// Errors: empty / non-finite / degenerate input, bad params, a grid above `max_nodes_axis`, an input that
/// encloses no volume at this cell size.
pub fn voxel_remesh(m: &TriMesh, p: &VoxelParams) -> crate::Result<(TriMesh, VoxelReport)> {
    let t0 = std::time::Instant::now();
    validate(m)?;
    check_params(p)?;
    let mut rep = VoxelReport { faces_in: m.n_faces(), ..Default::default() };
    // FYM-P1: fraction = steps of 6 (visibility, columns, sign, distances, extract, finish)
    crate::progress::stage("voxelize");
    crate::progress::tick(0, 6);
    // 1. visibility (targets + area for the resolution rule)
    let face_area: Vec<f64> = (0..m.n_faces()).map(|f| m.face_area(f)).collect();
    let total_area: f64 = face_area.iter().sum();
    let visible = visible_faces(m, p)?;
    rep.visible_faces_in = visible.iter().filter(|&&x| x).count();
    rep.visible_area_in = face_area.iter().zip(&visible).filter(|x| *x.1).map(|x| x.0).sum();
    rep.hidden_area_share_in = if total_area > 0.0 { 1.0 - rep.visible_area_in / total_area } else { 0.0 };
    rep.seconds_visibility = t0.elapsed().as_secs_f64();
    // 2. grid
    let (bmin, bmax) = face_bbox(m);
    let longest = (0..3).map(|k| bmax[k] - bmin[k]).fold(0.0, f64::max);
    if longest.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(invalid("voxel remesh: the input has a zero-size bounding box".into()));
    }
    let (cell, clamped) = match p.resolution {
        Resolution::Cell(c) => {
            rep.resolution_rule = format!("cell {c}");
            (c, false)
        }
        Resolution::Faces(n) => {
            rep.resolution_rule = format!("faces {n}: cell = sqrt(3 x visible area / {n}) clamped to [{}, {}] x longest side", p.min_cell_rel, p.max_cell_rel);
            cell_for_faces(rep.visible_area_in, longest, n, p)
        }
    };
    let need = sdf::Grid::nodes_for(bmin, bmax, cell, p.pad);
    if need.iter().any(|&x| x > p.max_nodes_axis as f64) {
        return Err(invalid(format!(
            "voxel remesh: cell {cell} needs {:.0} x {:.0} x {:.0} nodes; the cap is {} per axis (use a larger cell)",
            need[0], need[1], need[2], p.max_nodes_axis
        )));
    }
    rep.estimated_faces = 3.0 * rep.visible_area_in / (cell * cell);
    if matches!(rep.estimated_faces.partial_cmp(&(p.max_faces as f64)), Some(std::cmp::Ordering::Greater) | None) {
        return Err(invalid(format!(
            "voxel remesh: cell {cell} would give about {:.3e} faces; the memory bound is {:.3e} (use a larger cell)",
            rep.estimated_faces, p.max_faces as f64
        )));
    }
    // the sign stage allocates per crossing of ALL faces (hidden ones too): O(n), no allocation
    let per_face: Vec<f64> = (0..m.n_faces())
        .into_par_iter()
        .map(|f| {
            let t = m.triangles[f];
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            // |cross| / 2 = area, so area x (|n_x| + |n_y| + |n_z|) = (|c_x| + |c_y| + |c_z|) / 2
            let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            0.5 * (cr[0].abs() + cr[1].abs() + cr[2].abs())
        })
        .collect();
    // fixed-order sum: a rayon `.sum()` reduces in a thread-dependent order, so the f64 result would jitter between runs
    let l1_area: f64 = per_face.iter().sum();
    rep.estimated_crossings = l1_area / (cell * cell);
    if matches!(rep.estimated_crossings.partial_cmp(&(p.max_crossings as f64)), Some(std::cmp::Ordering::Greater) | None) {
        return Err(invalid(format!(
            "voxel remesh: cell {cell} would give about {:.3e} line crossings over all faces (hidden ones included); the memory bound is {:.3e} (use a larger cell)",
            rep.estimated_crossings, p.max_crossings as f64
        )));
    }
    let g = sdf::Grid::new(bmin, bmax, cell, p.pad);
    rep.grid_origin = g.lo;
    rep.cell = cell;
    rep.cell_rel = cell / longest;
    rep.cell_clamped = clamped;
    rep.dims = g.n;
    rep.nodes = g.nodes();
    rep.bricks = g.bricks();
    let gpos: Vec<V3> = m.positions.par_iter().map(|q| g.to_grid(*q)).collect();
    // 3. sign
    let ts = std::time::Instant::now();
    crate::progress::tick(1, 6);
    let cols = [0, 1, 2].map(|a| sdf::build_columns(&g, &gpos, &m.triangles, a));
    rep.crossings = [0, 1, 2].map(|a| cols[a].crossings());
    rep.leaky_lines = [0, 1, 2].map(|a| cols[a].leaky);
    let cols_bytes: usize = cols.iter().map(|c| c.heap_bytes()).sum();
    let active = sdf::active_bricks(&g, &gpos, &m.triangles);
    crate::progress::tick(2, 6);
    let mut sg = sdf::sign_field(&g, &cols, &active, p.sign);
    rep.active_bricks = sg.active();
    rep.active_nodes = (sg.active() * sdf::BRICK.pow(3)) as u64;
    drop(active);
    let sign_bytes = sg.heap_bytes();
    if p.fill_cavities {
        rep.cavity_nodes_filled = sdf::fill_cavities(&mut sg, &cols);
        rep.wall_cells = sdf::mean_wall_cells(&g, &gpos, &m.triangles);
        if rep.wall_cells < THIN_WALL_CELLS {
            fill_thin_shell(&mut sg, &cols, (&gpos, &m.triangles), p.solid, &mut rep);
        }
    }
    let cells = resolve_conflicts(&mut sg, &cols, p.fill_cavities, &mut rep)?;
    drop(cols);
    rep.seconds_sign = ts.elapsed().as_secs_f64();
    if cells.is_empty() {
        return Err(invalid(format!(
            "voxel remesh: the input encloses no volume at cell {cell} (an open sheet, or parts thinner than a cell)"
        )));
    }
    rep.surface_cells = cells.len();
    // 3rd memory bound, exact: closed parts that no ray sees still make output (a cloud of bubbles), so the visible-area
    // estimate can be far too low. Surface nets gives about 2 triangles per surface cell (1.96-2.05 measured).
    let faces_expected = 2.0 * cells.len() as f64;
    if faces_expected > p.max_faces as f64 {
        return Err(invalid(format!(
            "voxel remesh: cell {cell} gives {} surface cells (about {faces_expected:.3e} faces, hidden closed parts included); the memory bound is {:.3e} (use a larger cell)",
            cells.len(), p.max_faces as f64
        )));
    }
    // 4. band distance on the visible faces
    let te = std::time::Instant::now();
    let vis_ids: Vec<u32> = (0..m.n_faces() as u32).filter(|&f| visible[f as usize]).collect();
    let vis_tris: Vec<[u32; 3]> = vis_ids.iter().map(|&f| m.triangles[f as usize]).collect();
    let bvh = Bvh::from_parts(gpos.clone(), vis_tris);
    let nodes = extract::band_nodes(&sg, &cells);
    rep.band_nodes = nodes.len();
    crate::progress::tick(3, 6);
    let dist = sdf::node_distances(&g, &bvh, &nodes, p.band);
    rep.sdf_bytes = sign_bytes.max(sg.heap_bytes()) + cols_bytes + nodes.capacity() * 8 + dist.capacity() * 4 + cells.capacity() * 16;
    rep.bytes_per_active_node = rep.sdf_bytes as f64 / rep.active_nodes.max(1) as f64;
    // 5. extraction
    crate::progress::tick(4, 6);
    let nets = extract::extract(&sg, &cells, &nodes, &dist, p.sharp)?;
    drop((nodes, dist, cells, sg));
    rep.split_cells = nets.split_cells;
    rep.seconds_extract = te.elapsed().as_secs_f64();
    let tp = std::time::Instant::now();
    let mut pos = nets.positions.clone();
    let tris = nets.triangles.clone();
    let n0: Vec<V3> = tris.par_iter().map(|t| tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize])).collect();
    let vt = vertex_faces(pos.len(), &tris);
    let mut guard = (p.sharp || p.project).then(|| guard::Guard::new(&pos, &tris, &n0, &vt));
    let input_normal = |prim: u32| -> V3 {
        let t = m.triangles[vis_ids[prim as usize] as usize];
        normalize(tri_normal_raw(gpos[t[0] as usize], gpos[t[1] as usize], gpos[t[2] as usize]))
    };
    // 6. sharp features
    if p.sharp {
        let targets: Vec<Option<V3>> = (0..pos.len())
            .into_par_iter()
            .map(|v| {
                let (s, e) = (nets.crossings_off[v] as usize, nets.crossings_off[v + 1] as usize);
                let pts = &nets.crossings[s..e];
                let nrm: Vec<V3> = pts.iter().map(|q| bvh.closest(*q).map(|h| input_normal(h.prim)).unwrap_or([0.0; 3])).collect();
                let x = qef(pts, &nrm, pos[v])?;
                let c = nets.vertex_cell[v];
                let inside = (0..3).all(|k| x[k] >= c[k] as f64 - 0.5 && x[k] <= c[k] as f64 + 1.5);
                inside.then_some(x)
            })
            .collect();
        let a = guard.as_mut().map(|g| g.apply(&mut pos, &targets)).ok_or_else(|| invalid("voxel remesh: no move guard".into()))?;
        rep.sharp_moved = a.moved;
        rep.sharp_backed_off = a.backed_off;
        rep.sharp_rejected = a.rejected;
    }
    // 7. projection
    if p.project {
        let vn = vertex_normals(pos.len(), &tris, &n0);
        let mut todo: Vec<bool> = vec![true; pos.len()];
        for round in 0..p.project_rounds.max(1) {
            let targets: Vec<Option<V3>> = (0..pos.len())
                .into_par_iter()
                .map(|v| {
                    if !todo[v] {
                        return None;
                    }
                    let h = bvh.closest(pos[v])?;
                    if h.dist2.sqrt() > p.project_max_cells || dot(input_normal(h.prim), vn[v]) < p.project_normal_min {
                        return None;
                    }
                    Some(h.point)
                })
                .collect();
            if round == 0 {
                rep.not_projected = targets.iter().filter(|t| t.is_none()).count();
            }
            let a = guard.as_mut().map(|g| g.apply(&mut pos, &targets)).ok_or_else(|| invalid("voxel remesh: no move guard".into()))?;
            rep.projected += a.moved;
            rep.projection_backed_off += a.backed_off;
            todo = a.short;
        }
        rep.projection_rejected = todo.iter().filter(|&&x| x).count();
    }
    if let Some(g) = guard {
        rep.guard = g.stats;
    }
    drop(bvh);
    rep.seconds_project = tp.elapsed().as_secs_f64();
    // world space
    let positions: Vec<V3> = pos.par_iter().map(|q| g.to_world(*q)).collect();
    let mut out = TriMesh::new(positions, tris);
    rep.pinch_split = out.split_pinch_vertices();
    let topo = crate::halfedge::topology_report(&out);
    rep.vertices = out.n_verts();
    rep.faces_out = out.n_faces();
    rep.components = topo.components;
    if rep.thin_shell_pieces_solid > 0 && rep.thin_shell_pieces_solid < rep.components {
        rep.thin_shell_pieces = rep.components;
    } else {
        rep.thin_shell_pieces_solid = 0;
    }
    rep.closed_manifold = topo.closed_manifold;
    rep.nonpositive_components = crate::watertight::topo_summary(&out).nonpositive_volume_components;
    if !topo.closed_manifold || rep.pinch_split > 0 {
        return Err(crate::Error::Topology(format!(
            "voxel remesh: internal error, the extracted surface is not a closed manifold ({} boundary, {} non-manifold, {} inconsistent edges, {} pinch vertices)",
            topo.boundary_edges, topo.nonmanifold_edges, topo.inconsistent_edges, rep.pinch_split
        )));
    }
    rep.seconds = t0.elapsed().as_secs_f64();
    Ok((out, rep))
}

pub(crate) fn vertex_faces(nv: usize, tris: &[[u32; 3]]) -> (Vec<u32>, Vec<u32>) {
    let mut off = vec![0u32; nv + 1];
    for t in tris {
        for &v in t {
            off[v as usize + 1] += 1;
        }
    }
    for i in 0..nv {
        off[i + 1] += off[i];
    }
    let mut fill = off.clone();
    let mut f = vec![0u32; off[nv] as usize];
    for (i, t) in tris.iter().enumerate() {
        for &v in t {
            f[fill[v as usize] as usize] = i as u32;
            fill[v as usize] += 1;
        }
    }
    (off, f)
}

fn vertex_normals(nv: usize, tris: &[[u32; 3]], n0: &[V3]) -> Vec<V3> {
    let mut vn = vec![[0.0; 3]; nv];
    for (t, n) in tris.iter().zip(n0) {
        for &v in t {
            vn[v as usize] = add(vn[v as usize], *n);
        }
    }
    vn.into_iter().map(normalize).collect()
}

/// Minimiser of sum (n_i . (x - p_i))^2 around the mass point (pseudo-inverse, eigenvalues below 0.1 x the largest
/// dropped). None when there is no usable normal.
fn qef(pts: &[V3], nrm: &[V3], _fallback: V3) -> Option<V3> {
    if pts.is_empty() {
        return None;
    }
    let mut c = [0.0; 3];
    for q in pts {
        c = add(c, *q);
    }
    let c = scale(c, 1.0 / pts.len() as f64);
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    let mut any = false;
    for (q, n) in pts.iter().zip(nrm) {
        if norm2(*n) == 0.0 {
            continue;
        }
        any = true;
        let d = dot(*n, sub(*q, c));
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += n[i] * n[j];
            }
            b[i] += n[i] * d;
        }
    }
    if !any {
        return None;
    }
    let (w, v) = jacobi3(a);
    let wmax = w.iter().fold(0.0f64, |x, y| x.max(y.abs()));
    let mut x = [0.0; 3];
    for k in 0..3 {
        if w[k].abs() > 0.1 * wmax && wmax > 0.0 {
            let vk = [v[0][k], v[1][k], v[2][k]];
            x = add(x, scale(vk, dot(vk, b) / w[k]));
        }
    }
    Some(add(c, x))
}

/// Eigen-decomposition of a symmetric 3x3 matrix (cyclic Jacobi): eigenvalues, eigenvectors as columns.
fn jacobi3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-15 {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut() {
                let (akp, akq) = (row[p], row[q]);
                row[p] = c * akp - s * akq;
                row[q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in v.iter_mut() {
                let (vkp, vkq) = (row[p], row[q]);
                row[p] = c * vkp - s * vkq;
                row[q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

// ------------------------------------------------------------------------------------------------------ ladder

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LadderParams {
    /// Output budgets (triangles), any order; each LOD is decimated from the one voxel surface.
    pub budgets: Vec<usize>,
    /// The voxel surface targets `oversample` x the largest budget (QEM works best from 4-10x).
    pub oversample: f64,
    /// Voxel params; `resolution` is used only when it is `Cell` (then it overrides the budget rule).
    pub voxel: VoxelParams,
    /// QEM (`decimate`) crease angle and constraint weight, as `fymesher decimate`.
    pub crease_deg: f64,
    pub crease_weight: f64,
}

impl Default for LadderParams {
    fn default() -> Self {
        LadderParams { budgets: vec![8000, 2000, 500], oversample: 8.0, voxel: VoxelParams::default(), crease_deg: 35.0, crease_weight: 100.0 }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LodReport {
    pub budget: usize,
    pub faces: usize,
    pub vertices: usize,
    pub closed_manifold: bool,
    pub components: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub decimate: DecimateStats,
}

/// `vc_ours`: one voxel remesh at the resolution of the largest budget (`Resolution::Faces(oversample x max)`,
/// unless `voxel.resolution` is an explicit `Cell`), then QEM (`decimate`, default creases) from that surface to
/// each budget. A closed mesh loses 2 faces per collapse, so an odd budget ends one below; a budget at or above
/// the voxel surface's face count returns it unchanged.
pub fn vc_ladder(m: &TriMesh, p: &LadderParams) -> crate::Result<(VoxelReport, Vec<(TriMesh, LodReport)>)> {
    if p.budgets.is_empty() {
        return Err(invalid("ladder: budgets must be a non-empty list of integers >= 4".into()));
    }
    if let Some(b) = p.budgets.iter().find(|&&b| b < 4) {
        return Err(invalid(format!("ladder: budget {b} is below 4 (a closed surface needs at least 4 triangles)")));
    }
    if !(p.oversample.is_finite() && p.oversample >= 1.0) {
        return Err(invalid("ladder: oversample must be >= 1".into()));
    }
    let max = *p.budgets.iter().max().unwrap_or(&1);
    let mut vp = p.voxel.clone();
    if !matches!(vp.resolution, Resolution::Cell(_)) {
        vp.resolution = Resolution::Faces(((max as f64) * p.oversample).round().max(1.0) as usize);
    }
    let (vm, vr) = voxel_remesh(m, &vp)?;
    let lods = p
        .budgets
        .iter()
        .map(|&b| {
            let (d, st) = decimate(&vm, &DecimateParams { target_faces: b, crease_deg: p.crease_deg, crease_weight: p.crease_weight, ..Default::default() });
            let topo = crate::halfedge::topology_report(&d);
            let r = LodReport {
                budget: b,
                faces: d.n_faces(),
                vertices: d.n_verts(),
                closed_manifold: topo.closed_manifold,
                components: topo.components,
                boundary_edges: topo.boundary_edges,
                nonmanifold_edges: topo.nonmanifold_edges,
                decimate: st,
            };
            (d, r)
        })
        .collect();
    Ok((vr, lods))
}
