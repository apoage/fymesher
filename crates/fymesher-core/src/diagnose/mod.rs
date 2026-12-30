//! FYM-DG1: `fymesher diagnose`, a read-only defect report: WHAT is wrong with a mesh and WHERE (ids + bounding boxes).
//!
//! The taxonomy follows Attene, Campen, Kobbelt 2013, "Polygon mesh repairing: an application perspective" (ACM
//! Computing Surveys 45(2)): connectivity defects (non-manifold edges, boundaries, isolated vertices, degenerate and
//! duplicate faces, T-junctions, inconsistent orientation) and geometric defects (self-intersections, double walls,
//! inverted / open / debris components). Every check names its published basis in [`METHODS`]; every cleanup hint
//! comes from the data table [`REMEDIES`] (commands of this repository, nothing generated).
//!
//! Order of work on the welded mesh (one pass each, one edge table, at most one BVH): edge census -> components ->
//! orientation -> UV charts -> (edge table dropped) -> duplicates / degenerate / isolated -> T-junctions -> non-manifold
//! clusters -> BVH: double walls, boundary loops pierced?, self-intersections (opt-in) -> (BVH dropped) -> watertight
//! summary ([`crate::watertight::topo_summary`], the repo's one definition). The input file is never written.

pub mod image;
pub mod layers;
pub mod mark;
pub mod plan;
pub mod tritri;

use crate::attrs::WedgeAttrs;
use crate::bvh::Bvh;
use crate::edges::{face_components, Dsu, EdgeTable};
use crate::math::*;
use crate::mesh::TriMesh;
use crate::visibility::{face_visibility, VisParams};
use crate::{Error, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::time::Instant;

/// Report format id (docs/schemas/diagnose.schema.json).
pub const FORMAT: &str = "fymesher-diagnose/1";
/// At most this many component rows are listed (all of them below it).
pub const COMPONENT_ROWS_MAX: usize = 100_000;
/// Seed faces kept per defect class for `--mark` (before the ring growth); a longer list is thinned by an even
/// stride over face ids (FYM-DG2: spread over the mesh, not the first N).
pub const MARK_SEEDS_MAX: usize = 1_000_000;
/// FYM-DG2: the component holding at least this share of the mesh area (or of its faces) is the BODY, whatever its
/// defects (they become `flags`).
pub const BODY_MIN_SHARE: f64 = 0.5;
/// FYM-DG2: an open component is a SHEET (`open_sheet`) when its boundary length / sqrt(area) is at least this (a
/// flat disc: 2 sqrt(pi) = 3.5; a hemisphere: sqrt(2 pi) = 2.5; a sphere with a hole of radius rho: 1.77 rho / r, so
/// 1.0 = a hole of radius ~0.56 r). Below it the component is a closed shape with holes and keeps its solid class
/// plus the `open` flag.
pub const SHEET_MIN_BOUNDARY_RATIO: f64 = 1.0;

/// Knobs of the report (CLI flags of `fymesher diagnose`).
#[derive(Clone, Debug)]
pub struct DiagParams {
    /// Worst items listed per section (clusters, loops, T-junctions, ...).
    pub max_list: usize,
    /// A closed component whose area is below this share of the total area is `debris`.
    pub debris_area_share: f64,
    /// T-junction tolerance, relative to the bounding-box diagonal (scene_score.py `t_junctions`: 1e-5).
    pub tjunction_rel_eps: f64,
    /// Double-wall gap, relative to the diagonal (scene_score.py `double_walls`: 0.004).
    pub double_wall_rel_gap: f64,
    /// Double-wall normals: `dot < -min_cos` (scene_score.py: 0.9).
    pub double_wall_min_cos: f64,
    /// A boundary loop is planar when every vertex lies within this share of the loop's box diagonal of its Newell plane.
    pub planar_rel_tol: f64,
    /// Count intersecting face pairs (BVH broad phase + Moller 1997); opt-in.
    pub self_intersections: bool,
    /// Visibility pass (hidden components, non-manifold edges on hidden layers); opt-in.
    pub visibility: Option<VisParams>,
    /// UV overlap check of the input's first UV set; opt-in.
    pub uv_overlaps: bool,
    /// Collect the face lists `--mark` needs.
    pub collect_marks: bool,
    /// FYM-DG2: layer pass (double shell / inner part / cavity per component pair); on by default.
    pub layers: bool,
}

impl Default for DiagParams {
    fn default() -> Self {
        DiagParams {
            max_list: 20,
            debris_area_share: 1e-3,
            tjunction_rel_eps: 1e-5,
            double_wall_rel_gap: 0.004,
            double_wall_min_cos: 0.9,
            planar_rel_tol: 0.01,
            self_intersections: false,
            visibility: None,
            uv_overlaps: false,
            collect_marks: false,
            layers: true,
        }
    }
}

/// (check, published basis or repo source) for the report's `methods` list.
pub const METHODS: &[(&str, &str)] = &[
    ("taxonomy", "Attene, Campen, Kobbelt 2013, Polygon mesh repairing: an application perspective, ACM Comput. Surv. 45(2)"),
    ("edges", "CSR edge table (crate::edges): faces per undirected edge; 1 = boundary, >2 = non-manifold"),
    ("components", "edge-connected faces (union-find); signed volume by the divergence theorem about the bbox centre"),
    ("orientation", "union-find with parity over two-face edges: faces to flip = the smaller side of each patch"),
    ("boundary_loops", "boundary-edge walk; planarity against the Newell normal; pierced = a mesh face (sharing no loop vertex) meets the loop's centroid fan (Moller 1997)"),
    ("duplicates", "rotation-normalised vertex triples (crate::clean, FYM-A11)"),
    ("degenerate", "repeated vertex index (file), collapsed by the weld, zero area (|cross| < 1e-14, times bbox diagonal^2 below diagonal 1; crate::clean::face_nc)"),
    ("t_junctions", "port of scripts/structure/owner_scene/scene_score.py t_junctions: a vertex inside a boundary edge it does not belong to"),
    ("double_walls", "port of scene_score.py double_walls (opposite normals dot < -0.9 within 0.004 x diag, no shared vertex); candidates by BVH rays along +-normal"),
    ("self_intersections", "BVH box broad phase + Moller 1997 triangle-triangle test; pairs sharing a vertex are skipped"),
    ("nonmanifold_clusters", "union-find over the vertices of non-manifold edges"),
    ("uv_charts", "faces joined across two-face edges whose corner UVs match bit-for-bit at both ends"),
    ("uv_overlaps", "crate::uv stage-4 check: exact separating-axis test on a uniform grid (as scripts/uv/uv_metrics.py)"),
    ("watertight", "crate::watertight::topo_summary (the WATERTIGHT RULE definition, FYM-WT1)"),
    ("visibility", "crate::visibility ray-escape score; hidden = score 0"),
    ("component_roles", "FYM-DG2: body = the component with >= 0.5 of the area or faces (defects as flags); open_sheet only when boundary length / sqrt(area) >= 1.0"),
    ("layers", "FYM-DG2: central ray of the shape-diameter function (Shapira, Shamir, Cohen-Or 2008) (Vis. Comput. 24(4) 2008, doi 10.1007/s00371-007-0197-5) on both sides of each face; per component pair the gap distribution (offset = narrow gap; FYM-DG2's own criterion), coverage, area ratio, bbox nesting + enclosed-volume sign"),
    ("plan", "FYM-DG2: data table diagnose::plan::PLAN_RULES (conditions on measured numbers -> one command of this repo, ordered)"),
];

/// One cleanup command of this repository that addresses a finding (`<in>` = the input path).
pub struct Remedy {
    pub finding: &'static str,
    pub command: &'static str,
    pub does: &'static str,
}

/// The finding -> command table of the VERDICT block (data, never generated text). Wording of `does` is from the
/// parameter docs of `CleanParams`, `fymesher voxel --help` and `fymesher uv --help`.
pub const REMEDIES: &[Remedy] = &[
    Remedy { finding: "nonmanifold_edges", command: "fymesher clean <in> -o clean.glb", does: "fix_nonmanifold (default on): detach the extra faces of non-manifold edges (keep one consistently oriented pair)" },
    Remedy { finding: "nonmanifold_edges", command: "fymesher clean <in> -o clean.glb --params '{\"cut_nonmanifold\": true}'", does: "cut every edge with more than two faces into manifold edges (Gueziec, Taubin, Lazarus, Horn 2001)" },
    Remedy { finding: "nonmanifold_edges", command: "fymesher voxel <in> -o voxel.glb --faces <N>", does: "voxel remesh of the outer visible shell (closed, manifold)" },
    Remedy { finding: "boundary_loops", command: "fymesher clean <in> -o clean.glb", does: "seal (default on): fill open loops (Liepa 2003), big loops refused when pierced" },
    Remedy { finding: "boundary_loops", command: "fymesher clean <in> -o clean.glb --params '{\"fill\": \"fair\"}'", does: "seal with refined and faired fill patches" },
    Remedy { finding: "boundary_loops", command: "fymesher voxel <in> -o voxel.glb --faces <N>", does: "voxel remesh of the outer visible shell (closed, manifold)" },
    Remedy { finding: "inverted_components", command: "fymesher clean <in> -o clean.glb", does: "strip (default on): drop non-largest components with volume <= 0 or small" },
    Remedy { finding: "inverted_components", command: "fymesher voxel <in> -o voxel.glb --faces <N>", does: "voxel remesh of the outer visible shell (closed, manifold)" },
    Remedy { finding: "debris_components", command: "fymesher clean <in> -o clean.glb", does: "strip (default on): drop non-largest components with volume <= 0 or small (strip_max_tris 64)" },
    Remedy { finding: "inner_hidden_components", command: "fymesher clean <in> -o clean.glb", does: "visibility drop: faces no view ray escapes from are dropped (T210)" },
    Remedy { finding: "inner_hidden_components", command: "fymesher visibility <in> --glb vis.glb", does: "per-face visibility as vertex colour (red = hidden) to inspect first" },
    Remedy { finding: "open_sheet_components", command: "fymesher clean <in> -o clean.glb", does: "seal (default on): fill open loops (Liepa 2003)" },
    Remedy { finding: "flat_shell_components", command: "fymesher clean <in> -o clean.glb", does: "strip (default on): drop non-largest components with volume <= 0 or small" },
    Remedy { finding: "inconsistent_orientation", command: "fymesher clean <in> -o clean.glb", does: "fix_orientation (default on): consistent face orientation per component (majority of the visibility orientation wins)" },
    Remedy { finding: "duplicate_faces", command: "fymesher clean <in> -o clean.glb --params '{\"cut_nonmanifold\": true}'", does: "same-winding duplicate faces are dropped once before the cut" },
    Remedy { finding: "duplicate_faces", command: "fymesher clean <in> -o clean.glb", does: "fix_nonmanifold (default on): detach the extra faces of non-manifold edges" },
    Remedy { finding: "degenerate_faces", command: "fymesher clean <in> -o clean.glb", does: "weld (1e-6 mesh units): vertices in one cell merge, faces that collapse are dropped" },
    Remedy { finding: "double_walls", command: "fymesher clean <in> -o clean.glb", does: "visibility drop + repairs: the hidden side of a double shell is dropped (T210)" },
    Remedy { finding: "double_walls", command: "fymesher voxel <in> -o voxel.glb --faces <N>", does: "voxel remesh of the outer visible shell (closed, manifold)" },
    Remedy { finding: "double_shell_layers", command: "fymesher run recipes/gallery/generated_consolidate.json <in> -o consolidated", does: "generated-mesh consolidation: one outer skin, buried layers removed (FYM-GM1)" },
    Remedy { finding: "double_shell_layers", command: "fymesher clean <in> -o clean.glb --params '{\"close\": \"outer\"}'", does: "clean + closing rounds + skin.outer: hidden layers dropped, outer skin closed (FYM-C1)" },
    Remedy { finding: "t_junctions", command: "fymesher voxel <in> -o voxel.glb --faces <N>", does: "voxel remesh of the outer visible shell (closed, manifold); no command in this repo stitches T-junctions in place" },
    Remedy { finding: "self_intersections", command: "fymesher voxel <in> -o voxel.glb --faces <N>", does: "voxel remesh of the outer visible shell (closed, manifold); no command in this repo resolves intersections in place" },
    Remedy { finding: "uv_flipped_faces", command: "fymesher uv <in> -o uv.glb", does: "new UV unwrap: 0 flipped and 0 overlapping UV triangles, every UV in [0, 1]" },
    Remedy { finding: "uv_overlap_faces", command: "fymesher uv <in> -o uv.glb", does: "new UV unwrap: 0 flipped and 0 overlapping UV triangles, every UV in [0, 1]" },
];

/// Mark classes in priority order (a face in several classes takes the first) with their colour (linear RGB).
pub const MARK_CLASSES: &[(&str, [f32; 3])] = &[
    ("self_intersection", [1.0, 0.0, 1.0]),
    ("nonmanifold", [1.0, 0.0, 0.0]),
    ("boundary", [1.0, 0.55, 0.0]),
    ("t_junction", [1.0, 1.0, 0.0]),
    ("duplicate", [0.0, 1.0, 1.0]),
    ("degenerate", [0.5, 0.0, 1.0]),
    ("orientation", [0.0, 0.3, 1.0]),
    ("inverted_component", [0.0, 0.0, 0.5]),
    ("double_wall", [0.0, 0.8, 0.2]),
    ("debris_component", [0.6, 0.3, 0.1]),
];

/// Neutral colour of the ring faces around the defects in a `--mark` file.
pub const MARK_CONTEXT_COLOR: [f32; 3] = [0.6, 0.6, 0.6];

/// Face lists per mark class (welded face ids), filled when [`DiagParams::collect_marks`].
#[derive(Clone, Debug, Default)]
pub struct Marks {
    pub classes: Vec<(&'static str, Vec<u32>)>,
    /// FYM-DG2: faces flagged per class before any thinning (a face in several classes counts in each).
    pub totals: Vec<(&'static str, usize)>,
}

impl Marks {
    fn add(&mut self, on: bool, class: &'static str, faces: impl IntoIterator<Item = u32>) {
        if !on {
            return;
        }
        let mut v: Vec<u32> = faces.into_iter().collect();
        if v.is_empty() {
            return;
        }
        let total = v.len();
        if v.len() > MARK_SEEDS_MAX {
            // even stride over the list (spread over the mesh, not the first N)
            let n = v.len();
            v = (0..MARK_SEEDS_MAX).map(|i| v[i * n / MARK_SEEDS_MAX]).collect();
        }
        match self.totals.iter_mut().find(|(c, _)| *c == class) {
            Some((_, t)) => *t += total,
            None => self.totals.push((class, total)),
        }
        match self.classes.iter_mut().find(|(c, _)| *c == class) {
            Some((_, l)) => {
                let room = MARK_SEEDS_MAX.saturating_sub(l.len());
                l.extend(v.into_iter().take(room));
            }
            None => self.classes.push((class, v)),
        }
    }
}

/// What the loader stage hands over: the raw mesh's attribute summary (computed before the weld) and the first UV
/// set per raw face for the chart count.
#[derive(Clone, Debug, Default)]
pub struct AttrStage {
    pub summary: Value,
    /// TEXCOORD_0 per raw corner (`3 * raw_face + c`), empty when absent.
    pub uv0: Vec<[f32; 2]>,
}

/// Load for diagnose: the attribute loader (one read: geometry + UVs, normals, colours, materials), falling back to
/// the plain loader (same errors as `info`) when the attribute tables cannot be read. Returns the raw mesh, the
/// tables and notes.
pub fn load(path: &std::path::Path, reg: &crate::registry::Registry) -> Result<(TriMesh, WedgeAttrs, Vec<String>)> {
    let mut notes = Vec::new();
    crate::io::check_regular_file("input file", path)?;
    match crate::attrs::load_attrs(path) {
        Ok((m, w)) if crate::io::validate(&m).is_ok() => Ok((m, w, notes)),
        Ok(_) => Ok((crate::io::load_checked(path, reg)?, WedgeAttrs::default(), notes)),
        Err(e) => {
            let m = crate::io::load_checked(path, reg)?;
            notes.push(format!("attributes not read ({e}); geometry from the plain loader"));
            Ok((m, WedgeAttrs::default(), notes))
        }
    }
}

fn r6(x: f64) -> f64 {
    if x.is_finite() {
        let s = 10f64.powi(6 - x.abs().log10().ceil().max(-300.0) as i32);
        if s.is_finite() && s > 0.0 {
            return (x * s).round() / s;
        }
    }
    x
}

fn bbox_json(lo: V3, hi: V3) -> Value {
    json!([lo.map(r6), hi.map(r6)])
}

/// Per edge-connected component (`lab`, `nc` labels): area, signed volume about `centre` and bbox (FYM-DG3: one
/// definition for diagnose's component rows and for `clean`'s `keep_inner_parts` via [`layers::inner_part_components`]).
pub(crate) fn component_sums(pos: &[V3], tris: &[[u32; 3]], lab: &[u32], nc: usize, centre: V3) -> (Vec<f64>, Vec<f64>, Vec<V3>, Vec<V3>) {
    let mut c_area = vec![0.0f64; nc];
    let mut c_vol = vec![0.0f64; nc];
    let mut c_lo = vec![EMPTY_LO; nc];
    let mut c_hi = vec![EMPTY_HI; nc];
    for (f, t) in tris.iter().enumerate() {
        let c = lab[f] as usize;
        let (a, b, cc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        c_area[c] += 0.5 * norm(tri_normal_raw(a, b, cc));
        let (a0, b0, c0) = (sub(a, centre), sub(b, centre), sub(cc, centre));
        c_vol[c] += dot(a0, cross(b0, c0)) / 6.0;
        for q in [a, b, cc] {
            grow(&mut c_lo[c], &mut c_hi[c], q);
        }
    }
    (c_area, c_vol, c_lo, c_hi)
}

/// Sign of a component's enclosed volume: `+`, `-`, or `0` within 1e-9 x (bbox diagonal)^3.
pub(crate) fn volume_sign(vol: f64, lo: V3, hi: V3) -> &'static str {
    let eps = 1e-9 * dist(lo, hi).powi(3);
    if vol > eps {
        "+"
    } else if vol < -eps {
        "-"
    } else {
        "0"
    }
}

fn grow(lo: &mut V3, hi: &mut V3, p: V3) {
    for k in 0..3 {
        lo[k] = lo[k].min(p[k]);
        hi[k] = hi[k].max(p[k]);
    }
}

const EMPTY_LO: V3 = [f64::INFINITY; 3];
const EMPTY_HI: V3 = [f64::NEG_INFINITY; 3];

/// Attribute summary of the RAW mesh (before the weld): UV sets, UV0 sign census / flips / charts / overlaps, normals
/// opposed to the winding, colours, materials, textures with size and format. Moves `uv0` out of `w`; drops the other
/// tables.
pub fn attribute_stage(m: &TriMesh, mut w: WedgeAttrs, uv_overlaps: bool, notes: &[String]) -> AttrStage {
    let nf = m.n_faces();
    let tri = |f: usize| m.tri(f);
    let uv_sets = usize::from(!w.uv0.is_empty()) + w.uv_extra.iter().filter(|t| !t.is_empty()).count();
    // normals opposed to the face winding (per corner, dot < 0)
    let opposed = if w.normal.is_empty() {
        Value::Null
    } else {
        let n = (0..nf)
            .into_par_iter()
            .map(|f| {
                let (a, b, c) = tri(f);
                let fnrm = tri_normal_raw(a, b, c);
                (0..3)
                    .filter(|&k| {
                        let q = w.normal[3 * f + k];
                        dot([q[0] as f64, q[1] as f64, q[2] as f64], fnrm) < 0.0
                    })
                    .count()
            })
            .sum::<usize>();
        json!(n)
    };
    let has_normals = !w.normal.is_empty();
    w.normal = Vec::new();
    let has_colors = !w.color0.is_empty();
    w.color0 = Vec::new();
    w.uv_extra = Vec::new();
    w.skin = Vec::new();
    // UV0 census
    let uv0 = std::mem::take(&mut w.uv0);
    let uv = if uv0.is_empty() {
        Value::Null
    } else {
        let signed = |f: usize| -> f64 {
            let (p, q, r) = (uv0[3 * f], uv0[3 * f + 1], uv0[3 * f + 2]);
            let (p, q, r) = ([p[0] as f64, p[1] as f64], [q[0] as f64, q[1] as f64], [r[0] as f64, r[1] as f64]);
            0.5 * ((q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]))
        };
        let (pos, neg, zero) = (0..nf)
            .into_par_iter()
            .map(|f| {
                let s = signed(f);
                (usize::from(s > 1e-12), usize::from(s < -1e-12), usize::from(s.abs() <= 1e-12))
            })
            .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let outside = uv0.par_iter().filter(|u| !(0.0..=1.0).contains(&u[0]) || !(0.0..=1.0).contains(&u[1])).count();
        let overlaps = if uv_overlaps {
            let tris: Vec<[[f64; 2]; 3]> =
                (0..nf).map(|f| [0, 1, 2].map(|k| [uv0[3 * f + k][0] as f64, uv0[3 * f + k][1] as f64])).collect();
            json!(crate::uv::overlap_faces(&tris, 1e-9).len())
        } else {
            Value::Null
        };
        json!({"positive_faces": pos, "negative_faces": neg, "zero_area_faces": zero, "flipped_faces": pos.min(neg),
               "corners_outside_01": outside, "overlap_faces": overlaps, "charts": Value::Null,
               "flipped_within_charts": Value::Null})
    };
    // materials: faces per material
    let mut per_mat = vec![0usize; w.materials.len()];
    for &k in &w.material {
        if let Some(c) = per_mat.get_mut(k as usize) {
            *c += 1;
        }
    }
    let materials: Vec<Value> = w
        .materials
        .iter()
        .enumerate()
        .map(|(i, mr)| json!({"index": i, "name": mr.name, "faces": per_mat[i]}))
        .collect();
    let textures = textures_json(&w);
    let mut all_notes: Vec<String> = notes.to_vec();
    all_notes.extend(w.notes.iter().cloned());
    let summary = json!({
        "uv_sets": uv_sets, "uv0": uv, "normals": has_normals, "normals_opposed_corners": opposed,
        "colors": has_colors, "materials": materials, "textures": textures, "notes": all_notes,
    });
    AttrStage { summary, uv0 }
}

fn textures_json(w: &WedgeAttrs) -> Vec<Value> {
    let mut out = Vec::new();
    if let Some(g) = &w.gltf_src {
        for (i, im) in g.images.iter().enumerate() {
            let mime = im.get("mimeType").and_then(Value::as_str).map(str::to_string);
            let (source, s) = match (g.image_bytes.get(i).and_then(Option::as_ref), g.image_files.get(i).and_then(Option::as_ref)) {
                (Some(b), _) => ("embedded", image::sniff(b)),
                (None, Some(p)) => match image::head_of_file(p, 4 << 20) {
                    Some(h) => ("file", image::sniff(&h)),
                    None => ("missing_file", None),
                },
                _ => ("unread", None),
            };
            out.push(json!({"image": i, "name": im.get("name"), "source": source, "mime": mime,
                "format": s.map(|x| x.0), "width": s.map(|x| x.1), "height": s.map(|x| x.2)}));
        }
    }
    if let Some(o) = &w.obj_src {
        for (mi, b) in o.blocks.iter().enumerate() {
            let Some(b) = b else { continue };
            for l in &b.lines {
                let mut it = l.split_whitespace();
                let Some(stmt) = it.next() else { continue };
                let low = stmt.to_ascii_lowercase();
                if !(low.starts_with("map_") || low == "bump" || low == "disp" || low == "norm" || low == "decal") {
                    continue;
                }
                let Some(name) = l.split_whitespace().next_back().filter(|n| *n != stmt) else { continue };
                let p = b.lib_dir.join(name);
                let head = image::head_of_file(&p, 4 << 20);
                let s = head.as_deref().and_then(image::sniff);
                out.push(json!({"material": mi, "statement": stmt, "file": name,
                    "source": if head.is_some() { "file" } else { "missing_file" },
                    "format": s.map(|x| x.0), "width": s.map(|x| x.1), "height": s.map(|x| x.2)}));
            }
        }
    }
    out
}

/// The weld of `info` (`tol > 0`: grid weld within tol; else exact duplicates), keeping the raw face id of every
/// surviving face. Returns (raw face id per welded face, faces with a repeated index in the file, faces collapsed by
/// the weld). Same faces, same order as `drivers::load::weld`.
pub fn weld_keep(m: &mut TriMesh, tol: f64) -> Result<(Vec<u32>, usize, usize)> {
    let raw = std::mem::take(&mut m.triangles);
    let deg = |t: &[u32; 3]| t[0] == t[1] || t[1] == t[2] || t[0] == t[2];
    let deg_raw = raw.iter().filter(|t| deg(t)).count();
    let remap = m.weld(if tol > 0.0 { tol } else { 0.0 });
    let mut keep = Vec::with_capacity(raw.len());
    let mut tris = Vec::with_capacity(raw.len());
    for (f, t) in raw.iter().enumerate() {
        let t2 = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
        if !deg(&t2) {
            tris.push(t2);
            keep.push(f as u32);
        }
    }
    let collapsed = raw.len() - deg_raw - tris.len();
    drop(raw);
    m.triangles = tris;
    if m.n_faces() == 0 {
        let w = if (1e-4..1e6).contains(&tol) { tol.to_string() } else { format!("{tol:e}") };
        return Err(Error::Invalid(format!("--weld {w} collapsed the mesh to 0 faces (use a tolerance well below the mesh size)")));
    }
    Ok((keep, deg_raw, collapsed))
}

/// Union-find with parity (orientation patches).
struct ParityDsu {
    p: Vec<u32>,
    par: Vec<u8>,
}

impl ParityDsu {
    fn new(n: usize) -> Self {
        ParityDsu { p: (0..n as u32).collect(), par: vec![0; n] }
    }
    fn find(&mut self, x: u32) -> (u32, u8) {
        let (mut r, mut acc) = (x, 0u8);
        while self.p[r as usize] != r {
            acc ^= self.par[r as usize];
            r = self.p[r as usize];
        }
        let (mut y, mut py) = (x, acc);
        while y != r {
            let next = self.p[y as usize];
            let pn = py ^ self.par[y as usize];
            self.p[y as usize] = r;
            self.par[y as usize] = py;
            y = next;
            py = pn;
        }
        (r, acc)
    }
    /// Join a and b with relative parity `rel`; false when they are joined already with the other parity.
    fn union(&mut self, a: u32, b: u32, rel: u8) -> bool {
        let ((ra, pa), (rb, pb)) = (self.find(a), self.find(b));
        if ra == rb {
            return pa ^ pb == rel;
        }
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.p[hi as usize] = lo;
        self.par[hi as usize] = pa ^ pb ^ rel;
        true
    }
}

/// The full report of the welded mesh `m` (taken by value for the BVH, given back). `attr`: the loader stage's
/// summary with UV0 per raw face and `keep` (raw face id per welded face); `head`: input facts the caller adds
/// (path, weld, loader counts) merged at the top.
/// FYM-I14: number of `tick(...)` stages of [`diagnose`] (the progress total).
const DIAG_STAGES: usize = 16;

pub fn diagnose(m: TriMesh, p: &DiagParams, attr: Option<(AttrStage, &[u32])>, head: Value) -> Result<(Value, Marks, TriMesh)> {
    let t_all = Instant::now();
    let mut secs = serde_json::Map::new();
    let mut lap = Instant::now();
    // FYM-I14: the per-stage hook is also the progress tick + cancel checkpoint (16 stages at most: 14 always (FYM-DG2: + layers), plus
    // the opt-in visibility and self-intersection passes)
    crate::progress::stage("diagnose");
    crate::progress::tick(0, DIAG_STAGES);
    let mut n_done = 0usize;
    let mut tick = |name: &str, lap: &mut Instant| {
        secs.insert(name.to_string(), json!((lap.elapsed().as_secs_f64() * 1000.0).round() / 1000.0));
        n_done += 1;
        crate::progress::detail("step", json!(name));
        crate::progress::tick(n_done.min(DIAG_STAGES), DIAG_STAGES);
        *lap = Instant::now();
    };
    let marks_on = p.collect_marks;
    let mut marks = Marks::default();
    let nf = m.n_faces();
    let nv = m.n_verts();
    let (bb_lo, bb_hi) = m.bbox();
    let diag = m.bbox_diag();
    let total_area: f64 = (0..nf).into_par_iter().map(|f| m.face_area(f)).sum();
    let centre = [(bb_lo[0] + bb_hi[0]) * 0.5, (bb_lo[1] + bb_hi[1]) * 0.5, (bb_lo[2] + bb_hi[2]) * 0.5];

    // ---- visibility (opt-in) ----
    let hidden: Option<Vec<bool>> = match &p.visibility {
        Some(vp) => {
            let v = face_visibility(&m, vp)?;
            Some(v.score.iter().map(|&s| s <= 0.0).collect())
        }
        None => None,
    };
    if hidden.is_some() {
        tick("visibility", &mut lap);
    }

    // ---- edge census ----
    let tris = &m.triangles;
    let et = EdgeTable::build(tris);
    let mut hist: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    let mut boundary_edges: Vec<(u32, u32)> = Vec::new();
    let mut nm_edges: Vec<u32> = Vec::new(); // edge ids
    let mut inconsistent = 0usize;
    for e in 0..et.len() {
        let s = et.incidences(e);
        match s.len() {
            1 => boundary_edges.push(crate::edges::unkey(et.keys[e])),
            2 => {
                if EdgeTable::forward(tris, s[0]) == EdgeTable::forward(tris, s[1]) {
                    inconsistent += 1;
                }
            }
            d => {
                *hist.entry(d).or_default() += 1;
                nm_edges.push(e as u32);
            }
        }
    }
    let n_edges = et.len();
    let mut nm_face = vec![false; nf];
    let mut nm_hidden = 0usize;
    for &e in &nm_edges {
        let s = et.incidences(e as usize);
        for &i in s {
            nm_face[(i >> 2) as usize] = true;
        }
        if let Some(h) = &hidden {
            if s.iter().all(|&i| h[(i >> 2) as usize]) {
                nm_hidden += 1;
            }
        }
    }
    let nm_faces = nm_face.iter().filter(|x| **x).count();
    marks.add(marks_on, "nonmanifold", (0..nf as u32).filter(|&f| nm_face[f as usize]));
    drop(nm_face);
    let nm_endpoints: Vec<(u32, u32)> = nm_edges.iter().map(|&e| crate::edges::unkey(et.keys[e as usize])).collect();
    drop(nm_edges);
    tick("edges", &mut lap);

    // ---- components ----
    let (lab, sizes) = face_components(tris, &et, |_| true);
    let nc = sizes.len();
    let (c_area, c_vol, c_lo, c_hi) = component_sums(&m.positions, tris, &lab, nc, centre);
    let mut c_bnd = vec![0usize; nc];
    let mut c_nm = vec![0usize; nc];
    let mut c_blen = vec![0.0f64; nc];
    let mut c_hidden = vec![0usize; nc];
    if let Some(h) = &hidden {
        for (f, &hf) in h.iter().enumerate() {
            if hf {
                c_hidden[lab[f] as usize] += 1;
            }
        }
    }
    for e in 0..et.len() {
        let s = et.incidences(e);
        let c = lab[(s[0] >> 2) as usize] as usize;
        match s.len() {
            1 => {
                c_bnd[c] += 1;
                let (a, b) = crate::edges::unkey(et.keys[e]);
                c_blen[c] += dist(m.positions[a as usize], m.positions[b as usize]);
            }
            2 => {}
            _ => c_nm[c] += 1,
        }
    }
    // FYM-DG2: the body = the largest component by area when it holds >= BODY_MIN_SHARE of the area or of the faces
    let body: Option<usize> = (0..nc)
        .max_by(|&a, &b| c_area[a].total_cmp(&c_area[b]).then(b.cmp(&a)))
        .filter(|&c| c_area[c] >= BODY_MIN_SHARE * total_area || sizes[c] as f64 >= BODY_MIN_SHARE * nf as f64);
    let mut role_count: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for k in ["body", "part", "sheet", "debris"] {
        role_count.insert(k, 0);
    }
    let mut flag_count: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for k in ["open", "inverted", "flat", "non_manifold", "hidden", "small"] {
        flag_count.insert(k, 0);
    }
    let mut c_sign: Vec<&'static str> = Vec::with_capacity(nc);
    let mut c_debris: Vec<bool> = Vec::with_capacity(nc);
    let mut class_count: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for k in ["body", "inner_hidden", "debris", "inverted", "open_sheet", "flat_shell"] {
        class_count.insert(k, 0);
    }
    let mut classes: Vec<&'static str> = Vec::with_capacity(nc);
    let mut rows: Vec<Value> = Vec::new();
    let mut nonpos = 0usize;
    for c in 0..nc {
        let sign = volume_sign(c_vol[c], c_lo[c], c_hi[c]);
        if sign != "+" {
            nonpos += 1;
        }
        let closed = c_bnd[c] == 0;
        let fully_hidden = hidden.as_ref().map(|_| c_hidden[c] == sizes[c]);
        let debris = c_area[c] < p.debris_area_share * total_area;
        let boundary_ratio = if c_area[c] > 0.0 { c_blen[c] / c_area[c].sqrt() } else { f64::INFINITY };
        let sheet = !closed && boundary_ratio >= SHEET_MIN_BOUNDARY_RATIO;
        let is_body = body == Some(c);
        let class: &'static str = if is_body {
            "body"
        } else if sheet {
            "open_sheet"
        } else if sign == "0" {
            "flat_shell"
        } else if sign == "-" {
            "inverted"
        } else if fully_hidden == Some(true) {
            "inner_hidden"
        } else if debris {
            "debris"
        } else {
            "body"
        };
        *class_count.entry(class).or_default() += 1;
        classes.push(class);
        let role = if is_body {
            "body"
        } else if sheet {
            "sheet"
        } else if debris {
            "debris"
        } else {
            "part"
        };
        *role_count.entry(role).or_default() += 1;
        let mut flags: Vec<&str> = Vec::new();
        for (on, f) in [(!closed, "open"), (sign == "-" && !sheet, "inverted"), (sign == "0" && !sheet, "flat"), (c_nm[c] > 0, "non_manifold"),
            (fully_hidden == Some(true), "hidden"), (debris, "small")]
        {
            if on {
                flags.push(f);
                *flag_count.entry(f).or_default() += 1;
            }
        }
        c_sign.push(sign);
        c_debris.push(debris);
        if rows.len() < COMPONENT_ROWS_MAX {
            rows.push(json!({"id": c, "faces": sizes[c], "area": r6(c_area[c]), "bbox": bbox_json(c_lo[c], c_hi[c]),
                "closed": closed, "boundary_edges": c_bnd[c], "nonmanifold_edges": c_nm[c], "volume": r6(c_vol[c]),
                "volume_sign": sign, "debris_size": debris, "fully_hidden": fully_hidden, "class": class,
                "role": role, "flags": flags, "boundary_length": r6(c_blen[c]),
                "boundary_ratio": if boundary_ratio.is_finite() { json!(r6(boundary_ratio)) } else { Value::Null }}));
        }
    }
    if marks_on {
        let inv: Vec<u32> = (0..nf as u32).filter(|&f| classes[lab[f as usize] as usize] == "inverted").collect();
        marks.add(true, "inverted_component", inv);
        let deb: Vec<u32> = (0..nf as u32).filter(|&f| classes[lab[f as usize] as usize] == "debris").collect();
        marks.add(true, "debris_component", deb);
    }
    let c_closed: Vec<bool> = c_bnd.iter().map(|&b| b == 0).collect();
    let comp_json = json!({"count": nc, "by_class": class_count, "nonpositive_volume": nonpos,
        "closed": c_bnd.iter().filter(|&&b| b == 0).count(), "debris_area_share": p.debris_area_share,
        "body": body, "by_role": role_count, "by_flag": flag_count,
        "body_min_share": BODY_MIN_SHARE, "sheet_min_boundary_ratio": SHEET_MIN_BOUNDARY_RATIO,
        "items_listed": rows.len(), "items": rows});
    drop((c_bnd, c_nm, c_hidden, c_blen));
    tick("components", &mut lap);

    // ---- orientation ----
    let mut pd = ParityDsu::new(nf);
    let mut conflicts = 0usize;
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() == 2 {
            let rel = u8::from(EdgeTable::forward(tris, s[0]) == EdgeTable::forward(tris, s[1]));
            if !pd.union(s[0] >> 2, s[1] >> 2, rel) {
                conflicts += 1;
            }
        }
    }
    let mut cnt = vec![[0u32; 2]; nf];
    let mut par = vec![0u8; nf];
    for (f, pf) in par.iter_mut().enumerate() {
        let (r, pa) = pd.find(f as u32);
        cnt[r as usize][pa as usize] += 1;
        *pf = pa;
    }
    let mut to_flip = 0usize;
    let mut patches = 0usize;
    let mut flip_side = vec![0u8; nf];
    for (r, c) in cnt.iter().enumerate() {
        if c[0] + c[1] > 0 && pd.p[r] == r as u32 {
            patches += 1;
            to_flip += c[0].min(c[1]) as usize;
            // the minority side (ties: parity 1) is the one to flip
            flip_side[r] = u8::from(c[1] <= c[0]);
        }
    }
    drop(cnt);
    if marks_on {
        let fl: Vec<u32> = (0..nf as u32)
            .filter(|&f| {
                let r = pd.p[f as usize] as usize; // compressed by the find above
                par[f as usize] == flip_side[r]
            })
            .collect();
        marks.add(true, "orientation", fl);
    }
    drop((pd, par, flip_side));
    // FYM-DG2: every inside-out component counts, also the body (class "body" + flag "inverted")
    let inverted = flag_count.get("inverted").copied().unwrap_or(0);
    let orient_json = json!({"inconsistent_edges": inconsistent, "faces_to_flip": to_flip, "patches": patches,
        "non_orientable_edges": conflicts, "inside_out_components": inverted});
    tick("orientation", &mut lap);

    // ---- UV charts (needs the edge table) ----
    let mut attr_json = Value::Null;
    if let Some((st, keep)) = &attr {
        let mut s = st.summary.clone();
        if !st.uv0.is_empty() && s["uv0"].is_object() {
            let uv0 = &st.uv0;
            let mut d = Dsu::new(nf);
            for e in 0..et.len() {
                let s2 = et.incidences(e);
                if s2.len() != 2 {
                    continue;
                }
                let (f0, i0) = ((s2[0] >> 2) as usize, (s2[0] & 3) as usize);
                let (f1, i1) = ((s2[1] >> 2) as usize, (s2[1] & 3) as usize);
                let (t0, t1) = (tris[f0], tris[f1]);
                let (j0, j1) = if t1[i1] == t0[i0] { (i1, (i1 + 1) % 3) } else { ((i1 + 1) % 3, i1) };
                let u = |f: usize, c: usize| uv0[3 * keep[f] as usize + c];
                if u(f0, i0) == u(f1, j0) && u(f0, (i0 + 1) % 3) == u(f1, j1) {
                    d.union(f0 as u32, f1 as u32);
                }
            }
            let charts = (0..nf as u32).filter(|&f| d.find(f) == f).count();
            s["uv0"]["charts"] = json!(charts);
            // flips within a chart: per chart the smaller of the positive / negative UV-area sides (a mirrored chart
            // is not a flip; a face turned against its own chart is)
            let mut side = vec![[0u32; 2]; nf];
            for f in 0..nf as u32 {
                let r = d.find(f) as usize;
                let k = 3 * keep[f as usize] as usize;
                let (a, b, c) = (uv0[k], uv0[k + 1], uv0[k + 2]);
                let sa = 0.5 * ((b[0] as f64 - a[0] as f64) * (c[1] as f64 - a[1] as f64)
                    - (c[0] as f64 - a[0] as f64) * (b[1] as f64 - a[1] as f64));
                if sa > 1e-12 {
                    side[r][0] += 1;
                } else if sa < -1e-12 {
                    side[r][1] += 1;
                }
            }
            let within: u64 = side.iter().map(|c| c[0].min(c[1]) as u64).sum();
            s["uv0"]["flipped_within_charts"] = json!(within);
        }
        attr_json = s;
    }
    drop(attr);
    drop(et);
    tick("uv_charts", &mut lap);

    // ---- duplicates, degenerate, isolated ----
    let (dup, opp) = crate::clean::winding_duplicates(tris);
    let same = dup.iter().filter(|x| **x).count();
    marks.add(marks_on, "duplicate", (0..nf as u32).filter(|&f| dup[f as usize]));
    drop(dup);
    let min_area = crate::clean::degen_area(&m.positions);
    let zero: Vec<u32> = (0..nf as u32).into_par_iter().filter(|&f| crate::clean::face_nc(&m.positions, tris[f as usize], min_area).2).collect();
    let mut used = vec![false; nv];
    for t in tris {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let isolated = used.iter().filter(|u| !**u).count();
    drop(used);
    let zero_n = zero.len();
    let zero_items: Vec<Value> = zero
        .iter()
        .take(p.max_list)
        .map(|&f| {
            let (a, b, c) = m.tri(f as usize);
            let (mut lo, mut hi) = (EMPTY_LO, EMPTY_HI);
            for q in [a, b, c] {
                grow(&mut lo, &mut hi, q);
            }
            json!({"face": f, "bbox": bbox_json(lo, hi)})
        })
        .collect();
    marks.add(marks_on, "degenerate", zero);
    tick("duplicates_degenerate", &mut lap);

    // ---- T-junctions ----
    let tj_eps = p.tjunction_rel_eps * diag;
    let tj = t_junctions(&m.positions, &boundary_edges, tj_eps);
    let tj_items: Vec<Value> = tj.iter().take(p.max_list).map(|&v| json!({"vertex": v, "position": m.positions[v as usize].map(r6)})).collect();
    if marks_on {
        let mut is_tj = vec![false; nv];
        for &v in &tj {
            is_tj[v as usize] = true;
        }
        marks.add(true, "t_junction", (0..nf as u32).filter(|&f| tris[f as usize].iter().any(|&v| is_tj[v as usize])));
    }
    let tj_json = json!({"count": tj.len(), "tolerance": r6(tj_eps), "rel_tolerance": p.tjunction_rel_eps, "items": tj_items});
    tick("t_junctions", &mut lap);

    // ---- non-manifold clusters ----
    let nm_json = {
        let mut d = Dsu::new(nv);
        for &(a, b) in &nm_endpoints {
            d.union(a, b);
        }
        let mut by_root: std::collections::HashMap<u32, (usize, V3, V3)> = std::collections::HashMap::new();
        for &(a, b) in &nm_endpoints {
            let r = d.find(a);
            let ent = by_root.entry(r).or_insert((0, EMPTY_LO, EMPTY_HI));
            ent.0 += 1;
            grow(&mut ent.1, &mut ent.2, m.positions[a as usize]);
            grow(&mut ent.1, &mut ent.2, m.positions[b as usize]);
        }
        let mut cl: Vec<(u32, (usize, V3, V3))> = by_root.into_iter().collect();
        cl.sort_unstable_by(|x, y| y.1 .0.cmp(&x.1 .0).then(x.0.cmp(&y.0)));
        let items: Vec<Value> =
            cl.iter().take(p.max_list).map(|(r, (n, lo, hi))| json!({"edges": n, "seed_vertex": r, "bbox": bbox_json(*lo, *hi)})).collect();
        let fpe: serde_json::Map<String, Value> = hist.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
        json!({"edges": nm_endpoints.len(), "faces_touching": nm_faces, "faces_per_edge": fpe,
            "max_faces_per_edge": hist.keys().next_back().copied().unwrap_or(0),
            "clusters": {"count": cl.len(), "largest_edges": cl.first().map(|c| c.1 .0).unwrap_or(0), "items": items},
            "on_hidden_layers": hidden.as_ref().map(|_| json!({"edges": nm_hidden,
                "share": if nm_endpoints.is_empty() { 0.0 } else { r6(nm_hidden as f64 / nm_endpoints.len() as f64) }}))})
    };
    drop(nm_endpoints);
    tick("nonmanifold_clusters", &mut lap);

    // ---- boundary loops (walk) ----
    let loops = boundary_loops(&boundary_edges);
    if marks_on {
        let mut on_b = vec![false; nv];
        for &(a, b) in &boundary_edges {
            on_b[a as usize] = true;
            on_b[b as usize] = true;
        }
        // faces with a boundary edge: two of their vertices on the boundary is the cheap superset; exact below
        let bset: std::collections::HashSet<u64> = boundary_edges.iter().map(|&(a, b)| crate::edges::key(a, b)).collect();
        marks.add(
            true,
            "boundary",
            (0..nf as u32).filter(|&f| {
                let t = tris[f as usize];
                (0..3).any(|i| on_b[t[i] as usize] && on_b[t[(i + 1) % 3] as usize] && bset.contains(&crate::edges::key(t[i], t[(i + 1) % 3])))
            }),
        );
    }
    tick("boundary_walk", &mut lap);

    // ---- BVH: double walls, pierced loops, self-intersections ----
    let TriMesh { positions, triangles } = m;
    let bvh = Bvh::from_parts(positions, triangles);
    let (pos, tris) = (bvh.positions(), bvh.tris());
    let fnorm = |f: usize| {
        let t = tris[f];
        normalize(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))
    };
    tick("bvh_build", &mut lap);
    let gap = p.double_wall_rel_gap * diag;
    let partner: Vec<u32> = (0..nf)
        .into_par_iter()
        .map(|f| {
            let t = tris[f];
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let n = normalize(tri_normal_raw(a, b, c));
            if norm2(n) == 0.0 {
                return u32::MAX;
            }
            let o = scale(add(add(a, b), c), 1.0 / 3.0);
            let accept = |j: u32| {
                if j as usize == f {
                    return false;
                }
                let tj = tris[j as usize];
                if tj.iter().any(|v| t.contains(v)) {
                    return false;
                }
                dot(fnorm(j as usize), n) < -p.double_wall_min_cos
            };
            let tmin = -1e-12 * diag;
            for d in [n, scale(n, -1.0)] {
                if let Some(h) = bvh.first_hit_filter(o, d, tmin, gap, &accept) {
                    return h.prim;
                }
            }
            u32::MAX
        })
        .collect();
    let mut dw = vec![false; nf];
    for (f, &q) in partner.iter().enumerate() {
        if q != u32::MAX {
            dw[f] = true;
            dw[q as usize] = true;
        }
    }
    drop(partner);
    let dw_faces = dw.iter().filter(|x| **x).count();
    let dw_area: f64 = (0..nf).into_par_iter().filter(|&f| dw[f]).map(|f| {
        let t = tris[f];
        0.5 * norm(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))
    }).sum();
    marks.add(marks_on, "double_wall", (0..nf as u32).filter(|&f| dw[f as usize]));
    drop(dw);
    let dw_json = json!({"faces": dw_faces, "area": r6(dw_area), "area_share": if total_area > 0.0 { r6(dw_area / total_area) } else { 0.0 },
        "gap": r6(gap), "rel_gap": p.double_wall_rel_gap, "min_cos": p.double_wall_min_cos});
    tick("double_walls", &mut lap);

    // ---- FYM-DG2: layers (double shell / inner part / cavity) ----
    let (layers_json, route_signals, pair_ds, n_inner_comps) = if p.layers {
        let cf = layers::CompFacts {
            label: &lab,
            area: &c_area,
            volume: &c_vol,
            sign: &c_sign,
            closed: &c_closed,
            lo: &c_lo,
            hi: &c_hi,
            debris: &c_debris,
        };
        let l = layers::layers(&bvh, &cf, diag, total_area, p.max_list);
        let n = l.inner_part.iter().filter(|x| **x).count();
        (l.json, l.signals, l.pair_double_shell_area_share, n)
    } else {
        (json!({"computed": false}), Value::Null, 0.0, 0)
    };
    drop(lab);
    drop((c_area, c_vol, c_lo, c_hi, c_sign, c_closed, c_debris));
    if p.layers {
        tick("layers", &mut lap);
    }

    // loops: stats + pierced
    let mut loop_rows: Vec<(usize, f64, Value)> = Vec::new();
    let (mut n_loops, mut n_chains, mut n_planar, mut n_pierced, mut len_total) = (0usize, 0usize, 0usize, 0usize, 0.0f64);
    let mut in_loop = vec![false; pos.len()];
    let mut cand: Vec<u32> = Vec::new();
    for (vs, closed) in &loops {
        let pts: Vec<V3> = vs.iter().map(|&v| pos[v as usize]).collect();
        let ne = if *closed { pts.len() } else { pts.len().saturating_sub(1) };
        let length: f64 = (0..ne).map(|i| dist(pts[i], pts[(i + 1) % pts.len()])).sum();
        len_total += length;
        let (mut lo, mut hi) = (EMPTY_LO, EMPTY_HI);
        for &q in &pts {
            grow(&mut lo, &mut hi, q);
        }
        if !*closed {
            n_chains += 1;
            loop_rows.push((ne, length, json!({"edges": ne, "length": r6(length), "closed": false, "bbox": bbox_json(lo, hi),
                "planar": Value::Null, "planarity": Value::Null, "pierced": Value::Null})));
            continue;
        }
        n_loops += 1;
        let c = scale(pts.iter().fold([0.0; 3], |s, &q| add(s, q)), 1.0 / pts.len() as f64);
        let mut nn = [0.0; 3];
        for i in 0..pts.len() {
            nn = add(nn, cross(sub(pts[i], c), sub(pts[(i + 1) % pts.len()], c)));
        }
        let ld = dist(lo, hi).max(1e-300);
        let planarity = if norm2(nn) > 0.0 {
            let nh = normalize(nn);
            pts.iter().map(|&q| dot(sub(q, c), nh).abs()).fold(0.0, f64::max) / ld
        } else {
            1.0
        };
        let planar = planarity <= p.planar_rel_tol;
        n_planar += usize::from(planar);
        for &v in vs {
            in_loop[v as usize] = true;
        }
        let mut pierced = false;
        'fan: for i in 0..pts.len() {
            let fan = [c, pts[i], pts[(i + 1) % pts.len()]];
            if norm2(tri_normal_raw(fan[0], fan[1], fan[2])) == 0.0 {
                continue;
            }
            let (mut flo, mut fhi) = (EMPTY_LO, EMPTY_HI);
            for q in fan {
                grow(&mut flo, &mut fhi, q);
            }
            bvh.query_box(flo, fhi, &mut cand);
            for &j in &cand {
                let tj = tris[j as usize];
                if tj.iter().any(|&v| in_loop[v as usize]) {
                    continue;
                }
                if tritri::tri_tri(fan, tj.map(|v| pos[v as usize])) {
                    pierced = true;
                    break 'fan;
                }
            }
        }
        for &v in vs {
            in_loop[v as usize] = false;
        }
        n_pierced += usize::from(pierced);
        loop_rows.push((ne, length, json!({"edges": ne, "length": r6(length), "closed": true, "bbox": bbox_json(lo, hi),
            "planar": planar, "planarity": r6(planarity), "pierced": pierced})));
    }
    drop(in_loop);
    loop_rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
    let bnd_json = json!({"edges": boundary_edges.len(), "loops": n_loops, "open_chains": n_chains, "planar_loops": n_planar,
        "pierced_loops": n_pierced, "length_total": r6(len_total), "planar_rel_tol": p.planar_rel_tol,
        "items": loop_rows.into_iter().take(p.max_list).map(|r| r.2).collect::<Vec<_>>()});
    drop(boundary_edges);
    drop(loops);
    tick("boundary_loops", &mut lap);

    // self-intersections
    let si_json = if p.self_intersections {
        let pairs: Vec<(u32, u32)> = (0..nf)
            .into_par_iter()
            .fold(
                || (Vec::new(), Vec::<u32>::new()),
                |(mut acc, mut buf), f| {
                    let t = tris[f];
                    let tv = t.map(|v| pos[v as usize]);
                    let (mut lo, mut hi) = (EMPTY_LO, EMPTY_HI);
                    for q in tv {
                        grow(&mut lo, &mut hi, q);
                    }
                    bvh.query_box(lo, hi, &mut buf);
                    for &j in &buf {
                        if (j as usize) <= f {
                            continue;
                        }
                        let tj = tris[j as usize];
                        if tj.iter().any(|v| t.contains(v)) {
                            continue;
                        }
                        if tritri::tri_tri(tv, tj.map(|v| pos[v as usize])) {
                            acc.push((f as u32, j));
                        }
                    }
                    (acc, buf)
                },
            )
            .map(|(a, _)| a)
            .reduce(Vec::new, |mut a, mut b| {
                a.append(&mut b);
                a
            });
        let mut pairs = pairs;
        pairs.sort_unstable();
        let mut d = Dsu::new(nf);
        let mut hit = vec![false; nf];
        for &(a, b) in &pairs {
            d.union(a, b);
            hit[a as usize] = true;
            hit[b as usize] = true;
        }
        let mut by_root: std::collections::HashMap<u32, (usize, V3, V3)> = std::collections::HashMap::new();
        for f in 0..nf {
            if hit[f] {
                let r = d.find(f as u32);
                let ent = by_root.entry(r).or_insert((0, EMPTY_LO, EMPTY_HI));
                ent.0 += 1;
                for &v in &tris[f] {
                    grow(&mut ent.1, &mut ent.2, pos[v as usize]);
                }
            }
        }
        let mut cl: Vec<(u32, (usize, V3, V3))> = by_root.into_iter().collect();
        cl.sort_unstable_by(|x, y| y.1 .0.cmp(&x.1 .0).then(x.0.cmp(&y.0)));
        let faces = hit.iter().filter(|x| **x).count();
        marks.add(marks_on, "self_intersection", (0..nf as u32).filter(|&f| hit[f as usize]));
        json!({"computed": true, "pairs": pairs.len(), "faces": faces,
            "clusters": {"count": cl.len(), "largest_faces": cl.first().map(|c| c.1 .0).unwrap_or(0),
                "items": cl.iter().take(p.max_list).map(|(r, (n, lo, hi))| json!({"faces": n, "seed_face": r, "bbox": bbox_json(*lo, *hi)})).collect::<Vec<_>>()}})
    } else {
        json!({"computed": false, "pairs": Value::Null, "faces": Value::Null, "clusters": Value::Null})
    };
    if p.self_intersections {
        tick("self_intersections", &mut lap);
    }
    let (positions, triangles) = bvh.into_parts();
    let m = TriMesh::new(positions, triangles);

    // ---- watertight (the repo's definition) ----
    let wt = crate::watertight::topo_summary(&m);
    tick("watertight", &mut lap);

    // ---- verdict ----
    let g = |v: &Value| v.as_u64().unwrap_or(0) as usize;
    let attr_flip = attr_json.get("uv0").and_then(|u| u.get("flipped_within_charts")).map(g).unwrap_or(0);
    let attr_ov = attr_json.get("uv0").and_then(|u| u.get("overlap_faces")).map(g).unwrap_or(0);
    let findings_counts: Vec<(&str, usize)> = vec![
        ("nonmanifold_edges", g(&nm_json["edges"])),
        ("boundary_loops", n_loops + n_chains),
        ("inverted_components", inverted),
        ("debris_components", class_count.get("debris").copied().unwrap_or(0)),
        ("inner_hidden_components", class_count.get("inner_hidden").copied().unwrap_or(0)),
        ("open_sheet_components", class_count.get("open_sheet").copied().unwrap_or(0)),
        ("flat_shell_components", class_count.get("flat_shell").copied().unwrap_or(0)),
        ("inconsistent_orientation", to_flip),
        ("duplicate_faces", same + opp),
        ("degenerate_faces", zero_n),
        ("double_walls", dw_faces),
        ("t_junctions", g(&tj_json["count"])),
        ("self_intersections", si_json["pairs"].as_u64().unwrap_or(0) as usize),
        ("uv_flipped_faces", attr_flip),
        ("uv_overlap_faces", attr_ov),
        ("double_shell_layers", route_signals.get("offset_shells").map(g).unwrap_or(0)),
    ];
    // FYM-DG2: the plan (whole picture -> ordered commands) from the data table plan::PLAN_RULES
    let f64of = |v: &Value| v.as_f64().unwrap_or(0.0);
    let mut measures: std::collections::BTreeMap<&str, f64> = std::collections::BTreeMap::new();
    for &(k, n) in &findings_counts {
        measures.insert(k, n as f64);
    }
    measures.insert("faces", nf as f64);
    measures.insert("watertight", if wt.watertight { 1.0 } else { 0.0 });
    measures.insert("boundary_edges", f64of(&bnd_json["edges"]));
    measures.insert("open_or_nonmanifold", f64of(&bnd_json["edges"]) + f64of(&nm_json["edges"]));
    measures.insert("double_wall_area_share", f64of(&dw_json["area_share"]));
    for k in ["double_shell_area_share", "offset_shells", "inner_parts", "cavities"] {
        measures.insert(k, route_signals.get(k).map(f64of).unwrap_or(0.0));
    }
    measures.insert("uv_sets", attr_json.get("uv_sets").map(f64of).unwrap_or(0.0));
    // FYM-DG3: the double-shell share of two-component pairs only, and the component count (plan.rs)
    measures.insert("pair_double_shell_area_share", pair_ds);
    measures.insert("components", nc as f64);
    // distinct components (route_signals.inner_parts counts inner_part ROWS: a part nested in two containers counts twice)
    measures.insert("inner_part_components", n_inner_comps as f64);
    let (plan_steps, unaddressed) = plan::plan(&measures, &findings_counts, nf);
    let findings: Vec<Value> = findings_counts
        .iter()
        .filter(|(_, n)| *n > 0)
        .map(|(k, n)| {
            let mut cmds: Vec<Value> =
                REMEDIES.iter().filter(|r| r.finding == *k).map(|r| json!({"command": r.command, "does": r.does})).collect();
            // FYM-DG2: the plan step that addresses this finding comes first
            if let Some(st) = plan_steps.iter().find(|st| st["addresses"].as_array().is_some_and(|a| a.iter().any(|x| x == k))) {
                cmds.retain(|c| c["command"] != st["command"]);
                cmds.insert(0, json!({"command": st["command"], "does": st["does"], "plan_step": st["step"]}));
            }
            json!({"finding": k, "count": n, "commands": cmds})
        })
        .collect();
    let verdict = json!({"watertight": wt.watertight, "watertight_summary": wt, "clean": findings.is_empty() && wt.watertight,
        "findings": findings, "plan": plan_steps, "unaddressed": unaddressed});
    tick("verdict", &mut lap);
    secs.insert("total".into(), json!((t_all.elapsed().as_secs_f64() * 1000.0).round() / 1000.0));

    let methods: Vec<Value> = METHODS.iter().map(|(k, b)| json!({"check": k, "basis": b})).collect();
    let mut out = serde_json::Map::new();
    out.insert("format".into(), json!(FORMAT));
    if let Value::Object(h) = head {
        for (k, v) in h {
            out.insert(k, v);
        }
    }
    out.insert("mesh".into(), json!({"faces": nf, "vertices": nv, "edges": n_edges, "bbox": bbox_json(bb_lo, bb_hi),
        "bbox_diag": r6(diag), "area": r6(total_area)}));
    out.insert("components".into(), comp_json);
    out.insert("nonmanifold".into(), nm_json);
    out.insert("boundary".into(), bnd_json);
    out.insert("duplicates".into(), json!({"same_winding_faces": same, "opposite_winding_pairs": opp}));
    out.insert("degenerate".into(), json!({"zero_area_faces": zero_n, "items": zero_items}));
    out.insert("isolated_vertices".into(), json!(isolated));
    out.insert("t_junctions".into(), tj_json);
    out.insert("orientation".into(), orient_json);
    out.insert("double_walls".into(), dw_json);
    out.insert("self_intersections".into(), si_json);
    out.insert("layers".into(), layers_json);
    out.insert("route_signals".into(), route_signals);
    out.insert("attributes".into(), attr_json);
    out.insert("visibility".into(), match &hidden {
        Some(h) => json!({"computed": true, "hidden_faces": h.iter().filter(|x| **x).count()}),
        None => json!({"computed": false, "hidden_faces": Value::Null}),
    });
    out.insert("verdict".into(), verdict);
    out.insert("methods".into(), json!(methods));
    out.insert("seconds".into(), Value::Object(secs));
    Ok((Value::Object(out), marks, m))
}

/// Boundary edges as vertex walks: (vertices in order, closed?). Undirected walk; at a vertex with several unused
/// boundary edges the one listed first is taken; a walk that cannot return to its start is an open chain.
pub fn boundary_loops(edges: &[(u32, u32)]) -> Vec<(Vec<u32>, bool)> {
    let mut inc: Vec<(u32, u32)> = Vec::with_capacity(edges.len() * 2);
    for (i, &(a, b)) in edges.iter().enumerate() {
        inc.push((a, i as u32));
        inc.push((b, i as u32));
    }
    inc.sort_unstable();
    let at = |v: u32| {
        let s = inc.partition_point(|x| x.0 < v);
        let e = inc.partition_point(|x| x.0 <= v);
        &inc[s..e]
    };
    let mut used = vec![false; edges.len()];
    let mut out = Vec::new();
    for e0 in 0..edges.len() {
        if used[e0] {
            continue;
        }
        used[e0] = true;
        let (s, mut cur) = edges[e0];
        let mut vs = vec![s];
        let closed = loop {
            if cur == s {
                break true;
            }
            vs.push(cur);
            match at(cur).iter().find(|x| !used[x.1 as usize]) {
                Some(&(_, e)) => {
                    used[e as usize] = true;
                    let (a, b) = edges[e as usize];
                    cur = if a == cur { b } else { a };
                }
                None => break false,
            }
        };
        out.push((vs, closed));
    }
    out
}

/// Vertices lying inside a boundary edge they do not belong to (within `eps`, not within `eps` of its ends): the
/// scene_score.py `t_junctions` rule on a uniform hash grid of the boundary vertices. Sorted vertex ids.
pub fn t_junctions(pos: &[V3], edges: &[(u32, u32)], eps: f64) -> Vec<u32> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mut bv: Vec<u32> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
    bv.sort_unstable();
    bv.dedup();
    let lens: Vec<f64> = edges.iter().map(|&(a, b)| dist(pos[a as usize], pos[b as usize])).collect();
    let mean = lens.iter().sum::<f64>() / lens.len() as f64;
    let maxl = lens.iter().cloned().fold(0.0, f64::max);
    let cell = mean.max(maxl / 32.0).max(eps * 4.0).max(1e-300);
    let key = |q: V3| [(q[0] / cell).floor() as i64, (q[1] / cell).floor() as i64, (q[2] / cell).floor() as i64];
    let mut grid: std::collections::HashMap<[i64; 3], Vec<u32>> = std::collections::HashMap::new();
    for &v in &bv {
        grid.entry(key(pos[v as usize])).or_default().push(v);
    }
    let hits: Vec<u32> = edges
        .par_iter()
        .zip(lens.par_iter())
        .flat_map_iter(|(&(a, b), &l)| {
            let mut found = Vec::new();
            if l > 2.0 * eps {
                let (pa, pb) = (pos[a as usize], pos[b as usize]);
                let (mut lo, mut hi) = (EMPTY_LO, EMPTY_HI);
                grow(&mut lo, &mut hi, pa);
                grow(&mut lo, &mut hi, pb);
                let (k0, k1) = (key(sub(lo, [eps; 3])), key(add(hi, [eps; 3])));
                let ab = sub(pb, pa);
                for x in k0[0]..=k1[0] {
                    for y in k0[1]..=k1[1] {
                        for z in k0[2]..=k1[2] {
                            if let Some(list) = grid.get(&[x, y, z]) {
                                for &v in list {
                                    if v == a || v == b {
                                        continue;
                                    }
                                    let q = pos[v as usize];
                                    let t = dot(sub(q, pa), ab) / (l * l);
                                    if eps / l < t && t < 1.0 - eps / l && dist(add(pa, scale(ab, t)), q) <= eps {
                                        found.push(v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            found
        })
        .collect();
    let mut hits = hits;
    hits.sort_unstable();
    hits.dedup();
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_dsu_detects_conflict() {
        let mut d = ParityDsu::new(3);
        assert!(d.union(0, 1, 1));
        assert!(d.union(1, 2, 1));
        assert_eq!(d.find(2).1 ^ d.find(0).1, 0);
        assert!(!d.union(0, 2, 1));
        assert!(d.union(0, 2, 0));
    }

    #[test]
    fn loops_of_two_squares() {
        let e = [(0, 1), (1, 2), (2, 3), (3, 0), (10, 11), (11, 12)];
        let l = boundary_loops(&e);
        assert_eq!(l.len(), 2);
        assert!(l[0].1 && l[0].0.len() == 4);
        assert!(!l[1].1);
    }

    // FYM-STR2 (AUD2c survivor G4, `t_junctions` distance): a vertex 0.5 eps off a boundary edge's interior is a
    // T-junction; one 2 eps off is not.
    #[test]
    fn str2_t_junction_within_eps_of_the_edge_is_found() {
        let eps = 1e-3;
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5 * eps, 0.0], [0.5, 1.0, 0.0], [0.25, 2.0 * eps, 0.0], [0.25, 1.0, 0.0]];
        let edges = vec![(0, 1), (2, 3), (4, 5)];
        assert_eq!(t_junctions(&pos, &edges, eps), vec![2]);
    }

    // FYM-STR2 (AUD2c survivor G5, `volume_sign`): the zero band is 1e-9 x diag^3, not 10x that.
    #[test]
    fn str2_volume_sign_zero_band_is_1e_9_diag_cubed() {
        let (lo, hi) = ([0.0; 3], [1.0, 0.0, 0.0]);
        assert_eq!(volume_sign(5e-9, lo, hi), "+");
        assert_eq!(volume_sign(-5e-9, lo, hi), "-");
        assert_eq!(volume_sign(5e-10, lo, hi), "0");
    }
}
