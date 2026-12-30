// SPDX-License-Identifier: GPL-3.0-or-later
//! `fymesher-quadwild`: route-B GPL-3.0-or-later patch-layout quad backend for `fymesher`.
//!
//! Implements `fymesher_core::quad::QuadBackend` with the QuadWild pipeline on any closed mesh:
//! 1. the feature-aligned cross-field from the core (M2) and the core's feature lines (`dynmesh`);
//! 2. separatrices traced from field singularities and feature corners / ends, motorcycle style, inserted into the
//!    mesh (`trace`);
//! 3. patch decomposition, repair and trace selection (`layout`);
//! 4. Bi-MDF quantisation of the patch side counts (`quantize` + `bimdf` + `mcf`);
//! 5. per-patch quad grids / midpoint patterns in a Tutte map (`grid`);
//! 6. per-LOD direct quantisation and a fidelity guard against route A (`driver`).
//!
//! No shape classes, no global axes, no per-shape counts: only the field, the cuts, lengths and the spacing decide.
//!
//! Upstream references (cited in `README.md` and `THIRD_PARTY.md`): QuadWild (Pietroni et al., SIGGRAPH 2021,
//! GPL-3.0), Bi-MDF / `quadwild-bimdf` (Heistermann et al., SIGGRAPH 2023, GPL-3.0) & `libsatsuma` (MIT), libQEx
//! (Ebke et al., SIGGRAPH Asia 2013, GPL-3.0).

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

pub mod bimdf;
pub mod driver;
pub mod dynmesh;
pub mod grid;
pub mod layout;
pub mod mcf;
pub mod quantize;
pub mod trace;

use fymesher_core::bvh::Bvh;
use fymesher_core::math::*;
use fymesher_core::mesh::TriMesh;
use fymesher_core::quad::extract::ExtractStats;
use fymesher_core::quad::offsets::OffsetStats;
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::quad::posfield::Snap;
use fymesher_core::quad::{BackendReport, QuadBackend, QuadParams};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

/// Route-B switches (`--rb-params` JSON on the CLI; missing fields take the defaults).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RouteBParams {
    /// Trace selection (merge patches while valid).
    pub select: bool,
    /// Repair rounds for invalid patches.
    pub repair_rounds: usize,
    /// Degree-2 curve vertices are straight pass-throughs unless the curve turns >= 45 degrees over chords of this x
    /// the quad edge (mesh-scale zigzag of detected creases is not a corner).
    pub flat_reach_rel: f64,
    /// Feature-line clean-up: gaps between dangling feature ends under this x the quad edge are closed ...
    pub gap_rel: f64,
    /// ... and dangling feature spurs shorter than this x the quad edge are dropped.
    pub spur_rel: f64,
    /// A growing trace joins a dangling line end that comes toward it within this x the quad edge (0 = off).
    pub attract_rel: f64,
    /// Invalid regions under this x (quad edge)^2 may be absorbed into a neighbour (`layout::absorb_slivers`).
    pub sliver_rel: f64,
    /// Parallel feature chains closer than this x the quad edge: the weaker one is dropped (`features::
    /// suppress_parallel_chains`; 0 = off).
    pub parallel_features_rel: f64,
    /// Selection may also merge into regions the per-chart safety forces (coarser layouts for small budgets).
    pub select_forceable: bool,
    /// Max patch normal spread (degrees) a selection merge may create.
    pub max_normal_spread_deg: f64,
    /// Crossing snap (fraction of an edge) for trace insertion.
    pub snap_t: f64,
    /// Route B re-solves the core cross-field (`field::cross_field`, M2) on the working copy with this curvature weight
    /// (the core default is 0.1; curvature directions are noise on round parts and seed many singularity pairs).
    /// Negative = use the core's field as given.
    pub field_w_curv: f64,
    /// Layout scales tried in order (x the quad edge) until the layout fits the budget.
    pub layout_scales: Vec<f64>,
    /// Bi-MDF arcs may be 0 (T-mesh collapse), with a retry at >= 1 when the collapsed mesh is not a manifold.
    pub zero_arcs: bool,
    /// Free field singularities closer than this x the quad edge are clustered (net 0 = cancelled).
    pub sing_cluster_rel: f64,
    /// Per-LOD guard: "route-a" (a LOD whose dense distance to the HIGH is worse than route A's on the Hausdorff OR
    /// the two-sided mean takes route A's LOD; reported) | "off" (route B always, failures still fall back).
    pub guard: String,
    /// Relative slack of the guard on both numbers (0.02: a 2 % sampling-noise margin; 0 = route B must be at least
    /// as good on both).
    pub guard_tol: f64,
    /// Dense-distance samples per surface for the guard.
    pub guard_samples: usize,
    /// Flag every extracted vertex as locked (>= 1) so the core's tangential relax leaves the grid alone.
    pub mark_vertices_locked: bool,
}

impl Default for RouteBParams {
    fn default() -> Self {
        RouteBParams {
            select: true,
            repair_rounds: 6,
            max_normal_spread_deg: 100.0,
            sliver_rel: 0.25,
            select_forceable: true,
            attract_rel: 0.5,
            flat_reach_rel: 0.3,
            gap_rel: 0.6,
            spur_rel: 0.5,
            parallel_features_rel: 0.3,
            snap_t: 0.2,
            sing_cluster_rel: 0.5,
            zero_arcs: true,
            layout_scales: vec![1.0, 2.0, 4.0, 8.0],
            field_w_curv: 0.0,
            guard: "route-a".into(),
            guard_tol: 0.02,
            guard_samples: 100_000,
            mark_vertices_locked: false,
        }
    }
}

/// What one route-B extraction did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RunStats {
    pub scale: f64,
    pub ok: bool,
    pub error: Option<String>,
    pub layout: layout::LayoutStats,
    pub singularities: usize,
    pub feature_gaps_closed: usize,
    pub feature_spur_edges_dropped: usize,
    pub arcs: usize,
    pub quads: usize,
    pub quant_fits_budget: bool,
    /// Layout scale used (x the quad edge).
    pub layout_scale_rel: f64,
    /// The accepted quantisation allowed zero arcs (T-junction collapse).
    pub zero_arcs_used: bool,
    /// Spacing the budget fit settled on, relative to the requested one (> 1: the layout needed coarser quads).
    pub quant_spacing_rel: f64,
    pub unlocated: usize,
    pub seconds: f64,
}

/// Route B quad backend.
#[derive(Default)]
pub struct RouteB {
    pub params: RouteBParams,
    pub log: Mutex<Vec<RunStats>>,
}

impl RouteB {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_params(params: RouteBParams) -> Self {
        RouteB { params, log: Mutex::new(Vec::new()) }
    }

    /// The feature lines exactly as `quad_remesh_work` builds them for the field (dihedral, thin_bands, extent filter,
    /// ridge loops). `s0` = the expected quad edge.
    pub fn features(work: &TriMesh, p: &QuadParams, s0: f64) -> fymesher_core::FeatureSet {
        use fymesher_core::quad::{filter_features_by_extent, ridge_loops};
        let fs = fymesher_core::detect_features(work, p.feature_angle);
        let fs = if p.thin_rounds > 0 && p.field.cluster_hops > 0 { fymesher_core::features::thin_bands(work, &fs, p.field.cluster_hops, p.thin_min_edges, p.thin_rounds).0 } else { fs };
        let mut fs = filter_features_by_extent(work, &fs, p.feature_min_extent_rel * s0);
        if p.ridge_angle > 0.0 && p.ridge_angle < p.feature_angle {
            let (_, edges) = ridge_loops(work, &fs, p.ridge_angle, p.field.cluster_hops, p.thin_min_edges, p.thin_rounds, p.ridge_min_extent_rel * s0);
            fs.edges.extend(edges);
            fs.classify(work.n_verts());
        }
        fs
    }

    /// The whole route-B extraction; Err when the layout cannot be made valid.
    /// Multi-scale: the layout is built at the quad edge first; when its coarsest quantisation still needs more quads
    /// than the budget, it is rebuilt at `layout_scales` x the quad edge (smaller features, gaps, spurs, slivers and
    /// singularity pairs then drop out). The quantisation always uses the requested spacing.
    pub fn run(&self, work: &TriMesh, face_dirs: &[V3], scale: f64, p: &QuadParams, st: &mut RunStats) -> Result<(PolyMesh, Vec<u8>), String> {
        let s0 = scale / (1.0 + p.overshoot).sqrt();
        let mut best: Option<(RunStats, PolyMesh, Vec<u8>)> = None;
        let mut last_err = String::from("no layout scale");
        let scales = if self.params.layout_scales.is_empty() { vec![1.0] } else { self.params.layout_scales.clone() };
        for &f in &scales {
            let mut sti = RunStats { scale, layout_scale_rel: f, ..Default::default() };
            match self.run_at(work, face_dirs, scale, s0 * f, p, &mut sti) {
                Ok((pm, fl)) => {
                    let fits = sti.quant_fits_budget;
                    let better = best.as_ref().map(|b| fits && !b.0.quant_fits_budget || (fits == b.0.quant_fits_budget && sti.quads < b.0.quads && !fits)).unwrap_or(true);
                    if better {
                        best = Some((sti, pm, fl));
                    }
                    if fits {
                        break;
                    }
                }
                Err(e) => last_err = e,
            }
        }
        match best {
            Some((sti, pm, fl)) => {
                *st = sti;
                Ok((pm, fl))
            }
            None => Err(last_err),
        }
    }

    /// One layout at layout scale `s0` (mesh units), quantised at `scale`.
    pub fn run_at(&self, work: &TriMesh, face_dirs: &[V3], scale: f64, s0: f64, p: &QuadParams, st: &mut RunStats) -> Result<(PolyMesh, Vec<u8>), String> {
        let mut fs = Self::features(work, p, s0);
        if self.params.parallel_features_rel > 0.0 {
            fs = fymesher_core::features::suppress_parallel_chains(work, &fs, self.params.parallel_features_rel * s0, 0.5).0;
        }
        let own_dirs;
        let dirs: &[V3] = if self.params.field_w_curv >= 0.0 {
            let fp = fymesher_core::field::FieldParams { w_curv: self.params.field_w_curv, ..p.field.clone() };
            own_dirs = fymesher_core::field::cross_field(work, &fs, None, &fp).map_err(|e| format!("route-B field: {e}"))?.0.directions();
            &own_dirs
        } else {
            face_dirs
        };
        let mut dm = dynmesh::DynMesh::new(work, dirs);
        let mut fe: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
        fe.sort_unstable();
        for (a, b) in fe {
            if dm.has_edge(a, b) {
                dm.set_cut(a, b, dynmesh::FEATURE);
            }
        }
        let (gaps, spurs) = dynmesh::clean_features(&mut dm, self.params.gap_rel * s0, self.params.spur_rel * s0);
        st.feature_gaps_closed = gaps;
        st.feature_spur_edges_dropped = spurs;
        st.singularities = (0..dm.n_verts() as u32).filter(|&v| dm.index4(v) != 0).count();
        if std::env::var("FYM_RB_DEBUG").is_ok() {
            let sg: Vec<(u32, i32)> = (0..dm.n_verts() as u32).map(|v| (v, dm.index4(v))).filter(|x| x.1 != 0).collect();
            let mut md = Vec::new();
            for &(v, i) in &sg {
                let p = dm.pos[v as usize];
                let nn = sg.iter().filter(|x| x.0 != v).map(|x| dist(p, dm.pos[x.0 as usize])).fold(f64::INFINITY, f64::min);
                md.push(format!("v{v} i{i} cut{} nn{:.3}", dm.cut_deg[v as usize], nn / s0));
            }
            eprintln!("fymesher-quadwild singularities (nn in quad edges): {}", md.join(", "));
        }
        let mut tp = trace::TraceParams::new();
        tp.snap_t = self.params.snap_t;
        tp.cluster_r = self.params.sing_cluster_rel * s0;
        tp.attract_r = self.params.attract_rel * s0;
        tp.min_step = 0.05 * work.mean_edge_length();
        tp.max_steps = (20.0 * tp.max_len_rel * work.bbox_diag() / work.mean_edge_length().max(1e-12)).ceil().clamp(1000.0, 20_000.0) as usize;
        let mut tr = trace::Tracer::new(tp, work.bbox_diag());
        let mut lp = layout::LayoutParams::new();
        lp.select = self.params.select;
        lp.repair_rounds = self.params.repair_rounds;
        lp.max_normal_spread_deg = self.params.max_normal_spread_deg;
        lp.sliver_area = self.params.sliver_rel * s0 * s0;
        lp.flat_reach = self.params.flat_reach_rel * s0;
        lp.select_forceable = self.params.select_forceable;
        let (_lab, infos, lst) = layout::build(&mut dm, &mut tr, &lp);
        st.layout = lst.clone();
        if lst.invalid_patches > 0 {
            return Err(format!("{} invalid patches ({:.1} % of the area)", lst.invalid_patches, 100.0 * lst.invalid_faces_share));
        }
        let t_q = std::time::Instant::now();
        let ar = layout::arcs(&dm, &infos);
        st.arcs = ar.arcs.len();
        let patches = layout::patches(&infos, &ar)?;
        let budget = ((2.0 * work.area()) / (scale * scale)).round().max(2.0) as usize;
        // Bi-MDF with zero arcs first (T-junctions may collapse); if the collapsed mesh is not a manifold, arcs >= 1
        let mut attempt = 0;
        let (q, fits, ex) = loop {
            let lower = if attempt == 0 && self.params.zero_arcs { 0 } else { 1 };
            let (q, fits) = quantize::solve_for_budget(&patches, &ar, scale, budget, lower)?;
            let ex = grid::extract(&dm, &patches, &ar, &q);
            let ok = match &ex {
                Ok(e) => {
                    let c = e.pm.check();
                    c.nonmanifold_edges == 0 && c.inconsistent_edges == 0 && c.degenerate_faces == 0 && c.pinch_vertices == 0
                }
                Err(_) => false,
            };
            if ok || lower == 1 {
                st.zero_arcs_used = lower == 0;
                break (q, fits, ex?);
            }
            attempt += 1;
        };
        st.quant_fits_budget = fits;
        st.quads = q.quads;
        if std::env::var("FYM_RB_DEBUG").is_ok() {
            eprintln!("fymesher-quadwild t quantise + extract {:.1}s (scale x{:.1})", t_q.elapsed().as_secs_f64(), s0 / scale);
        }
        st.quant_spacing_rel = q.spacing / scale;
        if std::env::var("FYM_RB_DEBUG").is_ok() {
            eprintln!("fymesher-quadwild stats: {}", serde_json::to_string(&st).unwrap_or_default());
        }
        st.unlocated = ex.unlocated;
        let chk = ex.pm.check();
        if chk.nonmanifold_edges > 0 || chk.inconsistent_edges > 0 || chk.boundary_edges > 0 && work_is_closed(work) {
            return Err(format!("extracted mesh not manifold: {chk:?}"));
        }
        let mut flags = ex.flags;
        if self.params.mark_vertices_locked {
            for f in &mut flags {
                *f = (*f).max(1);
            }
        }
        Ok((ex.pm, flags))
    }
}

fn work_is_closed(m: &TriMesh) -> bool {
    let mut cnt: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    for t in &m.triangles {
        for k in 0..3 {
            *cnt.entry(fymesher_core::mesh::ekey(t[k], t[(k + 1) % 3])).or_insert(0) += 1;
        }
    }
    cnt.values().all(|&c| c == 2)
}

impl QuadBackend for RouteB {
    fn name(&self) -> &'static str {
        "route-b-quadwild-bimdf-qex"
    }

    fn extract(&self, work: &TriMesh, work_bvh: &Bvh, face_dirs: &[V3], snap: &[Snap], scale: f64, p: &QuadParams) -> (PolyMesh, Vec<u8>, BackendReport) {
        let t0 = std::time::Instant::now();
        let mut st = RunStats { scale, ..Default::default() };
        let res = self.run(work, face_dirs, scale, p, &mut st);
        st.seconds = t0.elapsed().as_secs_f64();
        match res {
            Ok((pm, flags)) => {
                st.ok = true;
                let rep = BackendReport {
                    backend: self.name().into(),
                    scale,
                    levels: st.layout.patches,
                    seconds_position: st.seconds,
                    offsets: OffsetStats::default(),
                    extract: ExtractStats { quads: pm.n_quads(), tris: pm.n_tris(), ..Default::default() },
                    flow: None,
                    pole_ops: None,
                };
                self.log.lock().unwrap().push(st);
                (pm, flags, rep)
            }
            Err(err) => {
                if std::env::var("FYM_RB_DEBUG").is_ok() {
                    eprintln!("fymesher-quadwild error: {err}");
                    eprintln!("fymesher-quadwild stats: {}", serde_json::to_string(&st).unwrap_or_default());
                }
                st.error = Some(err);
                self.log.lock().unwrap().push(st);
                // the driver replaces such a LOD by route A's; a direct backend call still returns a mesh
                let (pm, flags, mut br) = fymesher_core::quad::RouteA.extract(work, work_bvh, face_dirs, snap, scale, p);
                br.backend = format!("{}-fallback", self.name());
                (pm, flags, br)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fymesher_core::primitives::{cube, icosphere};
    use fymesher_core::quad::{poly::defects, QuadMode};
    use fymesher_core::{remesh_isotropic, IsotropicParams};

    fn qp() -> QuadParams {
        QuadParams { mode: QuadMode::Quad, refit: fymesher_core::quad::refit::RefitParams { samples: 20_000, ..Default::default() }, ..Default::default() }
    }

    fn check_lods(lods: &[PolyMesh], rep: &fymesher_core::quad::QuadReport, ch: &[driver::LodChoice]) {
        for ((l, r), c) in lods.iter().zip(&rep.lods).zip(ch) {
            let k = l.check();
            assert_eq!(c.chosen, "route-b", "LOD {} fell back: {:?}", r.lod, c);
            assert_eq!(defects(l), 0, "{k:?}");
            assert_eq!(k.boundary_edges, 0);
            assert_eq!(k.euler, 2);
            assert_eq!(k.tris, 0, "expected all quads, got {} triangles", k.tris);
            assert!(r.tris <= r.budget, "budget {} got {}", r.budget, r.tris);
        }
    }

    #[test]
    fn route_b_cube_is_clean_all_quads() {
        let (m, _) = remesh_isotropic(&cube(), &IsotropicParams { target_edge: 0.08, iterations: 6, ..Default::default() }, None).unwrap();
        let rb = RouteBParams { guard: "off".into(), ..Default::default() };
        let (lods, rep, _, ch) = driver::remesh_lods(&m, &[192, 96], &qp(), &rb).unwrap();
        check_lods(&lods, &rep, &ch);
    }

    #[test]
    fn route_b_sphere_is_clean_all_quads() {
        let m = icosphere(1.0, 4);
        let rb = RouteBParams { guard: "off".into(), ..Default::default() };
        let (lods, rep, _, ch) = driver::remesh_lods(&m, &[384, 192], &qp(), &rb).unwrap();
        check_lods(&lods, &rep, &ch);
    }

    #[test]
    fn route_b_is_deterministic() {
        let m = icosphere(1.0, 3);
        let rb = RouteBParams { guard: "off".into(), ..Default::default() };
        let (l1, _, _, _) = driver::remesh_lods(&m, &[192], &qp(), &rb).unwrap();
        let (l2, _, _, _) = driver::remesh_lods(&m, &[192], &qp(), &rb).unwrap();
        assert_eq!(l1[0].faces, l2[0].faces);
        for (a, b) in l1[0].positions.iter().zip(&l2[0].positions) {
            assert!(dist(*a, *b) < 1e-9, "non-deterministic position {a:?} vs {b:?}");
        }
    }
}

#[cfg(test)]
mod field_tests {
    use super::*;
    use fymesher_core::primitives::icosphere;

    /// The route-B vertex index (from per-face directions only) agrees with the core's singularities.
    #[test]
    fn index_matches_core_singularities() {
        let m = icosphere(1.0, 4);
        let fs = fymesher_core::detect_features(&m, 35.0);
        let (cf, _) = fymesher_core::field::cross_field(&m, &fs, None, &Default::default()).unwrap();
        let dm = dynmesh::DynMesh::new(&m, &cf.directions());
        let mine: Vec<(u32, i32)> = (0..m.n_verts() as u32).map(|v| (v, dm.index4(v))).filter(|x| x.1 != 0).collect();
        let mut core = cf.singularities.clone();
        core.sort_unstable();
        assert_eq!(mine, core, "mine {} core {}", mine.len(), core.len());
        let fp = fymesher_core::field::FieldParams { w_curv: 0.0, ..Default::default() };
        let (cf0, _) = fymesher_core::field::cross_field(&m, &fs, None, &fp).unwrap();
        eprintln!("sphere singularities: default field {} / w_curv 0: {}", core.len(), cf0.singularities.len());
    }
}
