//! The WATERTIGHT RULE post-condition (FYM-WT1): a closed input gives a closed output; the one exception is a
//! deliberate card / billboard output, labelled `open_by_design`.
//!
//! One function, [`watertight_check`], compares the input's topology summary with the output's. Both summaries run on
//! the POSITION-welded mesh: vertices with bit-identical f32 positions (the precision the GLB writer stores; `-0.0` ==
//! `0.0`) are one vertex, so a UV seam or a material border that an attribute writer splits is not a crack. Faces that
//! repeat a vertex after that weld (zero-length edge) are skipped: they bound nothing.
//!
//! `watertight` = 0 boundary edges, 0 non-manifold edges, 0 inconsistently wound edges, positive total signed volume
//! (`> 1e-9 x bbox diagonal^3` whenever any component has 3D volume `|V_c| > eps`, rejecting coincident opposite-wound
//! double walls; `>= -eps` when all components are flattened to ~0 volume, e.g. two back-to-back faces), AND every
//! strictly negative-volume component (`V_c < -eps`) enclosed as an interior cavity (`solid-angle winding >= 0.5` from
//! the other closed 3D components, rejecting an exposed inside-out component beside a larger outward shell while
//! accepting hollow voxel cavities). Both cavity shells and flattened parts are counted in
//! `nonpositive_volume_components`. An empty mesh counts as watertight.

use crate::edges::{edge_counts, face_components, EdgeTable};
use crate::mesh::TriMesh;

/// Topology summary of one mesh on its position-welded copy (see the module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct TopoSummary {
    /// Faces counted (after the position weld, faces that repeat a vertex skipped).
    pub faces: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub inconsistent_edges: usize,
    /// Edge-connected face components.
    pub components: usize,
    /// Components whose own signed volume is <= 0 (cavity shells, flattened parts, inside-out parts): reported only.
    pub nonpositive_volume_components: usize,
    /// Signed volume of the whole mesh (must not be negative beyond rounding for `watertight`).
    pub volume: f64,
    pub watertight: bool,
}

impl TopoSummary {
    /// FYM-FIX331: every edge is shared by exactly two faces, whichever way they are wound (a mesh wound inward as a
    /// whole is closed, though not `watertight`).
    pub fn closed(&self) -> bool {
        self.faces > 0 && self.boundary_edges == 0 && self.nonmanifold_edges == 0
    }
}

/// The post-condition record written into every mesh-writing command's JSON report (`watertight_check`).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct WatertightCheck {
    /// The output (worst of all written meshes) is watertight.
    pub watertight: bool,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub inconsistent_edges: usize,
    pub nonpositive_volume_components: usize,
    /// Signed volume of the output (the smallest of several written meshes).
    pub volume: f64,
    /// The input was watertight (same definition).
    pub input_watertight: bool,
    /// The input was watertight and an output is not: the WATERTIGHT RULE is broken unless `open_by_design`.
    pub opened: bool,
    /// The output is open on purpose (a card / billboard step whose recipe says so); labels, never hides, `opened`.
    pub open_by_design: bool,
    /// Meshes checked (quad: one per LOD; `run`: one per surface save, or the final surface when nothing is saved).
    pub meshes_checked: usize,
}

impl WatertightCheck {
    /// The rule is broken: a closed input gave an open output that is not labelled `open_by_design`.
    pub fn broken(&self) -> bool {
        self.opened && !self.open_by_design
    }

    /// Fold another output check of the same input into this one (worst case wins; counts are the maximum).
    pub fn merge(&mut self, o: &WatertightCheck) {
        if self.meshes_checked == 0 {
            *self = *o;
            return;
        }
        self.watertight &= o.watertight;
        self.boundary_edges = self.boundary_edges.max(o.boundary_edges);
        self.nonmanifold_edges = self.nonmanifold_edges.max(o.nonmanifold_edges);
        self.inconsistent_edges = self.inconsistent_edges.max(o.inconsistent_edges);
        self.nonpositive_volume_components = self.nonpositive_volume_components.max(o.nonpositive_volume_components);
        self.volume = self.volume.min(o.volume);
        self.input_watertight &= o.input_watertight;
        self.opened |= o.opened;
        self.open_by_design |= o.open_by_design;
        self.meshes_checked += o.meshes_checked;
    }

    /// The one-line human summary (stderr) of a broken rule.
    pub fn message(&self) -> String {
        format!(
            "watertight rule broken: the input is closed, the output is not ({} boundary edges, {} non-manifold edges, {} inconsistent edges, {} non-positive-volume components, signed volume {:.6e}); the output IS written",
            self.boundary_edges, self.nonmanifold_edges, self.inconsistent_edges, self.nonpositive_volume_components, self.volume
        )
    }
}

/// The weld key of [`position_welded`] (f32 bits, one zero). FYM-C3b: the arrangement steps check new vertices with it.
pub(crate) fn key(p: &crate::math::V3) -> [u32; 3] {
    // the GLB writer stores f32; +0.0 and -0.0 are one position
    let k = |x: f64| {
        let f = x as f32;
        if f == 0.0 { 0u32 } else { f.to_bits() }
    };
    [k(p[0]), k(p[1]), k(p[2])]
}

/// Faces of `m` re-indexed onto position-unique vertices (bit-identical f32 positions), faces that repeat a vertex
/// after the weld dropped; plus one representative position per new vertex.
pub fn position_welded(m: &TriMesh) -> TriMesh {
    let mut ids: std::collections::HashMap<[u32; 3], u32> = std::collections::HashMap::with_capacity(m.n_verts());
    let mut pos = Vec::new();
    let remap: Vec<u32> = m
        .positions
        .iter()
        .map(|p| {
            *ids.entry(key(p)).or_insert_with(|| {
                pos.push(*p);
                (pos.len() - 1) as u32
            })
        })
        .collect();
    let tris = m
        .triangles
        .iter()
        .map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]])
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .collect();
    TriMesh::new(pos, tris)
}

/// Signed solid angle subtended by triangle `(a, b, c)` at `pt` (Van Oosterom & Strackee 1983).
pub(crate) fn solid_angle_tri(pt: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let u = [a[0] - pt[0], a[1] - pt[1], a[2] - pt[2]];
    let v = [b[0] - pt[0], b[1] - pt[1], b[2] - pt[2]];
    let w = [c[0] - pt[0], c[1] - pt[1], c[2] - pt[2]];
    let lu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    let lv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let lw = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    if lu == 0.0 || lv == 0.0 || lw == 0.0 {
        return 0.0;
    }
    let det = u[0] * (v[1] * w[2] - v[2] * w[1])
        - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0]);
    let uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let vw = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
    let wu = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
    let denom = lu * lv * lw + uv * lw + vw * lu + wu * lv;
    2.0 * det.atan2(denom)
}

/// Topology summary of `m` on its position-welded copy.
pub fn topo_summary(m: &TriMesh) -> TopoSummary {
    let w = position_welded(m);
    let et = EdgeTable::build(&w.triangles);
    let c = edge_counts(&w.triangles, &et);
    let (lab, sizes) = face_components(&w.triangles, &et, |_| true);
    // signed volume per component about the bounding-box centre (keeps an off-centre mesh well conditioned)
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    // only vertices a kept face uses: an orphan vertex bounds nothing and must not inflate eps / the diagonal
    for t in &w.triangles {
        for &v in t {
            let p = w.positions[v as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let o = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let nc = sizes.len();
    let mut vol = vec![0.0f64; nc];
    let mut comp_lo = vec![[f64::INFINITY; 3]; nc];
    let mut comp_hi = vec![[f64::NEG_INFINITY; 3]; nc];
    let mut best_area2 = vec![-1.0f64; nc];
    let mut best_face = vec![0usize; nc];
    for (f, t) in w.triangles.iter().enumerate() {
        let comp = lab[f] as usize;
        let pa = w.positions[t[0] as usize];
        let pb = w.positions[t[1] as usize];
        let pc = w.positions[t[2] as usize];
        for p in [pa, pb, pc] {
            for k in 0..3 {
                comp_lo[comp][k] = comp_lo[comp][k].min(p[k]);
                comp_hi[comp][k] = comp_hi[comp][k].max(p[k]);
            }
        }
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let area2 = nx * nx + ny * ny + nz * nz;
        if area2 > best_area2[comp] {
            best_area2[comp] = area2;
            best_face[comp] = f;
        }
        let a = [pa[0] - o[0], pa[1] - o[1], pa[2] - o[2]];
        let b = [pb[0] - o[0], pb[1] - o[1], pb[2] - o[2]];
        let cc = [pc[0] - o[0], pc[1] - o[1], pc[2] - o[2]];
        vol[comp] +=
            a[0] * (b[1] * cc[2] - b[2] * cc[1]) - a[1] * (b[0] * cc[2] - b[2] * cc[0]) + a[2] * (b[0] * cc[1] - b[1] * cc[0]);
    }
    let nonpos = vol.iter().filter(|v| v.partial_cmp(&&0.0) != Some(std::cmp::Ordering::Greater)).count();
    let total: f64 = vol.iter().sum::<f64>() / 6.0;
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    let eps = 1e-9 * diag.powi(3);
    // When any component has 3D volume (|V_c| > eps), total signed volume must be strictly positive (> eps), rejecting
    // coincident opposite-wound double walls (+V and -V -> total ~ 0); when every component is flattened to ~0 volume
    // (two back-to-back faces), total >= -eps stays watertight.
    let has_3d = vol.iter().any(|v| (v.abs() / 6.0) > eps);
    let vol_ok = if w.triangles.is_empty() {
        true
    } else if has_3d {
        total > eps
    } else {
        total >= -eps
    };
    let edges_ok = c.boundary == 0 && c.nonmanifold == 0 && c.inconsistent == 0;
    // Every strictly negative-volume component (V_k < -eps) must be an enclosed interior cavity (solid-angle winding
    // >= 0.5 from the other closed 3D components), rejecting an exposed inside-out component beside a larger shell.
    let pad = 1e-12 * diag.max(1.0);
    let cavities_ok = edges_ok
        && vol_ok
        && (0..nc).all(|k| {
            if vol[k] / 6.0 >= -eps {
                return true;
            }
            let tf = w.triangles[best_face[k]];
            let (pa, pb, pc) = (w.positions[tf[0] as usize], w.positions[tf[1] as usize], w.positions[tf[2] as usize]);
            let pt = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0];
            let candidate_shell: Vec<bool> = (0..nc)
                .map(|j| {
                    j != k
                        && (vol[j].abs() / 6.0) > eps
                        && (0..3).all(|d| pt[d] >= comp_lo[j][d] - pad && pt[d] <= comp_hi[j][d] + pad)
                })
                .collect();
            if !candidate_shell.iter().any(|&x| x) {
                return false;
            }
            let mut omega = 0.0f64;
            for (f, t) in w.triangles.iter().enumerate() {
                if candidate_shell[lab[f] as usize] {
                    omega += solid_angle_tri(
                        pt,
                        w.positions[t[0] as usize],
                        w.positions[t[1] as usize],
                        w.positions[t[2] as usize],
                    );
                }
            }
            omega / (4.0 * std::f64::consts::PI) >= 0.5
        });
    TopoSummary {
        faces: w.triangles.len(),
        boundary_edges: c.boundary,
        nonmanifold_edges: c.nonmanifold,
        inconsistent_edges: c.inconsistent,
        components: nc,
        nonpositive_volume_components: nonpos,
        volume: total,
        watertight: edges_ok && vol_ok && cavities_ok,
    }
}

/// True when `m` (on its position-welded copy) has any closed, consistently wound edge-connected component whose own
/// signed volume is strictly negative (`< -1e-9 * comp_diag^3`) and that is NOT enclosed as an interior cavity inside
/// other closed 3D components (`solid-angle winding < 0.5`). Unlike [`topo_summary`], an open sheet or a non-manifold
/// seam on *another* component does not mask an exposed inside-out closed component.
pub fn has_exposed_negative_component(m: &TriMesh) -> bool {
    let w = position_welded(m);
    if w.triangles.is_empty() {
        return false;
    }
    let et = EdgeTable::build(&w.triangles);
    let (lab, sizes) = face_components(&w.triangles, &et, |_| true);
    let nc = sizes.len();
    if nc == 0 {
        return false;
    }
    let mut comp_closed_consistent = vec![true; nc];
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() != 2 || EdgeTable::forward(&w.triangles, s[0]) == EdgeTable::forward(&w.triangles, s[1]) {
            for &inc in s {
                comp_closed_consistent[lab[(inc >> 2) as usize] as usize] = false;
            }
        }
    }
    let mut comp_lo = vec![[f64::INFINITY; 3]; nc];
    let mut comp_hi = vec![[f64::NEG_INFINITY; 3]; nc];
    let mut best_area2 = vec![-1.0f64; nc];
    let mut best_face = vec![0usize; nc];
    for (f, t) in w.triangles.iter().enumerate() {
        let comp = lab[f] as usize;
        for &v in t {
            let p = w.positions[v as usize];
            for k in 0..3 {
                comp_lo[comp][k] = comp_lo[comp][k].min(p[k]);
                comp_hi[comp][k] = comp_hi[comp][k].max(p[k]);
            }
        }
        let (pa, pb, pc) = (w.positions[t[0] as usize], w.positions[t[1] as usize], w.positions[t[2] as usize]);
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let area2 = nx * nx + ny * ny + nz * nz;
        if area2 > best_area2[comp] {
            best_area2[comp] = area2;
            best_face[comp] = f;
        }
    }
    let mut vol = vec![0.0f64; nc];
    for (f, t) in w.triangles.iter().enumerate() {
        let comp = lab[f] as usize;
        let o = [
            0.5 * (comp_lo[comp][0] + comp_hi[comp][0]),
            0.5 * (comp_lo[comp][1] + comp_hi[comp][1]),
            0.5 * (comp_lo[comp][2] + comp_hi[comp][2]),
        ];
        let (pa, pb, pc) = (w.positions[t[0] as usize], w.positions[t[1] as usize], w.positions[t[2] as usize]);
        let a = [pa[0] - o[0], pa[1] - o[1], pa[2] - o[2]];
        let b = [pb[0] - o[0], pb[1] - o[1], pb[2] - o[2]];
        let cc = [pc[0] - o[0], pc[1] - o[1], pc[2] - o[2]];
        vol[comp] +=
            (a[0] * (b[1] * cc[2] - b[2] * cc[1]) - a[1] * (b[0] * cc[2] - b[2] * cc[0]) + a[2] * (b[0] * cc[1] - b[1] * cc[0])) / 6.0;
    }
    let comp_eps: Vec<f64> = (0..nc)
        .map(|k| {
            let d = ((comp_hi[k][0] - comp_lo[k][0]).powi(2)
                + (comp_hi[k][1] - comp_lo[k][1]).powi(2)
                + (comp_hi[k][2] - comp_lo[k][2]).powi(2))
            .sqrt();
            1e-9 * d.powi(3)
        })
        .collect();
    for k in 0..nc {
        if !comp_closed_consistent[k] || !vol[k].is_finite() || vol[k] >= -comp_eps[k] {
            continue;
        }
        let tf = w.triangles[best_face[k]];
        let (pa, pb, pc) = (w.positions[tf[0] as usize], w.positions[tf[1] as usize], w.positions[tf[2] as usize]);
        let pt = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0];
        let candidate_shell: Vec<bool> = (0..nc)
            .map(|j| {
                let dj = ((comp_hi[j][0] - comp_lo[j][0]).powi(2)
                    + (comp_hi[j][1] - comp_lo[j][1]).powi(2)
                    + (comp_hi[j][2] - comp_lo[j][2]).powi(2))
                .sqrt();
                let pad = 1e-12 * dj.max(1.0);
                j != k
                    && comp_closed_consistent[j]
                    && vol[j].abs() > comp_eps[j]
                    && (0..3).all(|d| pt[d] >= comp_lo[j][d] - pad && pt[d] <= comp_hi[j][d] + pad)
            })
            .collect();
        if !candidate_shell.iter().any(|&x| x) {
            return true;
        }
        let mut omega = 0.0f64;
        for (f, t) in w.triangles.iter().enumerate() {
            if candidate_shell[lab[f] as usize] {
                omega += solid_angle_tri(
                    pt,
                    w.positions[t[0] as usize],
                    w.positions[t[1] as usize],
                    w.positions[t[2] as usize],
                );
            }
        }
        if omega / (4.0 * std::f64::consts::PI) < 0.5 {
            return true;
        }
    }
    false
}

/// THE post-condition: the input's summary (from [`topo_summary`] on the mesh as loaded) against the written output.
/// `opened` = input watertight and output not. An open input is never an error (fields only).
pub fn watertight_check(input: &TopoSummary, out: &TriMesh, open_by_design: bool) -> WatertightCheck {
    let s = topo_summary(out);
    // FYM-F1 (debug builds only, tests): env `FYMESHER_DEBUG_TEST_FORCE_OPEN=1` reports every checked output as open,
    // so a test can prove that a mesh-writing command runs this check at all (crates/fymesher-cli/tests/f1_findings.rs)
    #[cfg(debug_assertions)]
    let s = if std::env::var_os("FYMESHER_DEBUG_TEST_FORCE_OPEN").is_some_and(|v| !v.is_empty()) {
        TopoSummary { watertight: false, boundary_edges: s.boundary_edges.max(1), ..s }
    } else {
        s
    };
    WatertightCheck {
        watertight: s.watertight,
        boundary_edges: s.boundary_edges,
        nonmanifold_edges: s.nonmanifold_edges,
        inconsistent_edges: s.inconsistent_edges,
        nonpositive_volume_components: s.nonpositive_volume_components,
        volume: s.volume,
        input_watertight: input.watertight,
        opened: input.watertight && !s.watertight,
        open_by_design,
        meshes_checked: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, icosphere};

    #[test]
    fn closed_primitives_are_watertight() {
        for m in [cube(), icosphere(1.0, 2)] {
            let s = topo_summary(&m);
            assert!(s.watertight, "{s:?}");
            assert_eq!(s.components, 1);
        }
    }

    #[test]
    fn a_dropped_face_opens_and_is_reported() {
        let m = icosphere(1.0, 2);
        let inp = topo_summary(&m);
        let mut o = m.clone();
        o.triangles.pop();
        let c = watertight_check(&inp, &o, false);
        assert!(c.opened && c.broken() && !c.watertight);
        assert_eq!(c.boundary_edges, 3);
        let c = watertight_check(&inp, &o, true);
        assert!(c.opened && !c.broken());
    }

    #[test]
    fn an_open_input_is_never_opened() {
        let mut m = icosphere(1.0, 2);
        m.triangles.pop();
        let inp = topo_summary(&m);
        let mut o = m.clone();
        o.triangles.pop();
        let c = watertight_check(&inp, &o, false);
        assert!(!c.input_watertight && !c.opened && !c.broken());
    }

    #[test]
    fn inside_out_is_not_watertight() {
        let mut m = cube();
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
        let s = topo_summary(&m);
        assert!(!s.watertight);
        assert_eq!(s.nonpositive_volume_components, 1);
        assert_eq!(s.boundary_edges, 0);
        assert!(s.volume < 0.0);
    }

    #[test]
    fn an_orphan_vertex_does_not_loosen_the_volume_tolerance() {
        // an unreferenced far vertex must not inflate the bbox diagonal (and so eps) until an inside-out cube passes
        let mut m = cube();
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
        m.positions.push([1.0e4, 0.0, 0.0]);
        let s = topo_summary(&m);
        assert!(!s.watertight, "{s:?}");
        assert!(s.volume < 0.0);
    }

    #[test]
    fn a_flat_closed_pair_is_not_opened() {
        // two back-to-back triangles: closed, consistently wound, volume 0 (what a decimation stall can leave)
        let m = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2], [0, 2, 1]]);
        let s = topo_summary(&m);
        assert!(s.watertight, "{s:?}");
    }

    #[test]
    fn a_cavity_shell_wound_inward_is_still_watertight() {
        // hollow ball: outer sphere outward + inner sphere inward (voxel output of a hollow part)
        let outer = icosphere(1.0, 2);
        let mut inner = icosphere(0.5, 2);
        for t in &mut inner.triangles {
            t.swap(1, 2);
        }
        let n = outer.positions.len() as u32;
        let mut pos = outer.positions.clone();
        pos.extend_from_slice(&inner.positions);
        let mut tris = outer.triangles.clone();
        tris.extend(inner.triangles.iter().map(|t| [t[0] + n, t[1] + n, t[2] + n]));
        let s = topo_summary(&TriMesh::new(pos, tris));
        assert!(s.watertight, "{s:?}");
        assert_eq!(s.nonpositive_volume_components, 1);
    }

    #[test]
    fn a_uv_seam_split_is_not_a_crack() {
        // split every vertex per face corner (what a per-wedge GLB writer does): still watertight after the weld
        let m = icosphere(1.0, 1);
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        for t in &m.triangles {
            let b = pos.len() as u32;
            for &v in t {
                pos.push(m.positions[v as usize]);
            }
            tris.push([b, b + 1, b + 2]);
        }
        let split = TriMesh::new(pos, tris);
        assert!(topo_summary(&split).watertight);
        // but a real 1-ulp gap in f32 is a crack
        let mut gap = split.clone();
        let p = gap.positions[0];
        gap.positions[0] = [f64::from(f32::from_bits((p[0] as f32).to_bits() + 1)), p[1], p[2]];
        assert!(!topo_summary(&gap).watertight);
    }

    #[test]
    fn off_centre_closed_mesh_stays_watertight() {
        let mut m = icosphere(1.0, 3);
        for p in &mut m.positions {
            p[0] += 1e5;
        }
        assert!(topo_summary(&m).watertight);
    }

    #[test]
    fn merge_takes_the_worst() {
        let m = icosphere(1.0, 1);
        let inp = topo_summary(&m);
        let mut a = watertight_check(&inp, &m, false);
        let mut o = m.clone();
        o.triangles.pop();
        a.merge(&watertight_check(&inp, &o, false));
        assert!(a.opened && !a.watertight && a.meshes_checked == 2 && a.boundary_edges == 3);
        let mut e = WatertightCheck::default();
        e.merge(&a);
        assert_eq!(e, a);
    }

    fn concat_parts(parts: &[TriMesh]) -> TriMesh {
        let mut pos = Vec::new();
        let mut tri = Vec::new();
        for m in parts {
            let off = pos.len() as u32;
            pos.extend_from_slice(&m.positions);
            tri.extend(m.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        }
        TriMesh::new(pos, tri)
    }

    fn transform(m: &TriMesh, scale: f64, shift: [f64; 3], flip: bool) -> TriMesh {
        let pos = m
            .positions
            .iter()
            .map(|p| [p[0] * scale + shift[0], p[1] * scale + shift[1], p[2] * scale + shift[2]])
            .collect();
        let mut tri = m.triangles.clone();
        if flip {
            for t in &mut tri {
                t.swap(1, 2);
            }
        }
        TriMesh::new(pos, tri)
    }

    #[test]
    fn exposed_inside_out_component_beside_larger_shell_is_not_watertight() {
        // Attack A (FYM-WT1v): a small inside-out closed component beside a larger outward cube keeps total volume > 0
        // and inconsistent_edges == 0, yet has an exposed inverted shell (NOT an enclosed interior cavity).
        let big_out = transform(&cube(), 4.0, [0.0, 0.0, 0.0], false);
        let small_in = transform(&icosphere(0.5, 2), 1.0, [5.0, 0.0, 0.0], true);
        let m = concat_parts(&[big_out.clone(), small_in]);
        let s = topo_summary(&m);
        assert!(s.volume > 0.0 && s.boundary_edges == 0 && s.inconsistent_edges == 0, "{s:?}");
        assert_eq!(s.nonpositive_volume_components, 1);
        assert!(!s.watertight, "disjoint inside-out component must not pass watertight: {s:?}");

        // Also test an inside-out sphere inside the AABB of an outward shell (e.g. inside an open courtyard / C-frame
        // of boxes) without actually being enclosed by it: solid-angle winding is 0, so it must still be rejected.
        let left = transform(&cube(), 1.0, [-2.0, 0.0, 0.0], false);
        let right = transform(&cube(), 1.0, [2.0, 0.0, 0.0], false);
        let top = transform(&cube(), 1.0, [0.0, 2.0, 0.0], false);
        let bot = transform(&cube(), 1.0, [0.0, -2.0, 0.0], false);
        let centre_flipped = transform(&icosphere(0.3, 1), 1.0, [0.0, 0.0, 0.0], true);
        let s2 = topo_summary(&concat_parts(&[left, right, top, bot, centre_flipped]));
        assert!(s2.volume > 0.0 && !s2.watertight, "un-enclosed flipped shell inside AABB must fail: {s2:?}");
    }

    #[test]
    fn coincident_opposite_winding_double_wall_is_not_watertight() {
        // Attack B (FYM-WT1v): two closed shells with opposite winding (+V and -V, total volume 0).
        // 1) Exact coincident f32 vertices: position weld merges vertices -> degree-4 non-manifold edges.
        let c_out = cube();
        let c_in = transform(&cube(), 1.0, [0.0, 0.0, 0.0], true);
        let exact_wall = concat_parts(&[c_out.clone(), c_in]);
        let s_exact = topo_summary(&exact_wall);
        assert!(!s_exact.watertight && s_exact.nonmanifold_edges == 18, "{s_exact:?}");

        // 2) 1-ulp f32 offset opposite-winding double wall: vertices do NOT weld (`nonmanifold_edges == 0`),
        // `boundary_edges == 0`, `inconsistent_edges == 0`, and `total == 0`: must still be rejected!
        let eps_shift = f64::from(f32::from_bits(0.5f32.to_bits() + 1) - 0.5f32);
        let c_in_shifted = transform(&cube(), 1.0, [eps_shift, 0.0, 0.0], true);
        let unwelded_wall = concat_parts(&[c_out, c_in_shifted]);
        let s_unwelded = topo_summary(&unwelded_wall);
        assert_eq!((s_unwelded.boundary_edges, s_unwelded.nonmanifold_edges, s_unwelded.inconsistent_edges), (0, 0, 0));
        assert!(!s_unwelded.watertight, "unwelded opposite-winding double wall (volume ~0) must fail: {s_unwelded:?}");
    }

    #[test]
    fn pinched_nonmanifold_vertex_closed_bowtie_is_watertight_by_design() {
        // Attack C (FYM-WT1v): two outward closed cubes sharing one corner vertex (0.5, 0.5, 0.5) have 0 boundary edges,
        // 0 non-manifold edges, positive volume, and no holes (`TriMesh::split_pinch_vertices` splits to identical 3D
        // coordinates that `position_welded` merges back; `metrics.rs` tracks vertex pinch under `manifold` separately).
        let bowtie = concat_parts(&[cube(), transform(&cube(), 1.0, [1.0, 1.0, 1.0], false)]);
        let s = topo_summary(&bowtie);
        assert!(s.watertight && s.boundary_edges == 0 && s.nonmanifold_edges == 0, "{s:?}");
    }

    // FYM-STR2 (AUD2c screen survivor X5): a closed mesh with ONE face wound the wrong way has no boundary and no
    // non-manifold edge and still a positive volume, but it is not watertight (3 inconsistent edges).
    #[test]
    fn str2_one_flipped_face_is_not_watertight() {
        let mut m = icosphere(1.0, 2);
        m.triangles[7].swap(1, 2);
        let s = topo_summary(&m);
        assert_eq!((s.boundary_edges, s.nonmanifold_edges, s.inconsistent_edges), (0, 0, 3), "{s:?}");
        assert!(s.volume > 0.0, "{s:?}");
        assert!(!s.watertight, "an inconsistently wound face breaks the WATERTIGHT RULE: {s:?}");
    }
}
