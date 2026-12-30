//! FYM-UV4 item 3b: mirror-symmetric stacking (opt-in, `stack.symmetric` / `fymesher uv --stack-symmetric`).
//!
//! The mirror plane is found the way `metric.mirror_asym` (quad::guided::mirror_asymmetry) measures symmetry: reflect
//! the surface across a candidate plane and compare. Candidates: the three coordinate planes and the three principal
//! planes (covariance of the vertices), each through the area-weighted centroid, the vertex mean and the middle of the
//! extent along its normal. A face is paired when the reflection
//! of its three corners lands on the three corners of another face (within `tol` x the bounding-box diagonal). The
//! candidate with the largest paired area wins if that area is at least `min_paired` of the surface.
//!
//! Then the faces on the negative side whose partner is on the positive side are left out; the rest (the master half
//! plus every unpaired face) is unwrapped as usual, and every left-out face takes the UVs of its partner's
//! corresponding corners: the two halves share one region of the atlas (the usual "mirrored UVs" of game art). This
//! breaks unique baking: a bake writes both halves into the same texels. The copies are mirror images, so their UV
//! triangles are wound the other way (flipped) by construction; the report names the plane and the stacked faces, and
//! the guarantees (0 flips, 0 overlaps) are checked on the master half.

use super::{unwrap, UvOut, UvParams};
use crate::math::{dist, dot, sub, V3};
use crate::mesh::TriMesh;
use crate::Result;
use std::collections::HashMap;

/// Stacking parameters (FYM-UV4).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StackParams {
    /// stack mirror-symmetric halves on each other (breaks unique baking)
    pub symmetric: bool,
    /// position tolerance, relative to the bounding-box diagonal
    pub tol: f64,
    /// the paired share of the surface area needed to stack
    pub min_paired: f64,
}

impl Default for StackParams {
    fn default() -> Self {
        StackParams { symmetric: false, tol: 1e-5, min_paired: 0.3 }
    }
}

impl StackParams {
    pub(crate) fn validate(&self) -> std::result::Result<(), String> {
        if !(self.tol.is_finite() && self.tol > 0.0 && self.tol <= 0.1) {
            return Err(format!("stack.tol {} outside (0, 0.1]", self.tol));
        }
        if !(self.min_paired.is_finite() && (0.0..=1.0).contains(&self.min_paired)) {
            return Err(format!("stack.min_paired {} outside 0..=1", self.min_paired));
        }
        Ok(())
    }
}

/// What stacking did.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct StackReport {
    /// plane n . x = d (unit n), or null when no plane qualified
    pub plane: Option<[f64; 4]>,
    /// faces that took their mirror partner's UVs (their UV triangles are mirror images: wound the other way)
    pub stacked_faces: usize,
    /// share of the surface area stacked onto the master half
    pub stacked_area_share: f64,
    /// best paired share found (also when below min_paired)
    pub paired_share: f64,
}

fn reflect(p: V3, n: V3, d: f64) -> V3 {
    let s = 2.0 * (dot(p, n) - d);
    [p[0] - s * n[0], p[1] - s * n[1], p[2] - s * n[2]]
}

struct Grid {
    cell: f64,
    map: HashMap<[i64; 3], Vec<u32>>,
}

impl Grid {
    fn key(&self, p: V3) -> [i64; 3] {
        p.map(|x| (x / self.cell).floor() as i64)
    }
    fn nearest(&self, pos: &[V3], p: V3, tol: f64) -> Option<u32> {
        let k = self.key(p);
        let mut best: Option<(f64, u32)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(l) = self.map.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        for &v in l {
                            let dd = dist(pos[v as usize], p);
                            if dd <= tol && best.is_none_or(|b| (dd, v) < b) {
                                best = Some((dd, v));
                            }
                        }
                    }
                }
            }
        }
        best.map(|b| b.1)
    }
}

/// Partner face of every face across the plane (or u32::MAX), with the corner map (corner of f -> corner of partner).
fn pairing(m: &TriMesh, grid: &Grid, n: V3, d: f64, tol: f64, face_of: &HashMap<[u32; 3], u32>) -> Vec<(u32, [u8; 3])> {
    let vmap: Vec<Option<u32>> = m.positions.iter().map(|&p| grid.nearest(&m.positions, reflect(p, n, d), tol)).collect();
    m.triangles
        .iter()
        .enumerate()
        .map(|(f, tr)| {
            let mv = tr.map(|v| vmap[v as usize]);
            let (Some(a), Some(b), Some(c)) = (mv[0], mv[1], mv[2]) else { return (u32::MAX, [0; 3]) };
            let mut key = [a, b, c];
            key.sort_unstable();
            match face_of.get(&key) {
                Some(&g) if g as usize != f => {
                    let tg = m.triangles[g as usize];
                    let cm = [a, b, c].map(|x| tg.iter().position(|&y| y == x).unwrap_or(0) as u8);
                    (g, cm)
                }
                _ => (u32::MAX, [0; 3]),
            }
        })
        .collect()
}

/// Unwrap with mirror stacking (`p.stack.symmetric`); falls back to the plain unwrap when no plane qualifies.
#[allow(clippy::type_complexity)]
pub(super) fn unwrap_stacked(m: &TriMesh, p: &UvParams) -> Result<UvOut> {
    let mut inner = p.clone();
    inner.stack.symmetric = false;
    let sp = &p.stack;
    let nf = m.n_faces();
    // weld for the pairing (exact positions), like the unwrapper's own topology
    let mut wid: HashMap<[u64; 3], u32> = HashMap::new();
    let mut wpos: Vec<V3> = Vec::new();
    let remap: Vec<u32> = m
        .positions
        .iter()
        .map(|q| {
            let k = q.map(|x| if x == 0.0 { 0u64 } else { x.to_bits() });
            *wid.entry(k).or_insert_with(|| {
                wpos.push(*q);
                (wpos.len() - 1) as u32
            })
        })
        .collect();
    let wm = TriMesh::new(wpos, m.triangles.iter().map(|t| t.map(|v| remap[v as usize])).collect());
    let diag = wm.bbox_diag();
    let tol = sp.tol * diag.max(1e-300);
    let area: Vec<f64> = (0..nf).map(|f| wm.face_area(f)).collect();
    let full_degen = super::count_degenerate_faces(&wm.positions, &area);
    let tot: f64 = area.iter().sum();
    let mut srep = StackReport::default();
    if !(tot > 0.0) || nf < 2 {
        let mut o = unwrap(m, &inner)?;
        o.report.degenerate_faces = full_degen;
        o.report.stack = Some(srep);
        return Ok(o);
    }
    let mut c = [0.0; 3];
    for (f, &af) in area.iter().enumerate() {
        let (a, b, cc) = wm.tri(f);
        for k in 0..3 {
            c[k] += af * (a[k] + b[k] + cc[k]) / 3.0;
        }
    }
    let c = c.map(|x| x / tot);
    let mut cov = [[0.0; 3]; 3];
    for q in &wm.positions {
        let d = sub(*q, c);
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let (_, ev) = crate::prepass::sym_eigen(cov);
    let mut normals: Vec<V3> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for k in 0..3 {
        let v = [ev[0][k], ev[1][k], ev[2][k]];
        let l = dot(v, v).sqrt();
        if l > 0.0 {
            let v = v.map(|x| x / l);
            if normals.iter().all(|u| dot(*u, v).abs() < 1.0 - 1e-9) {
                normals.push(v);
            }
        }
    }
    let mut grid = Grid { cell: (4.0 * tol).max(1e-300), map: HashMap::new() };
    for (i, q) in wm.positions.iter().enumerate() {
        let k = grid.key(*q);
        grid.map.entry(k).or_default().push(i as u32);
    }
    let mut face_of: HashMap<[u32; 3], u32> = HashMap::with_capacity(nf);
    for (f, t) in wm.triangles.iter().enumerate() {
        let mut k = *t;
        k.sort_unstable();
        face_of.entry(k).or_insert(f as u32);
    }
    let mut best: Option<(f64, V3, f64, Vec<(u32, [u8; 3])>)> = None;
    // plane offsets per normal: through the area centroid, the vertex mean and the middle of the extent along the
    // normal (a mirror-symmetric vertex set is centred on its plane even when the face areas are not)
    let nv = wm.positions.len().max(1) as f64;
    let vm = wm.positions.iter().fold([0.0; 3], |a, q| [a[0] + q[0], a[1] + q[1], a[2] + q[2]]).map(|x| x / nv);
    for n in normals {
        let (lo, hi) = wm.positions.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), q| {
            let x = dot(n, *q);
            (lo.min(x), hi.max(x))
        });
        let mut ds: Vec<f64> = Vec::with_capacity(3);
        for d in [dot(n, c), dot(n, vm), 0.5 * (lo + hi)] {
            if ds.iter().all(|e| (e - d).abs() > tol) {
                ds.push(d);
            }
        }
        for d in ds {
            crate::progress::checkpoint();
            let pr = pairing(&wm, &grid, n, d, tol, &face_of);
            let share: f64 = (0..nf).filter(|&f| pr[f].0 != u32::MAX).map(|f| area[f]).sum::<f64>() / tot;
            if best.as_ref().is_none_or(|b| share > b.0 + 1e-12) {
                best = Some((share, n, d, pr));
            }
        }
    }
    let (share, n, d, pr) = best.expect("at least 3 candidates");
    srep.paired_share = share;
    if share < sp.min_paired || share <= 0.0 {
        let mut o = unwrap(m, &inner)?;
        o.report.degenerate_faces = full_degen;
        o.report.stack = Some(srep);
        return Ok(o);
    }
    // side of a face: its centroid against the plane; copies = negative side with a positive-side partner
    let side = |f: usize| -> f64 {
        let (a, b, cc) = wm.tri(f);
        dot([(a[0] + b[0] + cc[0]) / 3.0, (a[1] + b[1] + cc[1]) / 3.0, (a[2] + b[2] + cc[2]) / 3.0], n) - d
    };
    let eps = tol;
    let copy: Vec<bool> = (0..nf).map(|f| pr[f].0 != u32::MAX && side(f) < -eps && side(pr[f].0 as usize) > eps && pr[pr[f].0 as usize].0 == f as u32).collect();
    let master: Vec<u32> = (0..nf as u32).filter(|&f| !copy[f as usize]).collect();
    let sub_m = TriMesh::new(m.positions.clone(), master.iter().map(|&f| m.triangles[f as usize]).collect());
    let o = unwrap(&sub_m, &inner)?;
    let mut uv = vec![[0.0f32; 2]; 3 * nf];
    let mut chart_of_face = vec![0u32; nf];
    let mut row = vec![u32::MAX; nf];
    for (i, &f) in master.iter().enumerate() {
        row[f as usize] = i as u32;
        chart_of_face[f as usize] = o.chart_of_face[i];
        for k in 0..3 {
            uv[3 * f as usize + k] = o.uv[3 * i + k];
        }
    }
    let mut stacked_area = 0.0;
    for f in 0..nf {
        if !copy[f] {
            continue;
        }
        let (g, cmap) = pr[f];
        let i = row[g as usize] as usize;
        chart_of_face[f] = o.chart_of_face[i];
        for k in 0..3 {
            uv[3 * f + k] = o.uv[3 * i + cmap[k] as usize];
        }
        srep.stacked_faces += 1;
        stacked_area += area[f];
    }
    srep.plane = Some([n[0], n[1], n[2], d]);
    srep.stacked_area_share = stacked_area / tot;
    let mut report = o.report;
    report.faces = nf;
    report.degenerate_faces = full_degen;
    report.stack = Some(srep);
    Ok(UvOut { uv, chart_of_face, report, seconds: o.seconds })
}
