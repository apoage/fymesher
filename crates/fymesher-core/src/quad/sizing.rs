//! Adaptive sizing s(x) for the position field (M3 rework-1, V-FYMESHER-M3 MUST (M4)).
//!
//! A uniform lattice spends its faces evenly: on the barrel 56 % of LOD0 went to flat walls while the hoops and rims
//! starved, and on the shotgun a 12.7 mm spacing cut 8-15 mm parts. Here each working-copy vertex gets a density d
//! (cells per unit length relative to the base spacing; the lattice spacing there is s / d), the largest of:
//! - curvature: d = s0 x kappa / theta0 (kappa = largest normal turn per unit length to a neighbour; theta0 = the turn
//!   one quad edge may take);
//! - features: snapped vertices (creases, corners) get `feature_density`;
//! - thinness: a ray from the vertex inward that meets the other side at t < `thin_rel` x s0 gives sqrt(thin_rel s0 / t);
//! - a floor `flat_density` (< 1: flat panels get larger quads).
//!
//! The density spreads from dense vertices by distance (falling by `spread_grad` per base spacing), is smoothed, and
//! clamped to [min, max]. Own code; the idea (curvature-adaptive quad density in a position field) is QuadriFlow's /
//! Instant Meshes' adaptive mode (PAPERS #3, #4), written from the papers.

use super::posfield::{vertex_normals, Snap};
use crate::bvh::Bvh;
use crate::math::*;
use crate::mesh::TriMesh;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SizingParams {
    pub enabled: bool,
    pub min_density: f64,
    pub max_density: f64,
    pub flat_density: f64,
    /// Normal turn (degrees) one quad edge may take before the density goes up.
    pub curv_angle_deg: f64,
    pub feature_density: f64,
    /// Thin parts: inward ray distance under thin_rel x s0 raises the density.
    pub thin_rel: f64,
    /// The density spreads from dense vertices, falling by `spread_grad` per base spacing (Gauss-Seidel sweeps:
    /// 4 x `spread_rings` at most). `spread_decay` is unused (kept for old parameter files).
    pub spread_rings: usize,
    pub spread_decay: f64,
    pub spread_grad: f64,
    pub smooth_iters: usize,
    /// 1-ring averaging rounds of the vertex normals before the curvature term.
    pub normal_smooth: usize,
}

impl Default for SizingParams {
    fn default() -> Self {
        SizingParams {
            // off (M3 rework-1, measured): the per-vertex lattices of a scalar adaptive spacing disagree, the raw
            // extraction leaves triangles (cube 96 quads / 0 triangles -> 85 / 106) and the barrel / cooler lose
            // fidelity (docs/STATUS.md §M3R1); kept behind the switch
            enabled: false,
            min_density: 0.5,
            max_density: 2.0,
            flat_density: 0.75,
            curv_angle_deg: 25.0,
            feature_density: 1.4,
            thin_rel: 2.0,
            spread_rings: 3,
            spread_decay: 0.85,
            spread_grad: 1.5,
            smooth_iters: 2,
            normal_smooth: 2,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SizingStats {
    pub enabled: bool,
    pub density_min: f64,
    pub density_mean: f64,
    pub density_max: f64,
    /// Area share at the floor, at the ceiling.
    pub share_flat: f64,
    pub share_max: f64,
    pub thin_vertices: usize,
    /// Vertices whose curvature term alone reaches the ceiling.
    pub curv_vertices: usize,
    /// Cell count factor: sum(a d^2) / sum(a) (the spacing that meets a budget grows by its square root).
    pub cell_factor: f64,
}

/// Per-vertex density (see the module doc) on the working copy for the base spacing `s0`.
pub fn density(work: &TriMesh, bvh: &Bvh, snap: &[Snap], s0: f64, p: &SizingParams) -> (Vec<f64>, SizingStats) {
    let nv = work.n_verts();
    let mut st = SizingStats { enabled: p.enabled, ..Default::default() };
    if !p.enabled || nv == 0 {
        st.cell_factor = 1.0;
        return (vec![1.0; nv], st);
    }
    let n = vertex_normals(work);
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (a, b) in work.edges() {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    let th0 = p.curv_angle_deg.to_radians();
    // curvature at the quad's scale (the working copy's normals carry ~8 degrees of noise per edge on AI props, so a
    // 1-ring curvature saturates): smoothed normals, then the largest turn to any vertex within s0 / 2 (reached
    // through the mesh); over a quad edge the normal turns ~2x that
    let mut ns = n.clone();
    for _ in 0..p.normal_smooth {
        let old = ns.clone();
        for v in 0..nv {
            let mut a = old[v];
            for &u in &nb[v] {
                a = add(a, old[u as usize]);
            }
            if norm(a) > 0.0 {
                ns[v] = normalize(a);
            }
        }
    }
    let r = 0.5 * s0;
    let mut d = vec![p.flat_density; nv];
    let mut seen = vec![u32::MAX; nv];
    let mut stack: Vec<u32> = Vec::new();
    for v in 0..nv {
        let mut turn = 0.0f64;
        stack.clear();
        stack.push(v as u32);
        seen[v] = v as u32;
        while let Some(x) = stack.pop() {
            for &u in &nb[x as usize] {
                if seen[u as usize] == v as u32 || dist(work.positions[v], work.positions[u as usize]) > r {
                    continue;
                }
                seen[u as usize] = v as u32;
                turn = turn.max(dot(ns[v], ns[u as usize]).clamp(-1.0, 1.0).acos());
                stack.push(u);
            }
        }
        let dc = 2.0 * turn / th0;
        if dc >= p.max_density {
            st.curv_vertices += 1;
        }
        d[v] = d[v].max(dc);
        if !matches!(snap.get(v).copied().unwrap_or(Snap::None), Snap::None) {
            d[v] = d[v].max(p.feature_density);
        }
        // thinness: a ray inward from just inside the surface
        if p.thin_rel > 0.0 {
            let dir = scale(n[v], -1.0);
            let o = add(work.positions[v], scale(dir, 1e-4 * s0));
            if let Some(h) = bvh.first_hit(o, dir, 0.0, p.thin_rel * s0) {
                // only the other side of a thin part counts (its normal faces the other way)
                if dot(work.face_normal(h.prim as usize), n[v]) < -0.3 && h.t > 0.0 {
                    d[v] = d[v].max((p.thin_rel * s0 / h.t).sqrt());
                    st.thin_vertices += 1;
                }
            }
        }
        d[v] = d[v].clamp(p.min_density, p.max_density);
    }
    // spread by distance, not rings (the working copy is coarse on flat walls: 3 rings reached 120 mm there and lifted
    // every flat vertex to >= 1.2): the density falls by at most `spread_grad` per base spacing s0
    if p.spread_grad > 0.0 {
        for _ in 0..p.spread_rings.max(1) * 4 {
            let mut changed = false;
            for v in 0..nv {
                for &u in &nb[v] {
                    let c = d[u as usize] - p.spread_grad * dist(work.positions[v], work.positions[u as usize]) / s0;
                    if c > d[v] + 1e-12 {
                        d[v] = c;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    for _ in 0..p.smooth_iters {
        let old = d.clone();
        for v in 0..nv {
            if nb[v].is_empty() {
                continue;
            }
            let m: f64 = nb[v].iter().map(|&u| old[u as usize]).sum::<f64>() / nb[v].len() as f64;
            d[v] = 0.5 * (old[v] + m);
        }
    }
    let mut a = vec![0.0; nv];
    for f in 0..work.n_faces() {
        let ar = work.face_area(f) / 3.0;
        for &v in &work.triangles[f] {
            a[v as usize] += ar;
        }
    }
    let at: f64 = a.iter().sum::<f64>().max(1e-30);
    st.density_min = d.iter().cloned().fold(f64::INFINITY, f64::min);
    st.density_max = d.iter().cloned().fold(0.0, f64::max);
    st.density_mean = d.iter().zip(&a).map(|(x, w)| x * w).sum::<f64>() / at;
    st.share_flat = d.iter().zip(&a).filter(|(x, _)| **x <= p.flat_density + 1e-9).map(|(_, w)| w).sum::<f64>() / at;
    st.share_max = d.iter().zip(&a).filter(|(x, _)| **x >= p.max_density - 1e-9).map(|(_, w)| w).sum::<f64>() / at;
    st.cell_factor = d.iter().zip(&a).map(|(x, w)| x * x * w).sum::<f64>() / at;
    (d, st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_plane_is_coarse_and_a_crease_is_dense() {
        // an L-shaped fold: two 1 x 1 planes meeting at 90 degrees along x = 0
        let k = 21;
        let mut pos = Vec::new();
        for j in 0..k {
            for i in 0..k {
                let u = i as f64 / (k - 1) as f64 * 2.0 - 1.0;
                let w = j as f64 / (k - 1) as f64;
                pos.push(if u <= 0.0 { [u, 0.0, w] } else { [0.0, u, w] });
            }
        }
        let mut tris = Vec::new();
        for j in 0..k - 1 {
            for i in 0..k - 1 {
                let a = (j * k + i) as u32;
                tris.push([a, a + k as u32 + 1, a + 1]);
                tris.push([a, a + k as u32, a + k as u32 + 1]);
            }
        }
        let m = TriMesh::new(pos, tris);
        let bvh = Bvh::from_mesh(&m);
        let snap = vec![Snap::None; m.n_verts()];
        let p = SizingParams { enabled: true, thin_rel: 0.0, ..Default::default() };
        let (d, st) = density(&m, &bvh, &snap, 0.25, &p);
        let fold = 10; // column at u = 0
        let far = 0;
        assert!(d[fold] > 1.5, "crease density {}", d[fold]);
        assert!(d[far] < 0.8, "flat density {}", d[far]);
        assert!(st.cell_factor > 0.5 && st.cell_factor < 2.0, "{st:?}");
    }
}
