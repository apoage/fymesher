//! Stage C: Post-flow continuous position solve via sparse Cholesky (Paper §3.5, Equation 9).
//!
//! Implemented cleanly from Huang, Zhou, Niessner, Shewchuk, Guibas, "QuadriFlow: A Scalable and Robust Method for
//! Quadrangulation" (SGP 2018), §3.5 (Equation 9):
//! - `solve_positions_static_offsets`: minimizes `sum_{(u,v)} ||p_v - p_u - rho * O_u d*_uv||_2^2 + lambda * sum ||p_u - v_u||_2^2`
//!   over tangent-plane (2-DOF), crease/boundary-line (1-DOF), and corner-fixed (0-DOF) vertices on the subdivided
//!   triangle `FlowMesh` with fixed regularized integer offsets `d*`.
//! - `solve_positions_on_quads`: applies Eq. (9) on the extracted quad mesh with dynamic cardinal offsets at regular
//!   valence-4 vertices (and collision-free radial length-`scale` offsets around irregular poles), re-projecting onto
//!   the working surface with flip-reversion guards.
//!
//! Both solves assemble the strictly SPD normal equations directly in lower-triangular CSR form and factorize via
//! `faer::sparse::SparseColMat::sp_cholesky(faer::Side::Lower)` (reusing the same `faer` sparse Cholesky solver as
//! `crate::field`).

use super::extract::surface_normal;
use super::flow::FlowMesh;
use super::offsets::r90;
use super::poly::PolyMesh;
use super::posfield::{any_perp, compat_orientation, vertex_normals, Snap};
use crate::bvh::Bvh;
use crate::edges::Dsu;
use crate::math::*;
use crate::mesh::TriMesh;
use faer::sparse::{SparseColMat, Triplet};
use std::collections::HashMap;

/// Diagnostics for a Stage C position solve.
#[derive(Clone, Debug, Default)]
pub struct PosSolveStats {
    pub dofs: usize,
    pub nnz: usize,
    pub energy_before: f64,
    pub energy_after: f64,
    pub reverted_vertices: usize,
    pub fallback: bool,
    pub seconds: f64,
}

#[inline]
fn proj_t(n: V3, v: V3) -> V3 {
    sub(v, scale(n, dot(n, v)))
}

/// Local tangent parameterization of a vertex: 0 (fixed), 1 (line tangent), or 2 (orthonormal plane basis).
#[derive(Clone, Copy, Debug)]
enum VertexBasis {
    Fixed,
    Line(V3),
    Plane(V3, V3),
}

impl VertexBasis {
    #[inline]
    fn n_dofs(self) -> usize {
        match self {
            VertexBasis::Fixed => 0,
            VertexBasis::Line(_) => 1,
            VertexBasis::Plane(_, _) => 2,
        }
    }

    #[inline]
    fn col(self, k: usize) -> V3 {
        match (self, k) {
            (VertexBasis::Line(l), 0) => l,
            (VertexBasis::Plane(q, _), 0) => q,
            (VertexBasis::Plane(_, t), 1) => t,
            _ => [0.0; 3],
        }
    }
}

/// Build lower-triangular `SparseColMat` from accumulated `(row, col, val)` entries (`row >= col`), solve `H x = rhs`
/// via `faer` sparse Cholesky, and return `(solution, nnz)` or `None` if numerical factorization fails.
fn solve_spd_lower(n: usize, mut entries: Vec<(usize, usize, f64)>, rhs_vec: &[f64]) -> Option<(Vec<f64>, usize)> {
    if n == 0 {
        return Some((Vec::new(), 0));
    }
    // Sort and merge duplicate (row, col) entries deterministically.
    entries.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
    let mut trips: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(entries.len());
    let mut i = 0usize;
    while i < entries.len() {
        let (r, c, mut sum) = entries[i];
        i += 1;
        while i < entries.len() && entries[i].0 == r && entries[i].1 == c {
            sum += entries[i].2;
            i += 1;
        }
        if r == c || sum != 0.0 {
            trips.push(Triplet::new(r, c, sum));
        }
    }
    let nnz = trips.len();
    let kmat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &trips).ok()?;
    let llt = crate::spd::Llt::new(kmat.as_ref()).ok()?;
    let mut rhs = faer::Mat::<f64>::zeros(n, 1);
    for (idx, &val) in rhs_vec.iter().enumerate() {
        rhs[(idx, 0)] = val;
    }
    let mut sol = rhs;
    llt.solve_in_place(&mut sol);
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let v = sol[(idx, 0)];
        if !v.is_finite() {
            return None;
        }
        out.push(v);
    }
    Some((out, nnz))
}

/// Assemble and solve Paper Eq. (9) over a set of vertices `base_pos`, bases `bases`, weighted target edges
/// `(u, v, tau_uv, weight)`, and soft anchor `lambda` (optionally scaled per vertex by `vertex_anchor_mult`).
fn solve_eq9_system(
    base_pos: &[V3],
    bases: &[VertexBasis],
    edges: &[(u32, u32, V3, f64)],
    anchor_weight: f64,
    vertex_anchor_mult: Option<&[f64]>,
) -> Option<(Vec<V3>, usize, usize, f64, f64)> {
    let nv = base_pos.len();
    let mut dof_off = vec![0usize; nv];
    let mut n_dof = 0usize;
    for (v, &b) in bases.iter().enumerate() {
        dof_off[v] = n_dof;
        n_dof += b.n_dofs();
    }
    if n_dof == 0 {
        return Some((base_pos.to_vec(), 0, 0, 0.0, 0.0));
    }

    let lambda = anchor_weight.max(1e-9);
    let mut diag = vec![0.0f64; n_dof];
    for (v, &b) in bases.iter().enumerate() {
        let w_anc = lambda * vertex_anchor_mult.map_or(1.0, |m| m[v].max(1e-6));
        let off = dof_off[v];
        for a in 0..b.n_dofs() {
            diag[off + a] = w_anc;
        }
    }
    let mut rhs = vec![0.0f64; n_dof];
    // Lower-triangular off-diagonal + diagonal entries: (row >= col, val).
    let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(n_dof + edges.len() * 4);

    let mut e_before = 0.0f64;
    for &(u, v, tau, w) in edges {
        let (uu, vu) = (u as usize, v as usize);
        if uu == vu || !(w.is_finite() && w > 0.0) {
            continue;
        }
        // Residual: (v_v + B_v x_v) - (v_u + B_u x_u) - tau = B_v x_v - B_u x_u - r_uv
        // where r_uv = v_u - v_v + tau.
        let r_uv = add(sub(base_pos[uu], base_pos[vu]), tau);
        e_before += w * dot(r_uv, r_uv);

        let bu = bases[uu];
        let bv = bases[vu];
        let du = bu.n_dofs();
        let dv = bv.n_dofs();
        let ou = dof_off[uu];
        let ov = dof_off[vu];

        // Since each vertex basis has orthonormal columns: B_u^T B_u = I_{du}, B_v^T B_v = I_{dv}.
        for a in 0..du {
            diag[ou + a] += w;
            rhs[ou + a] -= w * dot(bu.col(a), r_uv);
        }
        for b in 0..dv {
            diag[ov + b] += w;
            rhs[ov + b] += w * dot(bv.col(b), r_uv);
        }
        // Cross block: -w * B_u^T B_v (stored in lower triangle: row >= col).
        if du > 0 && dv > 0 {
            for a in 0..du {
                let ca = bu.col(a);
                let ra = ou + a;
                for b in 0..dv {
                    let val = -w * dot(ca, bv.col(b));
                    if val.abs() > 1e-18 {
                        let rb = ov + b;
                        if ra >= rb {
                            entries.push((ra, rb, val));
                        } else {
                            entries.push((rb, ra, val));
                        }
                    }
                }
            }
        }
    }

    for (i, &d) in diag.iter().enumerate() {
        entries.push((i, i, d));
    }

    let (x, nnz) = solve_spd_lower(n_dof, entries, &rhs)?;
    let mut out_pos = Vec::with_capacity(nv);
    for (v, &b) in bases.iter().enumerate() {
        let off = dof_off[v];
        let p = match b {
            VertexBasis::Fixed => base_pos[v],
            VertexBasis::Line(l) => add(base_pos[v], scale(l, x[off])),
            VertexBasis::Plane(q, t) => add(base_pos[v], add(scale(q, x[off]), scale(t, x[off + 1]))),
        };
        out_pos.push(p);
    }

    let mut e_after = 0.0f64;
    for &(u, v, tau, w) in edges {
        let (uu, vu) = (u as usize, v as usize);
        if uu == vu || !(w.is_finite() && w > 0.0) {
            continue;
        }
        let res = sub(sub(out_pos[vu], out_pos[uu]), tau);
        e_after += w * dot(res, res);
    }
    Some((out_pos, n_dof, nnz, e_before, e_after))
}

/// Paper §3.5 Eq. (9) with fixed regularized integer offsets `fm.d` on the subdivided triangle `FlowMesh`.
///
/// Algebraically contracts all `d == [0, 0]` edges into quad-vertex clusters before sparse Cholesky factorization so
/// zero-offset clusters share exact continuous coordinates and the system scales with output quad vertices (~O(Q))
/// rather than the subdivided triangle mesh. Updates `fm.o` conservatively clamped against numerical blowup.
pub fn solve_positions_static_offsets(fm: &mut FlowMesh, _work_bvh: &Bvh, anchor_weight: f64) -> PosSolveStats {
    let t0 = std::time::Instant::now();
    let nv = fm.pos.len();
    let mut st = PosSolveStats::default();
    if nv == 0 || fm.edges.is_empty() {
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }

    // 1. Contract d == [0, 0] edges into connected clusters (exact zero-offset equivalence classes).
    let mut dsu = Dsu::new(nv);
    for (eid, &(u, v)) in fm.edges.iter().enumerate() {
        if fm.d[eid] == [0, 0] {
            dsu.union(u, v);
        }
    }
    let mut root_to_cid: HashMap<u32, u32> = HashMap::new();
    let mut cid = vec![0u32; nv];
    let mut nc = 0u32;
    for (v, slot) in cid.iter_mut().enumerate() {
        let r = dsu.find(v as u32);
        let c = *root_to_cid.entry(r).or_insert_with(|| {
            let id = nc;
            nc += 1;
            id
        });
        *slot = c;
    }
    let nc = nc as usize;

    // 2. Aggregate per-cluster positions, normals, orientations, snap/boundary tangent constraints, and anchor weights.
    let mut c_pos_acc = vec![([0.0; 3], 0.0f64, 0u8); nc];
    let mut c_size = vec![0.0f64; nc];
    let mut c_n = vec![[0.0; 3]; nc];
    let mut c_q = vec![([0.0; 3], 0.0f64); nc];
    let mut c_fixed = vec![false; nc];
    let mut c_lines: Vec<Vec<V3>> = vec![Vec::new(); nc];

    for v in 0..nv {
        let c = cid[v] as usize;
        c_size[c] += 1.0;
        let rk = match fm.snap[v] {
            Snap::Point => 2u8,
            Snap::Line(_) => 1u8,
            Snap::None => 0u8,
        };
        if rk > c_pos_acc[c].2 {
            c_pos_acc[c] = ([0.0; 3], 0.0, rk);
        }
        if rk == c_pos_acc[c].2 {
            c_pos_acc[c].0 = add(c_pos_acc[c].0, fm.pos[v]);
            c_pos_acc[c].1 += 1.0;
        }
        c_n[c] = add(c_n[c], fm.n[v]);
        if c_q[c].1 == 0.0 {
            c_q[c] = (fm.q[v], 1.0);
        } else {
            let cur_n = if norm(c_n[c]) > 1e-12 { normalize(c_n[c]) } else { fm.n[v] };
            let (qa, qb) = compat_orientation(c_q[c].0, cur_n, fm.q[v], fm.n[v]);
            c_q[c].0 = add(qa, qb);
            c_q[c].1 += 1.0;
        }
        match fm.snap[v] {
            Snap::Point => c_fixed[c] = true,
            Snap::Line(dir) if norm(dir) > 1e-12 => c_lines[c].push(normalize(dir)),
            _ => {}
        }
    }

    // Track original open-boundary edge tangents per cluster so open boundaries remain on their curve.
    for (eid, &(u, v)) in fm.edges.iter().enumerate() {
        if fm.orig_boundary[eid] {
            let dir = normalize(sub(fm.pos[v as usize], fm.pos[u as usize]));
            if norm(dir) > 1e-12 {
                c_lines[cid[u as usize] as usize].push(dir);
                c_lines[cid[v as usize] as usize].push(dir);
            }
        }
    }

    let mut c_pos = Vec::with_capacity(nc);
    let mut bases = Vec::with_capacity(nc);
    let corner_cos = 45f64.to_radians().cos();
    for c in 0..nc {
        let p = if c_pos_acc[c].1 > 0.0 { scale(c_pos_acc[c].0, 1.0 / c_pos_acc[c].1) } else { [0.0; 3] };
        c_pos.push(p);
        let nv_unit = if norm(c_n[c]) > 1e-12 { normalize(c_n[c]) } else { [0.0, 0.0, 1.0] };
        let base = if c_fixed[c] {
            VertexBasis::Fixed
        } else if !c_lines[c].is_empty() {
            let ref_d = c_lines[c][0];
            let mut sum_d = ref_d;
            let mut sharp_corner = false;
            for &d in c_lines[c].iter().skip(1) {
                let dp = dot(ref_d, d);
                if dp.abs() < corner_cos {
                    sharp_corner = true;
                    break;
                }
                sum_d = add(sum_d, scale(d, if dp >= 0.0 { 1.0 } else { -1.0 }));
            }
            if sharp_corner {
                VertexBasis::Fixed
            } else {
                let l = proj_t(nv_unit, sum_d);
                if norm(l) > 1e-12 { VertexBasis::Line(normalize(l)) } else { VertexBasis::Fixed }
            }
        } else {
            let q0 = proj_t(nv_unit, c_q[c].0);
            let q = if norm(q0) > 1e-12 { normalize(q0) } else { any_perp(nv_unit) };
            let t = normalize(cross(nv_unit, q));
            VertexBasis::Plane(q, t)
        };
        bases.push(base);
    }

    // 3. Assemble cluster-level non-zero target edges tau_uv (Paper §3.5 Eq. 9).
    let mut eq_edges: Vec<(u32, u32, V3, f64)> = Vec::new();
    for (eid, &(u, v)) in fm.edges.iter().enumerate() {
        let d = fm.d[eid];
        if d == [0, 0] {
            continue;
        }
        let (cu, cv) = (cid[u as usize], cid[v as usize]);
        if cu == cv {
            continue;
        }
        let (uu, vu) = (u as usize, v as usize);
        let su = fm.s_at(uu);
        let sv = fm.s_at(vu);
        let tu = cross(fm.n[uu], fm.q[uu]);
        let tv = cross(fm.n[vu], fm.q[vu]);
        let tau_u = add(scale(fm.q[uu], d[0] as f64 * su), scale(tu, d[1] as f64 * su));
        let d_in_v = r90(d, fm.edge_rot[eid]);
        let tau_v = add(scale(fm.q[vu], d_in_v[0] as f64 * sv), scale(tv, d_in_v[1] as f64 * sv));
        let tau = scale(add(tau_u, tau_v), 0.5);
        eq_edges.push((cu, cv, tau, 1.0));
    }

    match solve_eq9_system(&c_pos, &bases, &eq_edges, anchor_weight, Some(&c_size)) {
        Some((sol, dofs, nnz, e_before, e_after)) => {
            st.dofs = dofs;
            st.nnz = nnz;
            st.energy_before = e_before;
            st.energy_after = e_after;
            for v in 0..nv {
                let c = cid[v] as usize;
                let s = fm.s_at(v);
                let disp = sub(sol[c], c_pos[c]);
                let dl = norm(disp);
                let cap = 2.0 * s;
                if dl.is_finite() && dl > cap && cap > 0.0 {
                    fm.o[v] = add(c_pos[c], scale(disp, cap / dl));
                } else if dl.is_finite() {
                    fm.o[v] = sol[c];
                }
            }
        }
        None => {
            st.fallback = true;
        }
    }

    st.seconds = t0.elapsed().as_secs_f64();
    st
}

/// Snap a tangent-plane vector to the nearest cardinal direction `{(+-1, 0), (0, +-1)}` in `(q, t)`.
#[inline]
fn nearest_cardinal(v: V3, q: V3, t: V3) -> u8 {
    let a = dot(v, q);
    let b = dot(v, t);
    if a.abs() >= b.abs() {
        if a >= 0.0 { 0 } else { 2 }
    } else if b >= 0.0 {
        1
    } else {
        3
    }
}

#[inline]
fn cardinal_vec(q: V3, t: V3, dir: u8) -> V3 {
    match dir & 3 {
        0 => q,
        1 => t,
        2 => scale(q, -1.0),
        _ => scale(t, -1.0),
    }
}

/// Paper §3.5 Eq. (9) dynamic-offset tangent-plane least-squares position optimization on an extracted quad mesh.
///
/// Regular valence-4 interior vertices align incident edges dynamically to their nearest collision-free cardinal
/// cross-field direction at length `scale`; irregular vertices use smooth radial length-`scale` targets so valence-3/5
/// fans never collapse onto one axis. Vertices are projected onto `work_bvh` after each round, with flip reversion.
#[allow(clippy::too_many_arguments)]
pub fn solve_positions_on_quads(
    pm: &mut PolyMesh,
    vq: &[V3],
    flags: &[u8],
    work_bvh: &Bvh,
    edge_len: f64,
    anchor_weight: f64,
    rounds: usize,
) -> PosSolveStats {
    let t0 = std::time::Instant::now();
    let nv = pm.positions.len();
    let mut st = PosSolveStats::default();
    if nv == 0 || pm.faces.is_empty() || rounds == 0 || !(edge_len.is_finite() && edge_len > 0.0) {
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }

    let ef = pm.edge_faces();
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut bnd_nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut mesh_edges: Vec<(u32, u32)> = Vec::with_capacity(ef.len());
    for (&(a, b), fs) in &ef {
        mesh_edges.push((a, b));
        nb[a as usize].push(b);
        nb[b as usize].push(a);
        if fs.len() == 1 {
            bnd_nb[a as usize].push(b);
            bnd_nb[b as usize].push(a);
        }
    }

    for round in 0..rounds {
        let tm = pm.triangulate();
        let vn = vertex_normals(&tm);
        let old_pos = pm.positions.clone();
        let old_fn: Vec<V3> = (0..pm.faces.len()).map(|f| normalize(pm.face_normal_raw(f))).collect();

        // Build per-vertex tangent bases and local frames (q, t).
        let mut bases = Vec::with_capacity(nv);
        let mut frames: Vec<(V3, V3)> = Vec::with_capacity(nv);
        for v in 0..nv {
            let n = if v < vn.len() && norm(vn[v]) > 1e-12 { vn[v] } else { [0.0, 0.0, 1.0] };
            let q_src = vq.get(v).copied().unwrap_or_else(|| any_perp(n));
            let qp = proj_t(n, q_src);
            let q = if norm(qp) > 1e-12 { normalize(qp) } else { any_perp(n) };
            let t = normalize(cross(n, q));
            frames.push((q, t));

            let fl = flags.get(v).copied().unwrap_or(0);
            let b = if fl >= 2 || nb[v].is_empty() {
                VertexBasis::Fixed
            } else if !bnd_nb[v].is_empty() {
                if bnd_nb[v].len() == 2 {
                    let d0 = normalize(sub(old_pos[bnd_nb[v][0] as usize], old_pos[v]));
                    let d1 = normalize(sub(old_pos[bnd_nb[v][1] as usize], old_pos[v]));
                    if dot(d0, d1) > -(45f64.to_radians().cos()) {
                        // Sharp boundary turn: fix corner.
                        VertexBasis::Fixed
                    } else {
                        let l = proj_t(n, sub(d0, d1));
                        if norm(l) > 1e-12 { VertexBasis::Line(normalize(l)) } else { VertexBasis::Fixed }
                    }
                } else {
                    VertexBasis::Fixed
                }
            } else if fl == 1 {
                VertexBasis::Line(q)
            } else {
                VertexBasis::Plane(q, t)
            };
            bases.push(b);
        }

        // Check for each regular valence-4 interior vertex whether its 4 neighbors map to 4 distinct cardinal axes.
        let mut card_ok = vec![false; nv];
        for v in 0..nv {
            if nb[v].len() != 4 || !bnd_nb[v].is_empty() {
                continue;
            }
            let (q, t) = frames[v];
            let mut mask = 0u8;
            for &u in &nb[v] {
                let d = sub(old_pos[u as usize], old_pos[v]);
                let c = nearest_cardinal(d, q, t);
                mask |= 1u8 << c;
            }
            card_ok[v] = mask == 0b1111;
        }

        // Assemble dynamic edge targets tau_uv.
        let mut eq_edges: Vec<(u32, u32, V3, f64)> = Vec::with_capacity(mesh_edges.len());
        for &(u, v) in &mesh_edges {
            let (uu, vu) = (u as usize, v as usize);
            let duv = sub(old_pos[vu], old_pos[uu]);
            let nu = if uu < vn.len() { vn[uu] } else { [0.0, 0.0, 1.0] };
            let nv_n = if vu < vn.len() { vn[vu] } else { [0.0, 0.0, 1.0] };

            let tau_u = if card_ok[uu] {
                let (qu, tu) = frames[uu];
                scale(cardinal_vec(qu, tu, nearest_cardinal(duv, qu, tu)), edge_len)
            } else {
                let p = proj_t(nu, duv);
                if norm(p) > 1e-12 * norm(duv) { scale(normalize(p), edge_len) } else { [0.0; 3] }
            };
            let dvu = scale(duv, -1.0);
            let tau_v = if card_ok[vu] {
                let (qv, tv) = frames[vu];
                scale(cardinal_vec(qv, tv, nearest_cardinal(dvu, qv, tv)), -edge_len)
            } else {
                let p = proj_t(nv_n, dvu);
                if norm(p) > 1e-12 * norm(dvu) { scale(normalize(p), -edge_len) } else { [0.0; 3] }
            };
            eq_edges.push((u, v, scale(add(tau_u, tau_v), 0.5), 1.0));
        }

        let Some((sol, dofs, nnz, eb, ea)) = solve_eq9_system(&old_pos, &bases, &eq_edges, anchor_weight.max(0.05), None) else {
            st.fallback = true;
            break;
        };
        st.dofs = dofs;
        st.nnz = nnz;
        if round == 0 {
            st.energy_before = eb;
        }
        st.energy_after = ea;

        // Damped step + projection back onto working surface.
        for v in 0..nv {
            if matches!(bases[v], VertexBasis::Fixed) {
                continue;
            }
            let d = sub(sol[v], old_pos[v]);
            let dl = norm(d);
            let cap = 0.5 * edge_len;
            let step = if dl > cap && cap > 0.0 { scale(d, cap / dl) } else { d };
            let cand = add(old_pos[v], scale(step, 0.65));
            pm.positions[v] = work_bvh.closest(cand).map(|h| h.point).unwrap_or(cand);
        }

        // Revert any face whose normal turned > 60 deg or became degenerate/reflex.
        for _ in 0..6 {
            let mut any = false;
            for f in 0..pm.faces.len() {
                let nr = pm.face_normal_raw(f);
                let corners: Vec<V3> = pm.faces[f].iter().map(|&v| pm.positions[v as usize]).collect();
                let bad_normal = degenerate_area(norm(nr), &corners, 1e-14) || dot(normalize(nr), old_fn[f]) < 0.5;
                let bad_quad = if !bad_normal && pm.faces[f].len() == 4 {
                    let fv = &pm.faces[f];
                    let q_now = super::extract::quad_quality(
                        [
                            pm.positions[fv[0] as usize],
                            pm.positions[fv[1] as usize],
                            pm.positions[fv[2] as usize],
                            pm.positions[fv[3] as usize],
                        ],
                        75.0,
                    );
                    let q_old = super::extract::quad_quality(
                        [
                            old_pos[fv[0] as usize],
                            old_pos[fv[1] as usize],
                            old_pos[fv[2] as usize],
                            old_pos[fv[3] as usize],
                        ],
                        75.0,
                    );
                    q_now <= 0.0 && q_old > 0.0
                } else {
                    false
                };
                if bad_normal || bad_quad {
                    for &v in &pm.faces[f] {
                        if pm.positions[v as usize] != old_pos[v as usize] {
                            pm.positions[v as usize] = old_pos[v as usize];
                            st.reverted_vertices += 1;
                            any = true;
                        }
                    }
                }
            }
            if !any {
                break;
            }
        }
    }

    st.seconds = t0.elapsed().as_secs_f64();
    st
}

/// Minimum corner Scaled Jacobian of a 3D quad (Knupp 2001): `min_i dot(cross(u_next, u_prev), n_q)` where
/// `n_q = normalize(cross(p2 - p0, p3 - p1))`. Returns values in `[-1, 1]`; `<= 0` indicates a reflex, collapsed,
/// or inverted corner.
pub fn quad_scaled_jacobian(p: [V3; 4]) -> f64 {
    let nq_raw = cross(sub(p[2], p[0]), sub(p[3], p[1]));
    let nq_len = norm(nq_raw);
    if !(nq_len.is_finite() && !degenerate_area(nq_len, &p, 1e-18)) {
        return -1.0;
    }
    let nq = scale(nq_raw, 1.0 / nq_len);
    let mut min_sj = 1.0f64;
    for i in 0..4 {
        let en = sub(p[(i + 1) % 4], p[i]);
        let ep = sub(p[(i + 3) % 4], p[i]);
        let ln = norm(en);
        let lp = norm(ep);
        if !(ln.is_finite() && lp.is_finite() && ln > 1e-18 * lp && lp > 1e-18 * ln) {
            return -1.0;
        }
        let s = dot(cross(scale(en, 1.0 / ln), scale(ep, 1.0 / lp)), nq);
        if s < min_sj {
            min_sj = s;
        }
    }
    min_sj.clamp(-1.0, 1.0)
}

/// Local surface-constrained Scaled-Jacobian untangler for quad meshes (Knupp 2001).
///
/// Only visits vertices incident to quads with `quad_scaled_jacobian <= 0.15` (plus their 1-ring quad neighbors when
/// negative-SJ quads persist), improving the worst incident corner Scaled Jacobian while keeping vertices on `ref_bvh`
/// and preserving outward face orientation against `ref_mesh`. Returns the number of accepted vertex moves.
pub fn untangle_negative_sj(pm: &mut PolyMesh, ref_bvh: &Bvh, ref_mesh: &TriMesh, max_iters: usize) -> usize {
    let nv = pm.positions.len();
    if nv == 0 || pm.faces.is_empty() || max_iters == 0 {
        return 0;
    }

    let ef = pm.edge_faces();
    let mut is_bnd = vec![false; nv];
    for (&(a, b), fs) in &ef {
        if fs.len() != 2 {
            is_bnd[a as usize] = true;
            is_bnd[b as usize] = true;
        }
    }
    let vf = pm.vertex_faces();

    let eval_star = |pos: &[V3], faces: &[Vec<u32>], inc: &[u32], v_idx: u32, cand: V3| -> Option<(f64, f64)> {
        let mut min_sj = 1.0f64;
        let mut sum_sj = 0.0f64;
        let mut n_q = 0usize;
        for &fi in inc {
            let f = &faces[fi as usize];
            if f.len() == 4 {
                let pts = [0, 1, 2, 3].map(|k| if f[k] == v_idx { cand } else { pos[f[k] as usize] });
                let nq_raw = cross(sub(pts[2], pts[0]), sub(pts[3], pts[1]));
                let nq_len = norm(nq_raw);
                if degenerate_area(nq_len, &pts, 1e-18) {
                    return None;
                }
                let cen = scale(add(add(pts[0], pts[1]), add(pts[2], pts[3])), 0.25);
                let (_, sn) = surface_normal(ref_mesh, ref_bvh, cen);
                let nq = scale(nq_raw, 1.0 / nq_len);
                // Reject moves that flip a quad upside-down against the reference surface.
                if dot(nq, sn) < 0.05 {
                    return None;
                }
                let sj = quad_scaled_jacobian(pts);
                if sj < min_sj {
                    min_sj = sj;
                }
                sum_sj += sj;
                n_q += 1;
            } else if f.len() == 3 {
                let pts = [0, 1, 2].map(|k| if f[k] == v_idx { cand } else { pos[f[k] as usize] });
                let nr = tri_normal_raw(pts[0], pts[1], pts[2]);
                let nl = norm(nr);
                if nl < 1e-18 {
                    return None;
                }
                let cen = scale(add(add(pts[0], pts[1]), pts[2]), 1.0 / 3.0);
                let (_, sn) = surface_normal(ref_mesh, ref_bvh, cen);
                if dot(scale(nr, 1.0 / nl), sn) < 0.05 {
                    return None;
                }
            }
        }
        if n_q == 0 {
            None
        } else {
            Some((min_sj, sum_sj / n_q as f64))
        }
    };

    let mut total_moves = 0usize;
    let mut polish_left = 2usize;

    for iter in 0..max_iters {
        let mut bad_neg = 0usize;
        let mut active = vec![false; nv];
        for f in &pm.faces {
            if f.len() != 4 {
                continue;
            }
            let pts = [
                pm.positions[f[0] as usize],
                pm.positions[f[1] as usize],
                pm.positions[f[2] as usize],
                pm.positions[f[3] as usize],
            ];
            let sj = quad_scaled_jacobian(pts);
            if sj <= 0.0 {
                bad_neg += 1;
            }
            if sj <= 0.15 {
                for &v in f {
                    active[v as usize] = true;
                }
            }
        }
        if bad_neg == 0 {
            if polish_left == 0 {
                break;
            }
            polish_left -= 1;
        }

        // Expand active set by 1 ring on odd iterations when negative-SJ quads remain so neighbors make room.
        if bad_neg > 0 && iter % 2 == 1 {
            let mut ring = active.clone();
            for (v, &act) in active.iter().enumerate() {
                if !act {
                    continue;
                }
                for &fi in &vf[v] {
                    for &u in &pm.faces[fi as usize] {
                        ring[u as usize] = true;
                    }
                }
            }
            active = ring;
        }

        let mut iter_moves = 0usize;
        for v in 0..nv {
            if !active[v] || is_bnd[v] || vf[v].is_empty() {
                continue;
            }
            let v_u32 = v as u32;
            let old_p = pm.positions[v];

            // Compute current min & mean Scaled Jacobian over incident quads (without rejecting already-flipped).
            let mut old_min = 1.0f64;
            let mut old_sum = 0.0f64;
            let mut n_q = 0usize;
            let mut c_edge = [0.0; 3];
            let mut n_edge = 0.0f64;
            let mut c_para = [0.0; 3];
            let mut c_bad = [0.0; 3];
            let mut w_bad = 0.0f64;
            let mut edge_len_sum = 0.0f64;

            for &fi in &vf[v] {
                let f = &pm.faces[fi as usize];
                if f.len() != 4 {
                    continue;
                }
                let pts = [
                    pm.positions[f[0] as usize],
                    pm.positions[f[1] as usize],
                    pm.positions[f[2] as usize],
                    pm.positions[f[3] as usize],
                ];
                let sj = quad_scaled_jacobian(pts);
                if sj < old_min {
                    old_min = sj;
                }
                old_sum += sj;
                n_q += 1;

                if let Some(pos_k) = f.iter().position(|&x| x == v_u32) {
                    let p_next = pm.positions[f[(pos_k + 1) % 4] as usize];
                    let p_opp = pm.positions[f[(pos_k + 2) % 4] as usize];
                    let p_prev = pm.positions[f[(pos_k + 3) % 4] as usize];
                    c_edge = add(c_edge, add(p_next, p_prev));
                    n_edge += 2.0;
                    edge_len_sum += dist(old_p, p_next) + dist(old_p, p_prev);
                    let para = sub(add(p_next, p_prev), p_opp);
                    c_para = add(c_para, para);
                    let w = if sj <= 0.05 { 4.0 } else { 1.0 };
                    c_bad = add(c_bad, scale(mid(para, mid(p_next, p_prev)), w));
                    w_bad += w;
                }
            }
            if n_q == 0 || old_min >= 0.2 {
                continue;
            }
            let old_mean = old_sum / n_q as f64;
            let mean_el = (edge_len_sum / n_edge.max(1.0)).max(f64::MIN_POSITIVE);
            let t_edge = scale(c_edge, 1.0 / n_edge.max(1.0));
            let t_para = scale(c_para, 1.0 / n_q as f64);
            let t_bad = scale(c_bad, 1.0 / w_bad.max(1.0));

            let mut targets = vec![t_edge, t_para, t_bad];
            if old_min <= 0.05 {
                let (_, sn) = surface_normal(ref_mesh, ref_bvh, old_p);
                let u_ax = any_perp(sn);
                let v_ax = normalize(cross(sn, u_ax));
                let r = 0.35 * mean_el;
                for (a, b) in [
                    (1.0, 0.0),
                    (-1.0, 0.0),
                    (0.0, 1.0),
                    (0.0, -1.0),
                    (0.707, 0.707),
                    (-0.707, 0.707),
                    (0.707, -0.707),
                    (-0.707, -0.707),
                ] {
                    let off = add(scale(u_ax, a * r), scale(v_ax, b * r));
                    targets.push(add(t_edge, off));
                    targets.push(add(old_p, off));
                }
            }

            let mut best: Option<(f64, f64, V3)> = None;
            for tgt in &targets {
                for frac in [1.0, 0.7, 0.4, 0.2] {
                    let raw = lerp(old_p, *tgt, frac);
                    let proj = ref_bvh.closest(raw).map(|h| h.point).unwrap_or(raw);
                    if let Some((nm, nmean)) = eval_star(&pm.positions, &pm.faces, &vf[v], v_u32, proj) {
                        let improves = nm > old_min + 1e-5
                            || (old_min > 0.0 && nm >= old_min - 1e-6 && nmean > old_mean + 1e-4);
                        if improves {
                            let better = match best {
                                None => true,
                                Some((bm, bmean, _)) => {
                                    nm > bm + 1e-5 || ((nm - bm).abs() <= 1e-5 && nmean > bmean + 1e-5)
                                }
                            };
                            if better {
                                best = Some((nm, nmean, proj));
                            }
                        }
                    }
                    // On sharp creases where projection snaps across the corner, allow a tiny damped blend (<= 0.12*el).
                    if old_min <= 0.0 && best.as_ref().is_none_or(|b| b.0 <= 0.0) {
                        let blend = lerp(proj, raw, 0.5);
                        if dist(blend, proj) <= 0.12 * mean_el {
                            if let Some((nm, nmean)) = eval_star(&pm.positions, &pm.faces, &vf[v], v_u32, blend) {
                                if nm > old_min + 1e-4 && best.as_ref().is_none_or(|b| nm > b.0 + 1e-4) {
                                    best = Some((nm, nmean, blend));
                                }
                            }
                        }
                    }
                }
            }

            if let Some((_, _, np)) = best {
                pm.positions[v] = np;
                iter_moves += 1;
                total_moves += 1;
            }
        }
        if iter_moves == 0 {
            break;
        }
    }

    total_moves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::TriMesh;
    use crate::primitives::grid;
    use crate::quad::posfield::{PosField, Snap};

    #[test]
    fn fixed_eq9_solve_reconstructs_exact_planar_lattice_positions() {
        // Planar grid where interior vertices are perturbed off the exact integer lattice;
        // fixed Eq. 9 with exact integer offsets d* must pull them back and sharply drop energy.
        let mut m = grid(4); // 4x4 cells => 5x5 = 25 vertices
        let side = 5usize;
        assert_eq!(m.n_verts(), side * side);
        for (i, p) in m.positions.iter_mut().enumerate() {
            let x = (i % side) as f64;
            let y = (i / side) as f64;
            let on_bnd = x == 0.0 || x == (side - 1) as f64 || y == 0.0 || y == (side - 1) as f64;
            *p = if on_bnd {
                [x, y, 0.0]
            } else {
                [x + 0.22 * ((i * 7) % 3) as f64 - 0.15, y - 0.18 * ((i * 5) % 3) as f64 + 0.12, 0.0]
            };
        }
        let n = vec![[0.0, 0.0, 1.0]; m.n_verts()];
        let q = vec![[1.0, 0.0, 0.0]; m.n_verts()];
        let o = m.positions.clone();
        let pf = PosField { n, q, o, scale: 1.0, rel: Vec::new(), levels: 1, seconds: 0.0 };
        let snap = vec![Snap::None; m.n_verts()];
        let mut fm = FlowMesh::from_posfield(&m, &pf, &snap);
        for (eid, &(a, b)) in fm.edges.iter().enumerate() {
            let ax = (a as usize % side) as i64;
            let ay = (a as usize / side) as i64;
            let bx = (b as usize % side) as i64;
            let by = (b as usize / side) as i64;
            fm.d[eid] = [bx - ax, by - ay];
        }
        let bvh = Bvh::from_mesh(&m);
        let st = solve_positions_static_offsets(&mut fm, &bvh, 1e-4);
        assert!(!st.fallback, "{st:?}");
        assert!(st.energy_after < 0.01 * st.energy_before, "energy must drop sharply: {st:?}");
        for (i, &oi) in fm.o.iter().enumerate().take(m.n_verts()) {
            let ex = (i % side) as f64;
            let ey = (i / side) as f64;
            let err = dist(oi, [ex, ey, 0.0]);
            assert!(err < 1e-2, "vert {i} err {err} pos {oi:?}");
        }
    }

    #[test]
    fn dynamic_eq9_solve_regularizes_perturbed_quad_grid() {
        let k = 6u32;
        let mut pos = Vec::new();
        for j in 0..=k {
            for i in 0..=k {
                let on_bnd = i == 0 || i == k || j == 0 || j == k;
                let (dx, dy) = if on_bnd { (0.0, 0.0) } else { (0.25 * if (i + j).is_multiple_of(2) { 1.0 } else { -1.0 }, -0.2) };
                pos.push([i as f64 + dx, j as f64 + dy, 0.0]);
            }
        }
        let id = |i: u32, j: u32| j * (k + 1) + i;
        let mut faces = Vec::new();
        for j in 0..k {
            for i in 0..k {
                faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let mut pm = PolyMesh { positions: pos, faces };
        let plane = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [k as f64, 0.0, 0.0], [k as f64, k as f64, 0.0], [0.0, k as f64, 0.0]],
            vec![[0, 1, 2], [0, 2, 3]],
        );
        let bvh = Bvh::from_mesh(&plane);
        let vq = vec![[1.0, 0.0, 0.0]; pm.positions.len()];
        let flags = vec![0u8; pm.positions.len()];

        let st = solve_positions_on_quads(&mut pm, &vq, &flags, &bvh, 1.0, 0.01, 3);
        assert!(!st.fallback, "{st:?}");
        assert!(st.energy_after < 0.25 * st.energy_before, "{st:?}");
        assert_eq!(crate::quad::poly::defects(&pm), 0);
    }

    #[test]
    fn untangle_negative_sj_fixes_reflex_quad_to_positive() {
        // 2x2 planar quad patch with center vertex dragged into a reflex (SJ < 0) corner.
        let pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.15, 0.12, 0.0], // tangled interior center -> makes upper-right quad strongly reflex!
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
        ];
        // Make vertex 4 actually reflex in quad [4, 5, 8, 7] by pushing it across diagonal (1, 3):
        let mut pos2 = pos;
        pos2[4] = [-0.2, -0.2, 0.0];
        let faces = vec![
            vec![0, 1, 4, 3],
            vec![1, 2, 5, 4],
            vec![3, 4, 7, 6],
            vec![4, 5, 8, 7],
        ];
        let mut pm = PolyMesh { positions: pos2, faces };
        let neg_before = pm
            .faces
            .iter()
            .filter(|f| {
                quad_scaled_jacobian([
                    pm.positions[f[0] as usize],
                    pm.positions[f[1] as usize],
                    pm.positions[f[2] as usize],
                    pm.positions[f[3] as usize],
                ]) <= 0.0
            })
            .count();
        assert!(neg_before >= 1, "test setup must start with negative SJ");
        let plane = TriMesh::new(
            vec![[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [3.0, 3.0, 0.0], [-1.0, 3.0, 0.0]],
            vec![[0, 1, 2], [0, 2, 3]],
        );
        let bvh = Bvh::from_mesh(&plane);
        let moves = untangle_negative_sj(&mut pm, &bvh, &plane, 8);
        assert!(moves >= 1);
        for f in &pm.faces {
            let sj = quad_scaled_jacobian([
                pm.positions[f[0] as usize],
                pm.positions[f[1] as usize],
                pm.positions[f[2] as usize],
                pm.positions[f[3] as usize],
            ]);
            assert!(sj > 0.5, "expected untangled quad SJ > 0.5, got {sj}");
        }
    }
}
