//! S7 (part 2): refit to the HIGH, fixed connectivity (Hoppe, DeRose, Duchamp, McDonald, Stuetzle, "Mesh
//! Optimization", SIGGRAPH 1993, PAPERS #21): alternate (1) projecting area samples of the HIGH onto the low mesh
//! (closest point, normal-aware: a sample only pairs with a face whose normal agrees, so the two sides of a thin sheet
//! never pull through each other) and (2) a sparse linear least-squares solve for the vertex positions (distance term +
//! a spring term whose weight halves every round). Sparse (CSR + Jacobi-preconditioned CG), no vertex cap. Faces that
//! would turn over keep their old vertices. Written for fymesher from the paper.

use super::poly::PolyMesh;
use crate::bvh::Bvh;
use crate::math::*;
use crate::mesh::TriMesh;
use serde::Serialize;
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RefitParams {
    pub samples: usize,
    pub rounds: usize,
    /// Spring weight relative to the samples per vertex (halved per round).
    pub spring: f64,
    pub spring_decay: f64,
    /// Minimum cos between a sample's normal and the face it pairs with.
    pub normal_min: f64,
    /// Samples farther than this x the mean edge length from the low mesh are ignored.
    pub max_dist_rel: f64,
    pub seed: u64,
    /// Per-round displacement cap: a vertex moves at most this x its mean incident edge length (0 = no cap; M3 had
    /// none: the shotgun muzzle overshot by 9 mm).
    pub max_move_rel: f64,
    /// Crease lock (V-FYMESHER-M3 M3): LOD edges whose faces fold by more than `crease_deg` are pulled onto the
    /// reference crease lines (samples along the working copy's feature edges), `crease_weight` x the data weight
    /// per vertex. 0 = off.
    pub crease_deg: f64,
    pub crease_weight: f64,
    /// A crease sample pairs with a LOD crease edge within this x the mean edge length whose direction agrees.
    pub crease_max_dist_rel: f64,
}
impl Default for RefitParams {
    fn default() -> Self {
        RefitParams {
            samples: 300_000,
            rounds: 6,
            spring: 0.02,
            spring_decay: 0.5,
            normal_min: 0.2,
            max_dist_rel: 1.5,
            seed: 7,
            max_move_rel: 0.5,
            crease_deg: 35.0,
            crease_weight: 0.0,
            crease_max_dist_rel: 0.75,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RefitStats {
    pub samples: usize,
    pub rounds: usize,
    pub rms_before: f64,
    pub rms_after: f64,
    pub used_last: usize,
    pub reverted_vertices: usize,
    pub clamped_moves: usize,
    pub crease_edges_last: usize,
    pub crease_samples_used_last: usize,
    pub seconds: f64,
}

/// Area-uniform samples of a mesh with their face normals (deterministic xorshift).
pub fn sample_surface(m: &TriMesh, n: usize, seed: u64) -> Vec<(V3, V3)> {
    let nf = m.n_faces();
    let mut cdf = Vec::with_capacity(nf);
    let mut acc = 0.0;
    for f in 0..nf {
        acc += m.face_area(f);
        cdf.push(acc);
    }
    let mut s = seed.max(1);
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n);
    if acc <= 0.0 {
        return out;
    }
    for _ in 0..n {
        let r = rnd() * acc;
        let f = cdf.partition_point(|&c| c < r).min(nf - 1);
        let (a, b, c) = m.tri(f);
        let (mut u, mut v) = (rnd(), rnd());
        if u + v > 1.0 {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        let p = add(a, add(scale(sub(b, a), u), scale(sub(c, a), v)));
        out.push((p, m.face_normal(f)));
    }
    out
}

fn barycentric(p: V3, a: V3, b: V3, c: V3) -> [f64; 3] {
    let (v0, v1, v2) = (sub(b, a), sub(c, a), sub(p, a));
    let (d00, d01, d11, d20, d21) = (dot(v0, v0), dot(v0, v1), dot(v1, v1), dot(v2, v0), dot(v2, v1));
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-300 {
        return [1.0 / 3.0; 3];
    }
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    [1.0 - v - w, v, w]
}

/// CG on a symmetric positive definite CSR matrix (rows as sorted (col, val)), Jacobi preconditioner.
fn cg(rows: &[Vec<(u32, f64)>], b: &[f64], x: &mut [f64], iters: usize, tol: f64) {
    let n = b.len();
    let mul = |v: &[f64], out: &mut [f64]| {
        for i in 0..n {
            out[i] = rows[i].iter().map(|&(j, a)| a * v[j as usize]).sum();
        }
    };
    let diag: Vec<f64> = (0..n).map(|i| rows[i].iter().find(|x| x.0 as usize == i).map(|x| x.1).unwrap_or(1.0).max(1e-30)).collect();
    let mut r = vec![0.0; n];
    mul(x, &mut r);
    for i in 0..n {
        r[i] = b[i] - r[i];
    }
    let mut z: Vec<f64> = (0..n).map(|i| r[i] / diag[i]).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let b2: f64 = b.iter().map(|v| v * v).sum::<f64>().max(1e-300);
    let mut ap = vec![0.0; n];
    for _ in 0..iters {
        if r.iter().map(|v| v * v).sum::<f64>() <= tol * tol * b2 {
            break;
        }
        mul(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap <= 0.0 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        for i in 0..n {
            z[i] = r[i] / diag[i];
        }
        let rz2: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz2 / rz.max(1e-300);
        rz = rz2;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
}

/// Refit the polygon mesh's vertices to the samples of the HIGH. Connectivity is fixed (quads are refitted through their
/// triangulation).
pub fn refit(pm: &mut PolyMesh, samples: &[(V3, V3)], p: &RefitParams) -> RefitStats {
    refit_creases(pm, samples, &[], p)
}

/// Points (with unit tangents) every `step` along feature edges, for the crease lock.
pub fn crease_samples(m: &TriMesh, edges: &[(u32, u32)], step: f64) -> Vec<(V3, V3)> {
    let mut out = Vec::new();
    for &(a, b) in edges {
        let (pa, pb) = (m.positions[a as usize], m.positions[b as usize]);
        let l = dist(pa, pb);
        if l <= 0.0 {
            continue;
        }
        let t = scale(sub(pb, pa), 1.0 / l);
        let k = ((l / step.max(1e-12)).ceil() as usize).max(1);
        for i in 0..k {
            out.push((lerp(pa, pb, (i as f64 + 0.5) / k as f64), t));
        }
    }
    out
}

/// Edges of a polygon mesh whose two faces fold by more than `deg` degrees.
pub fn crease_edges(pm: &PolyMesh, deg: f64) -> Vec<(u32, u32)> {
    let c = deg.to_radians().cos();
    let nrm: Vec<V3> = (0..pm.faces.len()).map(|f| normalize(pm.face_normal_raw(f))).collect();
    pm.edge_faces().into_iter().filter(|(_, fs)| fs.len() == 2 && dot(nrm[fs[0].0 as usize], nrm[fs[1].0 as usize]) < c).map(|(e, _)| e).collect()
}

/// `refit` with the crease lock (`creases`: samples along the reference's crease lines with tangents) and the
/// displacement cap.
pub fn refit_creases(pm: &mut PolyMesh, samples: &[(V3, V3)], creases: &[(V3, V3)], p: &RefitParams) -> RefitStats {
    let t0 = std::time::Instant::now();
    let mut st = RefitStats { samples: samples.len(), ..Default::default() };
    let nv = pm.positions.len();
    if nv == 0 || samples.is_empty() {
        return st;
    }
    let edges: Vec<(u32, u32)> = pm.edge_faces().keys().copied().collect();
    let mut kappa = p.spring;
    let rms_of = |pm: &PolyMesh| -> f64 {
        let tm = pm.triangulate();
        let bvh = Bvh::from_mesh(&tm);
        let mut s = 0.0;
        let step = (samples.len() / 50_000).max(1);
        let mut n = 0;
        // FYM-P2: the queries run in parallel; the sum stays serial in sample order (bit-identical)
        let hits: Vec<Option<f64>> = samples.par_iter().step_by(step).map(|(x, _)| bvh.closest(*x).map(|h| h.dist2)).collect();
        for d2 in hits.into_iter().flatten() {
            s += d2;
            n += 1;
        }
        (s / n.max(1) as f64).sqrt()
    };
    st.rms_before = rms_of(pm);
    for round in 0..p.rounds {
        let (tm, _) = pm.triangulate_with_map();
        let bvh = Bvh::from_mesh(&tm);
        let mel = tm.mean_edge_length();
        let fnorm: Vec<V3> = (0..tm.n_faces()).map(|f| tm.face_normal(f)).collect();
        let mut rows: Vec<BTreeMap<u32, f64>> = vec![BTreeMap::new(); nv];
        let mut rhs = vec![[0.0f64; 3]; nv];
        let mut used = 0usize;
        // FYM-P2: closest-point queries in parallel, accumulation below stays serial in sample order (bit-identical)
        let hits: Vec<Option<crate::bvh::Hit>> = samples.par_iter().map(|(x, _)| bvh.closest(*x)).collect();
        for ((x, nx), h) in samples.iter().zip(hits) {
            // closest face whose normal agrees (the nearest first; fall back to none)
            let Some(h) = h else { continue };
            if h.dist2.sqrt() > p.max_dist_rel * mel {
                continue;
            }
            if dot(fnorm[h.prim as usize], *nx) < p.normal_min {
                continue;
            }
            let t = tm.triangles[h.prim as usize];
            let bc = barycentric(h.point, tm.positions[t[0] as usize], tm.positions[t[1] as usize], tm.positions[t[2] as usize]);
            for i in 0..3 {
                for j in 0..3 {
                    *rows[t[i] as usize].entry(t[j]).or_default() += bc[i] * bc[j];
                }
                for k in 0..3 {
                    rhs[t[i] as usize][k] += bc[i] * x[k];
                }
            }
            used += 1;
        }
        st.used_last = used;
        // crease lock: pull LOD crease edges onto the reference crease lines
        if p.crease_weight > 0.0 && !creases.is_empty() {
            let ce = crease_edges(pm, p.crease_deg);
            st.crease_edges_last = ce.len();
            if !ce.is_empty() {
                let segs: Vec<(V3, V3)> = ce.iter().map(|&(a, b)| (pm.positions[a as usize], pm.positions[b as usize])).collect();
                let sb = Bvh::from_segments(&segs);
                let mut pairs: Vec<(u32, u32, f64, V3)> = Vec::new();
                for (x, t) in creases {
                    let Some(h) = sb.closest(*x) else { continue };
                    if h.dist2.sqrt() > p.crease_max_dist_rel * mel {
                        continue;
                    }
                    let (a, b) = ce[h.prim as usize];
                    let (pa, pb) = (pm.positions[a as usize], pm.positions[b as usize]);
                    let l2 = dist2(pa, pb);
                    if l2 <= 0.0 || dot(normalize(sub(pb, pa)), *t).abs() < 0.7 {
                        continue;
                    }
                    let u = (dot(sub(h.point, pa), sub(pb, pa)) / l2).clamp(0.0, 1.0);
                    pairs.push((a, b, u, *x));
                }
                st.crease_samples_used_last = pairs.len();
                let mut cv: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
                for &(a, b) in &ce {
                    cv.insert(a);
                    cv.insert(b);
                }
                let per_vertex_data = used as f64 / nv as f64;
                let per_vertex_crease = pairs.len() as f64 / cv.len().max(1) as f64;
                let wc = p.crease_weight * per_vertex_data / per_vertex_crease.max(1.0);
                for &(a, b, u, x) in &pairs {
                    let bc = [(a, 1.0 - u), (b, u)];
                    for &(i, bi) in &bc {
                        for &(j, bj) in &bc {
                            *rows[i as usize].entry(j).or_default() += wc * bi * bj;
                        }
                        for k in 0..3 {
                            rhs[i as usize][k] += wc * bi * x[k];
                        }
                    }
                }
            }
        }
        let w = kappa * used as f64 / edges.len().max(1) as f64;
        for &(a, b) in &edges {
            for (i, j) in [(a, b), (b, a)] {
                *rows[i as usize].entry(i).or_default() += w;
                *rows[i as usize].entry(j).or_default() -= w;
            }
        }
        // small anchor to the current position keeps vertices without samples in place
        let mu = 1e-3 * (used as f64 / nv as f64).max(1.0);
        for v in 0..nv {
            *rows[v].entry(v as u32).or_default() += mu;
            for k in 0..3 {
                rhs[v][k] += mu * pm.positions[v][k];
            }
        }
        let rows: Vec<Vec<(u32, f64)>> = rows.into_iter().map(|r| r.into_iter().collect()).collect();
        let old = pm.positions.clone();
        let mut newp = old.clone();
        for k in 0..3 {
            let b: Vec<f64> = rhs.iter().map(|r| r[k]).collect();
            let mut x: Vec<f64> = old.iter().map(|p| p[k]).collect();
            cg(&rows, &b, &mut x, 500, 1e-10);
            for v in 0..nv {
                newp[v][k] = x[v];
            }
        }
        // displacement cap per round (a fraction of the vertex's mean incident edge length)
        if p.max_move_rel > 0.0 {
            let mut el = vec![(0.0f64, 0u32); nv];
            for &(a, b) in &edges {
                let l = dist(old[a as usize], old[b as usize]);
                el[a as usize].0 += l;
                el[a as usize].1 += 1;
                el[b as usize].0 += l;
                el[b as usize].1 += 1;
            }
            for v in 0..nv {
                let cap = p.max_move_rel * el[v].0 / el[v].1.max(1) as f64;
                let d = sub(newp[v], old[v]);
                let dl = norm(d);
                if el[v].1 > 0 && dl > cap {
                    newp[v] = add(old[v], scale(d, cap / dl));
                    st.clamped_moves += 1;
                }
            }
        }
        // revert vertices of faces that turn over
        pm.positions = newp;
        let mut reverted = 0;
        for _ in 0..5 {
            let mut bad = vec![false; nv];
            let mut any = false;
            let (tn, _) = pm.triangulate_with_map();
            let old_tm = TriMesh::new(old.clone(), tn.triangles.clone());
            for f in 0..tn.n_faces() {
                if dot(tn.face_normal(f), old_tm.face_normal(f)) < 0.2 {
                    for &v in &tn.triangles[f] {
                        if !bad[v as usize] && pm.positions[v as usize] != old[v as usize] {
                            bad[v as usize] = true;
                            any = true;
                        }
                    }
                }
            }
            if !any {
                break;
            }
            for v in 0..nv {
                if bad[v] {
                    pm.positions[v] = old[v];
                    reverted += 1;
                }
            }
        }
        st.reverted_vertices += reverted;
        kappa *= p.spring_decay;
        st.rounds = round + 1;
    }
    st.rms_after = rms_of(pm);
    st.seconds = t0.elapsed().as_secs_f64();
    st
}
