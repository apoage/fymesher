// SPDX-License-Identifier: GPL-3.0-or-later
//! Route-B LOD driver: every LOD is quantised by route B directly at its own budget (no chained ring-collapse
//! reduction from a finer LOD), then the core's cleanup / refit runs as for route A. A per-LOD guard compares the
//! result with route A's LOD (dense two-way distance to the HIGH) and keeps route A's where route B is worse, and says
//! so in the report (`LodChoice`).

use crate::{RouteB, RouteBParams, RunStats};
use fymesher_core::mesh::TriMesh;
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::quad::{quad_remesh_work, QuadParams, QuadReport, RouteA};
use serde::Serialize;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Dist {
    pub hausdorff: f64,
    /// (mean HIGH -> LOD + mean LOD -> HIGH) / 2
    pub mean: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LodChoice {
    pub lod: usize,
    pub budget: usize,
    /// "route-b" | "route-a-fallback"
    pub chosen: String,
    pub reason: String,
    pub route_b_ok: bool,
    pub route_b: Option<Dist>,
    pub route_a: Option<Dist>,
    pub route_b_tris: usize,
    pub route_b_quads: usize,
    pub runs: Vec<RunStats>,
}

fn measure(high: &TriMesh, l: &PolyMesh, n: usize) -> Dist {
    let d = fymesher_core::metrics::dense_distance(high, &l.triangulate(), n);
    Dist { hausdorff: d.hausdorff, mean: 0.5 * (d.ref_to_cand.mean + d.cand_to_ref.mean) }
}

/// Per-LOD route B with the guard. Returns the LODs, a merged report (per-LOD entries of the chosen route), the LOD0
/// working copy and the choices.
pub fn remesh_lods(high: &TriMesh, budgets: &[usize], p: &QuadParams, rb: &RouteBParams) -> fymesher_core::Result<(Vec<PolyMesh>, QuadReport, TriMesh, Vec<LodChoice>)> {
    let (l, r, w, c, _) = remesh_lods_raw(high, budgets, p, rb)?;
    Ok((l, r, w, c))
}

/// Route B's own LOD per budget (before the guard's choice), with its core LOD report.
pub type RawLods = Vec<Option<(PolyMesh, fymesher_core::quad::LodReport)>>;

/// Chosen LODs, merged report, LOD0 working copy, per-LOD choices, route B's own LODs.
pub type LodsRaw = (Vec<PolyMesh>, QuadReport, TriMesh, Vec<LodChoice>, RawLods);

/// As `remesh_lods`, also returning route B's own LODs (so one run gives the guarded and the raw arm).
pub fn remesh_lods_raw(high: &TriMesh, budgets: &[usize], p: &QuadParams, rb: &RouteBParams) -> fymesher_core::Result<LodsRaw> {
    let mut raw: RawLods = Vec::new();
    let guard = rb.guard == "route-a";
    // route A's chain (the reference the guard compares with, and the fallback)
    let a_chain = if guard { Some(quad_remesh_work(high, None, budgets, p, &RouteA)?) } else { None };
    let mut a_order: Vec<usize> = a_chain.as_ref().map(|(_, r, _)| r.chain_order.clone()).unwrap_or_default();
    let mut pb = p.clone();
    pb.scale_ladder = vec![1.0];
    let mut lods = Vec::new();
    let mut choices = Vec::new();
    let mut merged: Option<QuadReport> = None;
    let mut work0: Option<TriMesh> = None;
    for (k, &b) in budgets.iter().enumerate() {
        let be = RouteB::with_params(rb.clone());
        let res = quad_remesh_work(high, None, &[b], &pb, &be);
        let runs = be.log.lock().unwrap().clone();
        let ok = res.is_ok() && !runs.is_empty() && runs.iter().all(|r| r.ok);
        let mut ch = LodChoice { lod: k, budget: b, route_b_ok: ok, runs, ..Default::default() };
        let (lb, mut rep_b, wb) = match res {
            Ok(x) => (Some(x.0), Some(x.1), Some(x.2)),
            Err(e) => {
                ch.reason = format!("route B error: {e}");
                (None, None, None)
            }
        };
        if work0.is_none() {
            work0 = wb.clone();
        }
        let lb = lb.and_then(|v| v.into_iter().next());
        raw.push(match (&lb, &rep_b) {
            (Some(l), Some(r)) if ok => r.lods.first().map(|lr| {
                let mut lr = lr.clone();
                lr.lod = k;
                (l.clone(), lr)
            }),
            _ => None,
        });
        if let Some(l) = &lb {
            ch.route_b_tris = l.tri_count();
            ch.route_b_quads = l.n_quads();
        }
        let take_b = match (&lb, &a_chain) {
            (Some(l), Some((la, _, _))) => {
                let db = measure(high, l, rb.guard_samples);
                let da = measure(high, &la[k], rb.guard_samples);
                let t = 1.0 + rb.guard_tol;
                let better = ok && db.hausdorff <= da.hausdorff * t && db.mean <= da.mean * t;
                if !ok {
                    ch.reason = "route B layout failed (route-A extraction inside)".into();
                } else if !better {
                    ch.reason = format!("guard: route B Hausdorff {:.5} / mean {:.6} vs route A {:.5} / {:.6}", db.hausdorff, db.mean, da.hausdorff, da.mean);
                }
                ch.route_b = Some(db);
                ch.route_a = Some(da);
                better
            }
            (Some(_), None) => ok,
            (None, _) => false,
        };
        if take_b {
            ch.chosen = "route-b".into();
            let l = lb.unwrap();
            let mut r = rep_b.take().unwrap();
            if let Some(lr) = r.lods.first_mut() {
                lr.lod = k;
            }
            if merged.is_none() {
                merged = Some(r.clone());
            } else if let Some(m) = merged.as_mut() {
                m.lods.extend(r.lods);
            }
            lods.push(l);
        } else {
            ch.chosen = "route-a-fallback".into();
            let (la, ra, wa) = match &a_chain {
                Some(x) => x.clone(),
                None => quad_remesh_work(high, None, budgets, p, &RouteA)?,
            };
            if a_order.is_empty() {
                a_order = ra.chain_order.clone();
            }
            if work0.is_none() {
                work0 = Some(wa);
            }
            if merged.is_none() {
                let mut r = ra.clone();
                r.lods = vec![ra.lods[k].clone()];
                merged = Some(r);
            } else if let Some(m) = merged.as_mut() {
                m.lods.push(ra.lods[k].clone());
            }
            lods.push(la[k].clone());
        }
        choices.push(ch);
    }
    let mut rep = merged.unwrap_or_default();
    // FYM-Q5 / FYM-Q7bv (GLM-LE1-2): preserve route A's chain_order whenever the route-A guard or fallback chain ran reordered
    rep.chain_order = a_order;
    rep.mark_budget_misses();
    let n_b = choices.iter().filter(|c| c.chosen == "route-b").count();
    rep.backend = format!("route-b-quadwild-bimdf-qex (per-LOD; {n_b}/{} LODs route B, guard {})", budgets.len(), rb.guard);
    Ok((lods, rep, work0.unwrap_or_default(), choices, raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q7bv_le1_2_quadwild_report_preserves_route_a_chain_order_on_ascending_budgets() {
        let m = fymesher_core::primitives::icosphere(1.0, 3);
        let mut qp = QuadParams::default();
        qp.refit.samples = 5_000;
        let rbp = RouteBParams::default();
        let (_, rep_asc, _, _, _) = remesh_lods_raw(&m, &[120, 300], &qp, &rbp).unwrap();
        assert_eq!(rep_asc.chain_order, vec![1, 0], "ascending budgets with route-A guard must retain chain_order [1, 0]");
        let (_, rep_desc, _, _, _) = remesh_lods_raw(&m, &[300, 120], &qp, &rbp).unwrap();
        assert!(rep_desc.chain_order.is_empty(), "non-increasing budgets must keep chain_order empty");
    }
}
