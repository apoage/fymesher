// SPDX-License-Identifier: GPL-3.0-or-later
//! Integer side counts for the patch layout by Bi-MDF (Heistermann, Warnett, Bommes 2023; solver in `bimdf.rs`).
//!
//! One node per patch side. Every arc is a bi-directed edge between the two sides it lies on (tail at both ends,
//! lower bound 1, quadratic deviation from length / spacing). Inside a patch, head-head edges carry the counts across:
//! - 4 sides: (0, 2) and (1, 3), so opposite sides are equal (a U x V grid);
//! - 3, 5, 6 sides: the midpoint pattern (one interior vertex of valence n): sigma_j joins sides j - 1 and j + 1 and
//!   side i = sigma_{i-1} + sigma_{i+1}; the patch is n sub-grids sigma_{i-1} x sigma_i.
//!
//! Arcs may get 0 (Bi-MDF's T-mesh collapse: the two nodes of the arc become one vertex) when `arc_lower` is 0;
//! every patch keeps at least one quad per direction (the inner edges' lower bound 1).
//! Nothing is shape-specific: the only inputs are arc lengths and the spacing.

use crate::bimdf::{solve_bimdf, BiEdge, BiMdfProblem, CostFn, BIMDF_INF};
use crate::layout::{Arcs, Patch};

#[derive(Clone, Debug, Default)]
pub struct Quant {
    /// Quad edges per arc.
    pub arc_n: Vec<usize>,
    /// Per patch: 4 sides -> [U, V]; n sides -> sigma_0..sigma_{n-1}.
    pub patch_n: Vec<Vec<usize>>,
    pub quads: usize,
    pub spacing: f64,
}

pub fn solve(patches: &[Patch], ar: &Arcs, spacing: f64, arc_lower: i64) -> Result<Quant, String> {
    let mut prob = BiMdfProblem::default();
    let mut side_node: Vec<Vec<usize>> = Vec::with_capacity(patches.len());
    for p in patches {
        side_node.push((0..p.sides.len()).map(|_| prob.add_node()).collect());
    }
    // arc incidences
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); ar.arcs.len()];
    for (pi, p) in patches.iter().enumerate() {
        for (si, s) in p.sides.iter().enumerate() {
            for &(a, _) in &s.arcs {
                inc[a].push(side_node[pi][si]);
            }
        }
    }
    let mut arc_edge = vec![usize::MAX; ar.arcs.len()];
    let mut max_t: f64 = 1.0;
    for (a, nodes) in inc.iter().enumerate() {
        if nodes.is_empty() {
            continue;
        }
        if nodes.len() != 2 {
            return Err(format!("arc {a} lies on {} patch sides (open border or broken layout)", nodes.len()));
        }
        let t = (ar.arcs[a].length / spacing).max(0.0);
        max_t = max_t.max(t);
        let w = 1.0 / t.max(0.5);
        arc_edge[a] = prob.add_edge(BiEdge { u: nodes[0], v: nodes[1], u_head: false, v_head: false, lower: arc_lower, upper: BIMDF_INF, cost: CostFn::QuadDeviation { target: if arc_lower > 0 { t.max(1.0) } else { t }, weight: w } });
    }
    let mut inner: Vec<Vec<usize>> = Vec::with_capacity(patches.len());
    for (pi, p) in patches.iter().enumerate() {
        let n = p.sides.len();
        let sn = &side_node[pi];
        let side_t = |i: usize| -> f64 { p.sides[i].arcs.iter().map(|&(a, _)| (ar.arcs[a].length / spacing).max(1.0)).sum() };
        let mut ids = Vec::new();
        if n == 4 {
            for (i, j) in [(0usize, 2usize), (1, 3)] {
                let g = 0.5 * (side_t(i) + side_t(j));
                ids.push(prob.add_edge(BiEdge { u: sn[i], v: sn[j], u_head: true, v_head: true, lower: 1, upper: BIMDF_INF, cost: CostFn::Zero { guess: g } }));
            }
        } else {
            for j in 0..n {
                let (a, b) = ((j + n - 1) % n, (j + 1) % n);
                let g = 0.25 * (side_t(a) + side_t(b));
                ids.push(prob.add_edge(BiEdge { u: sn[a], v: sn[b], u_head: true, v_head: true, lower: 1, upper: BIMDF_INF, cost: CostFn::Zero { guess: g.max(1.0) } }));
            }
        }
        inner.push(ids);
    }
    let max_dev = (max_t.ceil() as i64 + 8).clamp(12, 256);
    let x = solve_bimdf(&prob, max_dev)?;
    let arc_n: Vec<usize> = arc_edge.iter().map(|&e| if e == usize::MAX { 0 } else { x[e].max(0) as usize }).collect();
    let mut patch_n = Vec::with_capacity(patches.len());
    let mut quads = 0;
    for (pi, p) in patches.iter().enumerate() {
        let n = p.sides.len();
        let v: Vec<usize> = inner[pi].iter().map(|&e| x[e].max(0) as usize).collect();
        // check against the side sums
        let side_sum = |i: usize| -> usize { p.sides[i].arcs.iter().map(|&(a, _)| arc_n[a]).sum() };
        if n == 4 {
            if side_sum(0) != side_sum(2) || side_sum(1) != side_sum(3) || side_sum(0) != v[0] || side_sum(1) != v[1] {
                return Err(format!("patch {pi}: inconsistent counts"));
            }
            quads += v[0] * v[1];
        } else {
            for i in 0..n {
                if side_sum(i) != v[(i + n - 1) % n] + v[(i + 1) % n] {
                    return Err(format!("patch {pi}: midpoint pattern counts do not add up"));
                }
                quads += v[i] * v[(i + n - 1) % n];
            }
        }
        patch_n.push(v);
    }
    Ok(Quant { arc_n, patch_n, quads, spacing })
}

/// Quantise so that 2 x quads lands at or under `budget_tris` (as close as the layout allows): bisection on the
/// spacing. Returns the best solution and whether it fits.
pub fn solve_for_budget(patches: &[Patch], ar: &Arcs, spacing0: f64, budget_tris: usize, arc_lower: i64) -> Result<(Quant, bool), String> {
    let target = (budget_tris / 2).max(1);
    let mut best_fit: Option<Quant> = None;
    let mut smallest: Option<Quant> = None;
    let mut lo = spacing0 * 0.5; // finer (more quads)
    let mut hi = spacing0 * 1.0;
    // grow hi until it fits (or give up)
    for _ in 0..12 {
        let q = solve(patches, ar, hi, arc_lower)?;
        let fits = q.quads <= target;
        if smallest.as_ref().map(|s| q.quads < s.quads).unwrap_or(true) {
            smallest = Some(q.clone());
        }
        if fits {
            best_fit = Some(q);
            break;
        }
        lo = hi;
        hi *= 1.6;
    }
    let Some(mut bf) = best_fit else {
        return Ok((smallest.unwrap(), false));
    };
    // bisection between lo (too many or unknown) and hi (fits): finer spacing = more quads
    for _ in 0..10 {
        let mid = (lo * hi).sqrt();
        let q = solve(patches, ar, mid, arc_lower)?;
        if q.quads <= target {
            hi = mid;
            if q.quads > bf.quads {
                bf = q;
            }
        } else {
            lo = mid;
        }
        if (hi / lo) < 1.01 {
            break;
        }
    }
    Ok((bf, true))
}
