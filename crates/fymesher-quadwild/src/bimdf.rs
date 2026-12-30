// SPDX-License-Identifier: GPL-3.0-or-later
//! Bi-MDF (Min-Deviation-Flow in Bi-directed Graphs) T-Mesh quantisation.
//!
//! Ported from:
//! - Martin Heistermann, Jethro Warnett, David Bommes, "Min-Deviation-Flow in Bi-directed Graphs
//!   for T-Mesh Quantization", ACM Trans. Graph. 42(4) (SIGGRAPH 2023):
//!   - `cgg-bern/quadwild-bimdf` (`e722c7e961982cf61db7c10812329dd0fc7d60df`, GPL-3.0-or-later):
//!     `libs/quadretopology/quadretopology/qr_flow.cpp` (chart flow-network construction,
//!     regularity & emergency edges, subside quadratic deviation costs, validation).
//!   - `cgg-bern/libsatsuma` (`4e96979ecb11bbfe8d9c05e8f8be1ecb992ca5fd`, MIT):
//!     `BiMDF_to_BiMCF.cc`, `BiMCF_to_MCF.cc`, `BiMDFDoubleCover.cc`, `BiMDFGuess.cc`
//!     (even-RHS parity guess, piecewise convex expansion, double-cover reduction to MCF).

use crate::mcf::{McfGraph, INF_CAP};

use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const BIMDF_INF: i64 = 1_000_000;
const COST_SCALE: f64 = 1_048_576.0; // 1 << 20 (matches libsatsuma BiMCF_to_MCF.cc:16)

/// Convex per-edge cost function (`libsatsuma/Problems/CostFunction.hh`).
#[derive(Clone, Copy, Debug)]
pub enum CostFn {
    Zero { guess: f64 },
    QuadDeviation { target: f64, weight: f64 },
    AbsDeviation { target: f64, weight: f64 },
}

impl CostFn {
    pub fn eval(self, x: i64) -> f64 {
        let xf = x as f64;
        match self {
            CostFn::Zero { .. } => 0.0,
            CostFn::QuadDeviation { target, weight } => {
                let d = xf - target;
                weight * d * d
            }
            CostFn::AbsDeviation { target, weight } => weight * (xf - target).abs(),
        }
    }

    pub fn initial_target(self) -> f64 {
        match self {
            CostFn::Zero { guess } => guess,
            CostFn::QuadDeviation { target, .. } | CostFn::AbsDeviation { target, .. } => target,
        }
    }
}

/// One bi-directed edge of a Bi-MDF instance (`libsatsuma/Problems/BiMDF.hh`).
/// Incidence sign at `u` is `+1` if `u_head` else `-1`; same for `v`.
/// Conservation at every node `w`: `sum_{e incident to w} sign(e, w) * x[e] == 0`.
#[derive(Clone, Copy, Debug)]
pub struct BiEdge {
    pub u: usize,
    pub v: usize,
    pub u_head: bool,
    pub v_head: bool,
    pub lower: i64,
    pub upper: i64,
    pub cost: CostFn,
}

#[derive(Clone, Debug, Default)]
pub struct BiMdfProblem {
    pub n_nodes: usize,
    pub edges: Vec<BiEdge>,
}

impl BiMdfProblem {
    pub fn add_node(&mut self) -> usize {
        let id = self.n_nodes;
        self.n_nodes += 1;
        id
    }

    pub fn add_edge(&mut self, e: BiEdge) -> usize {
        let id = self.edges.len();
        self.edges.push(e);
        id
    }

    pub fn cost(&self, x: &[i64]) -> f64 {
        self.edges.iter().enumerate().map(|(i, e)| e.cost.eval(x[i])).sum()
    }

    /// Node imbalance `sum sign(e, w) * x[e]` (must be 0 for a feasible solution).
    pub fn imbalances(&self, x: &[i64]) -> Vec<i64> {
        let mut imb = vec![0i64; self.n_nodes];
        for (i, e) in self.edges.iter().enumerate() {
            let f = x[i];
            imb[e.u] += if e.u_head { f } else { -f };
            imb[e.v] += if e.v_head { f } else { -f };
        }
        imb
    }

    pub fn is_valid(&self, x: &[i64]) -> bool {
        if x.len() != self.edges.len() {
            return false;
        }
        for (i, e) in self.edges.iter().enumerate() {
            if x[i] < e.lower || x[i] > e.upper {
                return false;
            }
        }
        self.imbalances(x).iter().all(|&d| d == 0)
    }
}

/// Produce an initial integer guess whose node imbalances are all EVEN (`libsatsuma/Solvers/BiMDFGuess.cc`).
/// Every non-self-loop edge changes the parity of BOTH endpoints by 1 when incremented/decremented by 1,
/// so fixing odd-imbalance nodes reduces to pairing them via minimum-cost edge paths (T-join heuristic).
fn guess_for_even_rhs(prob: &BiMdfProblem) -> Vec<i64> {
    let mut g: Vec<i64> = prob
        .edges
        .iter()
        .map(|e| (e.cost.initial_target().round() as i64).clamp(e.lower, e.upper))
        .collect();

    // Build undirected adjacency of edges whose flow can change by +1 or -1 (u != v)
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); prob.n_nodes];
    for (ei, e) in prob.edges.iter().enumerate() {
        if e.u != e.v {
            adj[e.u].push((e.v, ei));
            adj[e.v].push((e.u, ei));
        }
    }

    // Marginal cost to shift edge `ei` by +1 or -1 (cheaper legal direction)
    let edge_parity_step = |ei: usize, cur: &[i64]| -> Option<(f64, i64)> {
        let e = prob.edges[ei];
        let x = cur[ei];
        let c0 = e.cost.eval(x);
        let mut best: Option<(f64, i64)> = None;
        if x < e.upper {
            let dc = (e.cost.eval(x + 1) - c0).max(0.0);
            best = Some((dc, 1));
        }
        if x > e.lower {
            let dc = (e.cost.eval(x - 1) - c0).max(0.0);
            if best.is_none() || dc < best.unwrap().0 {
                best = Some((dc, -1));
            }
        }
        best
    };

    #[derive(Clone, Copy)]
    struct DState {
        d: f64,
        u: usize,
    }
    impl PartialEq for DState {
        fn eq(&self, o: &Self) -> bool {
            self.u == o.u && self.d.to_bits() == o.d.to_bits()
        }
    }
    impl Eq for DState {}
    impl Ord for DState {
        fn cmp(&self, o: &Self) -> Ordering {
            o.d.partial_cmp(&self.d).unwrap_or(Ordering::Equal).then_with(|| o.u.cmp(&self.u))
        }
    }
    impl PartialOrd for DState {
        fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
            Some(self.cmp(o))
        }
    }

    loop {
        let imb = prob.imbalances(&g);
        let odd: Vec<usize> = (0..prob.n_nodes).filter(|&u| (imb[u] & 1) != 0).collect();
        if odd.is_empty() {
            break;
        }
        // Find shortest path from first odd node to any other odd node
        let s = odd[0];
        let mut is_odd = vec![false; prob.n_nodes];
        for &u in &odd {
            is_odd[u] = true;
        }
        let mut dist = vec![f64::INFINITY; prob.n_nodes];
        let mut prev_u = vec![usize::MAX; prob.n_nodes];
        let mut prev_e = vec![usize::MAX; prob.n_nodes];
        let mut prev_dir = vec![0i64; prob.n_nodes];
        let mut heap = BinaryHeap::new();
        dist[s] = 0.0;
        heap.push(DState { d: 0.0, u: s });
        let mut target = None;
        while let Some(DState { d, u }) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            if u != s && is_odd[u] {
                target = Some(u);
                break;
            }
            for &(v, ei) in &adj[u] {
                if let Some((w, dir)) = edge_parity_step(ei, &g) {
                    let nd = d + w + 1e-6;
                    if nd < dist[v] {
                        dist[v] = nd;
                        prev_u[v] = u;
                        prev_e[v] = ei;
                        prev_dir[v] = dir;
                        heap.push(DState { d: nd, u: v });
                    }
                }
            }
        }
        let Some(t) = target else {
            // Unreachable odd node (isolated component parity): impossible for valid graph; bail cleanly
            break;
        };
        let mut cur = t;
        while cur != s {
            let ei = prev_e[cur];
            g[ei] += prev_dir[cur];
            cur = prev_u[cur];
        }
    }
    g
}

/// Bi-MCF intermediate edge (`libsatsuma/Problems/BiMCF.hh`).
#[derive(Clone, Copy, Debug)]
struct BiMcfEdge {
    u: usize,
    v: usize,
    u_head: bool,
    v_head: bool,
    upper: i64,
    cost: f64,
    mdf_edge: usize,
    forward: bool,
}

/// Solve a Bi-MDF instance using the double-cover MCF reduction (`libsatsuma/Solvers/BiMDFDoubleCover.cc`,
/// `Reductions/BiMDF_to_BiMCF.cc`, `Reductions/BiMCF_to_MCF.cc`) followed by 1-step local parity refinement.
pub fn solve_bimdf(prob: &BiMdfProblem, max_dev: i64) -> Result<Vec<i64>, String> {
    for (ei, e) in prob.edges.iter().enumerate() {
        if e.u >= prob.n_nodes || e.v >= prob.n_nodes {
            return Err(format!("Bi-MDF edge {ei} references a node outside 0..{}", prob.n_nodes));
        }
        if e.lower > e.upper {
            return Err(format!("Bi-MDF edge {ei} has lower bound {} above upper bound {}", e.lower, e.upper));
        }
    }
    let guess = guess_for_even_rhs(prob);
    let imb = prob.imbalances(&guess);
    // Demand in BiMCF: need sum sign(e, u) * delta_x[e] == -imb[u]
    // Notice libsatsuma sets demand[u] += u_head ? -guess : +guess == -imb[u]
    let demand: Vec<i64> = imb.iter().map(|&d| -d).collect();
    if demand.iter().any(|&d| (d & 1) != 0) {
        return Err("Bi-MDF even-RHS parity guess left odd demand".into());
    }

    // Step 1: BiMDF -> BiMCF (even=true, cap=2 per convex piecewise step; BiMDF_to_BiMCF.cc)
    let mut bimcf_edges: Vec<BiMcfEdge> = Vec::with_capacity(prob.edges.len() * 8);
    let cap_step = 2i64;
    for (ei, e) in prob.edges.iter().enumerate() {
        let g = guess[ei];
        let g_cost = e.cost.eval(g);

        // Forward arcs (increasing x)
        let mut last_cost = g_cost;
        let mut dev = 0i64;
        let mut i = cap_step;
        while i <= max_dev {
            let remain = e.upper - g - (i - cap_step);
            let remcap = cap_step.min(remain);
            if remcap <= 0 {
                break;
            }
            dev = i - cap_step + remcap;
            let ecost = e.cost.eval(g + dev);
            let arc_cost = (ecost - last_cost) / remcap as f64;
            last_cost = ecost;
            bimcf_edges.push(BiMcfEdge {
                u: e.u,
                v: e.v,
                u_head: e.u_head,
                v_head: e.v_head,
                upper: remcap,
                cost: arc_cost,
                mdf_edge: ei,
                forward: true,
            });
            i += cap_step;
        }
        // Uncapacitated tail forward arc
        let rem_fwd = if e.upper >= BIMDF_INF { INF_CAP } else { (e.upper - g - dev).max(0) };
        if rem_fwd > 0 {
            let dx = 10i64.min(rem_fwd).max(1);
            let tail_cost = ((e.cost.eval(g + dev + dx) - e.cost.eval(g + dev)) / dx as f64).max(0.0);
            bimcf_edges.push(BiMcfEdge {
                u: e.u,
                v: e.v,
                u_head: e.u_head,
                v_head: e.v_head,
                upper: rem_fwd,
                cost: tail_cost,
                mdf_edge: ei,
                forward: true,
            });
        }

        // Backward arcs (decreasing x -> flip head/tail!)
        let mut last_cost = g_cost;
        let mut dev = 0i64;
        let mut i = cap_step;
        while i <= max_dev {
            let remain = g - e.lower - (i - cap_step);
            let remcap = cap_step.min(remain);
            if remcap <= 0 {
                break;
            }
            dev = i - cap_step + remcap;
            let ecost = e.cost.eval(g - dev);
            let arc_cost = (ecost - last_cost) / remcap as f64;
            last_cost = ecost;
            bimcf_edges.push(BiMcfEdge {
                u: e.u,
                v: e.v,
                u_head: !e.u_head,
                v_head: !e.v_head,
                upper: remcap,
                cost: arc_cost,
                mdf_edge: ei,
                forward: false,
            });
            i += cap_step;
        }
        let rem_bwd = (g - e.lower - dev).max(0);
        if rem_bwd > 0 {
            let tail_cost = (e.cost.eval(g - dev - rem_bwd) - e.cost.eval(g - dev)) / rem_bwd as f64;
            bimcf_edges.push(BiMcfEdge {
                u: e.u,
                v: e.v,
                u_head: !e.u_head,
                v_head: !e.v_head,
                upper: rem_bwd,
                cost: tail_cost,
                mdf_edge: ei,
                forward: false,
            });
        }
    }

    // Step 2: BiMCF -> MCF double-cover reduction (HalfSymmetric, BiMCF_to_MCF.cc)
    // Node u splits into u+ = 2*u, u- = 2*u + 1; supply[u+] = -demand[u]/2, supply[u-] = +demand[u]/2.
    let mut mcf = McfGraph::new(prob.n_nodes * 2);
    for (u, &dem) in demand.iter().enumerate() {
        let half = dem / 2;
        mcf.set_supply(2 * u, -half);
        mcf.set_supply(2 * u + 1, half);
    }

    let mut orig_bimcf: Vec<usize> = Vec::with_capacity(bimcf_edges.len() * 2);
    for (bi, be) in bimcf_edges.iter().enumerate() {
        let (u_plus, u_minus) = (2 * be.u, 2 * be.u + 1);
        let (v_plus, v_minus) = (2 * be.v, 2 * be.v + 1);
        let src0 = if be.u_head { u_minus } else { u_plus };
        let dst0 = if be.v_head { v_plus } else { v_minus };
        let src1 = if be.v_head { v_minus } else { v_plus };
        let dst1 = if be.u_head { u_plus } else { u_minus };
        let scost = (be.cost * COST_SCALE).round() as i64;
        if be.u == be.v {
            // Self-loop: single arc from u_plus -> u_minus (tail-tail) or u_minus -> u_plus (head-head).
            // Each unit of flow changes net balance at u by 2 -> matches halved supply directly!
            let up = if be.upper >= INF_CAP / 2 { INF_CAP } else { be.upper };
            if up > 0 {
                mcf.add_arc(src0, dst0, up, scost);
                orig_bimcf.push(bi);
            }
        } else {
            let mut up = be.upper;
            if up < INF_CAP / 2 && (up & 1) != 0 {
                up -= 1;
            }
            let (up0, up1) = if up >= INF_CAP / 2 { (INF_CAP, INF_CAP) } else { (up / 2, up / 2) };
            if up0 > 0 {
                mcf.add_arc(src0, dst0, up0, scost);
                orig_bimcf.push(bi);
            }
            if up1 > 0 {
                mcf.add_arc(src1, dst1, up1, scost);
                orig_bimcf.push(bi);
            }
        }
    }

    let mcf_sol = mcf.solve()?;

    // Translate MCF -> BiMCF -> BiMDF
    let mut x = guess;
    for (aid, &f) in mcf_sol.flow.iter().enumerate() {
        if f == 0 {
            continue;
        }
        let be = bimcf_edges[orig_bimcf[aid]];
        if be.forward {
            x[be.mdf_edge] += f;
        } else {
            x[be.mdf_edge] -= f;
        }
    }

    // Step 3: 1-step signed-cycle local refinement (improves any odd 1-unit deviation missed by
    // step-2 double cover, using signed BFS negative-cycle cancellation on the bi-directed residual graph).
    refine_unit_cycles(prob, &mut x);

    if !prob.is_valid(&x) {
        return Err("Bi-MDF solution failed validity check".into());
    }
    Ok(x)
}

/// Negative-cost unit-cycle cancellation on the bi-directed residual graph (signed double cover).
/// Finds any simple closed cycle of +/-1 shifts that strictly reduces the exact Bi-MDF objective
/// while keeping every edge within `[lower, upper]` and every node balanced!
fn refine_unit_cycles(prob: &BiMdfProblem, x: &mut [i64]) {
    let n2 = prob.n_nodes * 2;
    for _round in 0..24 {
        let mut improved = false;
        // Build signed adjacency: state (u, parity_sign in {0=plus, 1=minus})
        // Shifting edge e by dir in {+1, -1}:
        //   net change at u is su = (if u_head { dir } else { -dir }) in {+1, -1}
        //   net change at v is sv = (if v_head { dir } else { -dir }) in {+1, -1}
        // Entering u with incoming change -su cancels at u, leaving +sv at v!
        // Represent node-state `(u, need_sign)` where `need_sign == 0` means we need +1 at u,
        // `need_sign == 1` means we need -1 at u.
        // An edge (e, dir) with (su, sv) transitions `(u, su < 0) -> (v, sv > 0)`.
        let mut adj: Vec<Vec<(usize, usize, i64, f64)>> = vec![Vec::new(); n2];
        for (ei, e) in prob.edges.iter().enumerate() {
            if e.u == e.v {
                continue;
            }
            let c0 = e.cost.eval(x[ei]);
            for dir in [1i64, -1i64] {
                let nx = x[ei] + dir;
                if nx < e.lower || nx > e.upper {
                    continue;
                }
                let dc = e.cost.eval(nx) - c0;
                let su = if e.u_head { dir } else { -dir };
                let sv = if e.v_head { dir } else { -dir };
                // u -> v
                let st_u = 2 * e.u + usize::from(su < 0);
                let st_v = 2 * e.v + usize::from(sv > 0);
                adj[st_u].push((st_v, ei, dir, dc));
                // v -> u
                let st_v2 = 2 * e.v + usize::from(sv < 0);
                let st_u2 = 2 * e.u + usize::from(su > 0);
                adj[st_v2].push((st_u2, ei, dir, dc));
            }
        }
        // Try shortest cycle starting from every negative-marginal-cost edge step
        'search: for (ei0, e0) in prob.edges.iter().enumerate() {
            if e0.u == e0.v {
                continue;
            }
            let c0 = e0.cost.eval(x[ei0]);
            for dir0 in [1i64, -1i64] {
                let nx0 = x[ei0] + dir0;
                if nx0 < e0.lower || nx0 > e0.upper {
                    continue;
                }
                let dc0 = e0.cost.eval(nx0) - c0;
                if dc0 >= -1e-9 {
                    continue;
                }
                let su0 = if e0.u_head { dir0 } else { -dir0 };
                let sv0 = if e0.v_head { dir0 } else { -dir0 };
                let start = 2 * e0.v + usize::from(sv0 > 0);
                let goal = 2 * e0.u + usize::from(su0 < 0);
                // Bounded Bellman-Ford (<= 16 hops) from `start` to `goal` avoiding `ei0`
                let mut dist = vec![f64::INFINITY; n2];
                let mut prev_s = vec![usize::MAX; n2];
                let mut prev_e = vec![usize::MAX; n2];
                let mut prev_d = vec![0i64; n2];
                dist[start] = 0.0;
                for _ in 0..16 {
                    let mut any = false;
                    for s in 0..n2 {
                        if !dist[s].is_finite() {
                            continue;
                        }
                        for &(ns, ei, dir, dc) in &adj[s] {
                            if ei == ei0 {
                                continue;
                            }
                            let nd = dist[s] + dc;
                            if nd + 1e-12 < dist[ns] {
                                dist[ns] = nd;
                                prev_s[ns] = s;
                                prev_e[ns] = ei;
                                prev_d[ns] = dir;
                                any = true;
                            }
                        }
                    }
                    if !any {
                        break;
                    }
                }
                if dist[goal] + dc0 < -1e-7 {
                    // Reconstruct path, ensure no edge is repeated with conflicting or overflowing flow
                    let mut edits: Vec<(usize, i64)> = vec![(ei0, dir0)];
                    let mut cur = goal;
                    let mut steps = 0;
                    let mut ok = true;
                    while cur != start {
                        if prev_s[cur] == usize::MAX || steps > 20 {
                            ok = false;
                            break;
                        }
                        edits.push((prev_e[cur], prev_d[cur]));
                        cur = prev_s[cur];
                        steps += 1;
                    }
                    if ok {
                        let mut cand = x.to_vec();
                        for &(ei, d) in &edits {
                            cand[ei] += d;
                        }
                        if prob.is_valid(&cand) && prob.cost(&cand) + 1e-8 < prob.cost(x) {
                            x.copy_from_slice(&cand);
                            improved = true;
                            break 'search;
                        }
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_rejects_inverted_bounds_and_bad_node_indices() {
        let mut prob = BiMdfProblem::default();
        let a = prob.add_node();
        let b = prob.add_node();
        prob.add_edge(BiEdge {
            u: a,
            v: b,
            u_head: true,
            v_head: false,
            lower: 5,
            upper: 2,
            cost: CostFn::Zero { guess: 3.0 },
        });
        assert!(solve_bimdf(&prob, 8).is_err());
        prob.edges[0].lower = 0;
        prob.edges[0].v = 99;
        assert!(solve_bimdf(&prob, 8).is_err());
    }

    #[test]
    fn bimdf_cube_quantization_is_exact() {
        // 6 quad charts of a cube, 12 subsides, anisotropic targets:
        // X-edges target 4.0, Y-edges target 2.0, Z-edges target 3.0 -> exact 4, 2, 3!
        let mut prob = BiMdfProblem::default();
        // 6 faces x 4 sides = 24 side nodes
        let mut sn = [[0usize; 4]; 6];
        for row in &mut sn {
            for cell in row.iter_mut() {
                *cell = prob.add_node();
            }
            // opposite sides connected tail-tail
            for i in 0..2 {
                prob.add_edge(BiEdge {
                    u: row[i],
                    v: row[i + 2],
                    u_head: false,
                    v_head: false,
                    lower: 0,
                    upper: BIMDF_INF,
                    cost: CostFn::Zero { guess: 3.0 },
                });
            }
        }
        // 12 cube edges (4 along X, 4 along Y, 4 along Z)
        // Faces: 0=-Z, 1=+Z, 2=-Y, 3=+Y, 4=-X, 5=+X
        // Sides: (0,2)=first axis, (1,3)=second axis
        let pairs = [
            // X-edges (target 4.0): connect (f0,s0)-(f2,s0), (f0,s2)-(f3,s0), (f1,s0)-(f2,s2), (f1,s2)-(f3,s2)
            ((0, 0), (2, 0), 4.0),
            ((0, 2), (3, 0), 4.0),
            ((1, 0), (2, 2), 4.0),
            ((1, 2), (3, 2), 4.0),
            // Y-edges (target 2.0): connect (f0,s1)-(f4,s0), (f0,s3)-(f5,s0), (f1,s1)-(f4,s2), (f1,s3)-(f5,s2)
            ((0, 1), (4, 0), 2.0),
            ((0, 3), (5, 0), 2.0),
            ((1, 1), (4, 2), 2.0),
            ((1, 3), (5, 2), 2.0),
            // Z-edges (target 3.0): connect (f2,s1)-(f4,s1), (f2,s3)-(f5,s1), (f3,s1)-(f4,s3), (f3,s3)-(f5,s3)
            ((2, 1), (4, 1), 3.0),
            ((2, 3), (5, 1), 3.0),
            ((3, 1), (4, 3), 3.0),
            ((3, 3), (5, 3), 3.0),
        ];
        let mut eids = Vec::new();
        for &((fa, sa), (fb, sb), tgt) in &pairs {
            let e = prob.add_edge(BiEdge {
                u: sn[fa][sa],
                v: sn[fb][sb],
                u_head: true,
                v_head: true,
                lower: 1,
                upper: BIMDF_INF,
                cost: CostFn::QuadDeviation { target: tgt, weight: 1.0 },
            });
            eids.push((e, tgt as i64));
        }
        let sol = solve_bimdf(&prob, 16).unwrap();
        assert!(prob.is_valid(&sol));
        for &(eid, expected) in &eids {
            assert_eq!(sol[eid], expected, "edge {eid}");
        }
    }
}
