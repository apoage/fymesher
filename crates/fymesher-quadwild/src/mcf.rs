// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure-Rust exact integer Minimum-Cost Flow (MCF) solver via Successive Shortest Paths (SSP)
//! with Johnson vertex potentials (Bellman-Ford/SPFA initial potentials + Dijkstra on reduced costs).
//! Replaces LEMON's C++ NetworkSimplex in the Bi-MDF double-cover reduction (libsatsuma).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

pub const INF_CAP: i64 = 1_000_000_000;
const INF_COST: i64 = i64::MAX / 4;

#[derive(Clone, Debug)]
struct ResidualEdge {
    to: usize,
    rev: usize,
    cap: i64,
    cost: i64,
    /// Original arc index (`usize::MAX` for reverse residual edges).
    orig_arc: usize,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct HeapState {
    dist: i64,
    node: usize,
}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dist.cmp(&self.dist).then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Directed Minimum-Cost Flow network with integer supplies, capacities, and costs.
/// Convention: `supply[u] > 0` is excess (source), `supply[u] < 0` is demand (sink),
/// and `sum(supply) == 0`.
#[derive(Clone, Debug)]
pub struct McfGraph {
    n_nodes: usize,
    supply: Vec<i64>,
    adj: Vec<Vec<ResidualEdge>>,
    n_arcs: usize,
    arc_loc: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
pub struct McfSolution {
    /// Flow on each original arc (in insertion order).
    pub flow: Vec<i64>,
    /// Total cost sum(flow[a] * cost[a]).
    pub total_cost: i128,
}

impl McfGraph {
    pub fn new(n_nodes: usize) -> Self {
        Self {
            n_nodes,
            supply: vec![0; n_nodes],
            adj: vec![Vec::new(); n_nodes],
            n_arcs: 0,
            arc_loc: Vec::new(),
        }
    }

    pub fn set_supply(&mut self, node: usize, s: i64) {
        self.supply[node] = s;
    }

    pub fn add_supply(&mut self, node: usize, ds: i64) {
        self.supply[node] += ds;
    }

    /// Add directed arc `from -> to` with capacity `cap >= 0` and unit cost `cost` (may be negative).
    /// Returns the original arc index.
    pub fn add_arc(&mut self, from: usize, to: usize, cap: i64, cost: i64) -> usize {
        let id = self.n_arcs;
        self.n_arcs += 1;
        let cap = cap.max(0);
        if from == to {
            // Self-loop: cannot help satisfy node balance (only negative-cost cycles, avoided by BiMDF);
            // store as dummy zero-capacity entry so arc indices stay dense.
            let fwd_idx = self.adj[from].len();
            self.adj[from].push(ResidualEdge {
                to,
                rev: fwd_idx,
                cap: 0,
                cost,
                orig_arc: id,
            });
            self.arc_loc.push((from, fwd_idx));
            return id;
        }
        let fwd_idx = self.adj[from].len();
        let rev_idx = self.adj[to].len();
        self.adj[from].push(ResidualEdge {
            to,
            rev: rev_idx,
            cap,
            cost,
            orig_arc: id,
        });
        self.adj[to].push(ResidualEdge {
            to: from,
            rev: fwd_idx,
            cap: 0,
            cost: -cost,
            orig_arc: usize::MAX,
        });
        self.arc_loc.push((from, fwd_idx));
        id
    }

    /// Solve the minimum-cost circulation / supply-demand problem to exact optimality.
    /// Handles negative initial arc costs by saturating negative-cost finite arcs first
    /// (shifting supplies equivalently) or SPFA initial potentials, then running SSP with Dijkstra.
    pub fn solve(&mut self) -> Result<McfSolution, String> {
        let mut excess = self.supply.clone();
        let sum: i64 = excess.iter().sum();
        if sum != 0 {
            return Err(format!("MCF supplies do not sum to 0 (sum={sum})"));
        }

        // Pre-saturate any finite-capacity arc with negative cost so all remaining residual
        // arcs with positive capacity have cost >= 0 (unless an uncapacitated negative arc exists,
        // in which case SPFA computes initial potentials).
        let mut base_flow = vec![0i64; self.n_arcs];
        for (aid, &(u, ei)) in self.arc_loc.iter().enumerate() {
            let e = &self.adj[u][ei];
            if e.orig_arc == aid && e.to != u && e.cap > 0 && e.cap < INF_CAP && e.cost < 0 {
                let f = e.cap;
                let v = e.to;
                let rev = e.rev;
                self.adj[u][ei].cap = 0;
                self.adj[v][rev].cap += f;
                excess[u] -= f;
                excess[v] += f;
                base_flow[aid] += f;
            }
        }

        // Add super-source S and super-sink T connecting excess > 0 and excess < 0
        let s_node = self.n_nodes;
        let t_node = self.n_nodes + 1;
        let n_tot = self.n_nodes + 2;
        let mut adj = std::mem::take(&mut self.adj);
        adj.push(Vec::new());
        adj.push(Vec::new());

        let mut total_need = 0i64;
        for (u, &ex) in excess.iter().enumerate() {
            if ex > 0 {
                total_need += ex;
                let fi = adj[s_node].len();
                let ri = adj[u].len();
                adj[s_node].push(ResidualEdge { to: u, rev: ri, cap: ex, cost: 0, orig_arc: usize::MAX });
                adj[u].push(ResidualEdge { to: s_node, rev: fi, cap: 0, cost: 0, orig_arc: usize::MAX });
            } else if ex < 0 {
                let dem = -ex;
                let fi = adj[u].len();
                let ri = adj[t_node].len();
                adj[u].push(ResidualEdge { to: t_node, rev: ri, cap: dem, cost: 0, orig_arc: usize::MAX });
                adj[t_node].push(ResidualEdge { to: u, rev: fi, cap: 0, cost: 0, orig_arc: usize::MAX });
            }
        }

        // Initial potentials via SPFA if any remaining positive-capacity arc has negative cost
        let mut pot = vec![0i64; n_tot];
        let has_neg = adj.iter().any(|es| es.iter().any(|e| e.cap > 0 && e.cost < 0));
        if has_neg {
            let mut in_q = vec![true; n_tot];
            let mut cnt = vec![0usize; n_tot];
            let mut q: VecDeque<usize> = (0..n_tot).collect();
            while let Some(u) = q.pop_front() {
                in_q[u] = false;
                for e in &adj[u] {
                    if e.cap > 0 {
                        let nd = pot[u].saturating_add(e.cost);
                        if nd < pot[e.to] {
                            pot[e.to] = nd;
                            if !in_q[e.to] {
                                cnt[e.to] += 1;
                                if cnt[e.to] > n_tot {
                                    self.adj = adj[..self.n_nodes].to_vec();
                                    return Err("MCF negative cycle detected".into());
                                }
                                in_q[e.to] = true;
                                q.push_back(e.to);
                            }
                        }
                    }
                }
            }
        }

        // Successive Shortest Paths from S to T
        let mut sent = 0i64;
        let mut dist = vec![INF_COST; n_tot];
        let mut prev_node = vec![usize::MAX; n_tot];
        let mut prev_edge = vec![usize::MAX; n_tot];
        let mut heap = BinaryHeap::new();

        while sent < total_need {
            dist.fill(INF_COST);
            prev_node.fill(usize::MAX);
            prev_edge.fill(usize::MAX);
            dist[s_node] = 0;
            heap.clear();
            heap.push(HeapState { dist: 0, node: s_node });

            while let Some(HeapState { dist: d, node: u }) = heap.pop() {
                if d != dist[u] {
                    continue;
                }
                for (ei, e) in adj[u].iter().enumerate() {
                    if e.cap <= 0 {
                        continue;
                    }
                    let rc = e.cost.saturating_add(pot[u]).saturating_sub(pot[e.to]);
                    // Guard against tiny negative drift; reduced cost must be >= 0
                    let nd = d.saturating_add(rc.max(0));
                    if nd < dist[e.to] {
                        dist[e.to] = nd;
                        prev_node[e.to] = u;
                        prev_edge[e.to] = ei;
                        heap.push(HeapState { dist: nd, node: e.to });
                    }
                }
            }

            if dist[t_node] >= INF_COST / 2 {
                self.adj = adj[..self.n_nodes].to_vec();
                return Err(format!("MCF infeasible: sent {sent} of {total_need}"));
            }

            for u in 0..n_tot {
                if dist[u] < INF_COST / 2 {
                    pot[u] = pot[u].saturating_add(dist[u]);
                }
            }

            let mut push = total_need - sent;
            let mut cur = t_node;
            while cur != s_node {
                let u = prev_node[cur];
                let ei = prev_edge[cur];
                push = push.min(adj[u][ei].cap);
                cur = u;
            }
            cur = t_node;
            while cur != s_node {
                let u = prev_node[cur];
                let ei = prev_edge[cur];
                let rev = adj[u][ei].rev;
                adj[u][ei].cap -= push;
                adj[cur][rev].cap += push;
                cur = u;
            }
            sent += push;
        }

        // Recover flow on original arcs: flow = reverse_edge.cap (which already includes pre-saturated base_flow!)
        let mut flow = vec![0i64; self.n_arcs];
        let mut total_cost = 0i128;
        for (aid, &(u, ei)) in self.arc_loc.iter().enumerate() {
            let e = &adj[u][ei];
            if e.to == u {
                flow[aid] = 0;
                continue;
            }
            let f = adj[e.to][e.rev].cap;
            flow[aid] = f;
            total_cost += (f as i128) * (e.cost as i128);
        }
        let _ = base_flow;
        // Strip S/T helper arcs from original nodes
        for es in &mut adj[..self.n_nodes] {
            es.retain(|e| e.to < self.n_nodes);
        }
        self.adj = adj[..self.n_nodes].to_vec();

        Ok(McfSolution { flow, total_cost })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_mcf_exact_optimum() {
        let mut g = McfGraph::new(4);
        g.set_supply(0, 4);
        g.set_supply(3, -4);
        let a0 = g.add_arc(0, 1, 3, 2);
        let a1 = g.add_arc(0, 2, 3, 5);
        let a2 = g.add_arc(1, 3, 2, 1);
        let a3 = g.add_arc(1, 2, 2, 1);
        let a4 = g.add_arc(2, 3, 4, 2);
        let sol = g.solve().unwrap();
        // Path 0->1->3 (cap 2, cost 3) + 0->1->2->3 (cap 1, cost 5) + 0->2->3 (cap 1, cost 7) = 18
        assert_eq!(sol.flow[a0], 3);
        assert_eq!(sol.flow[a1], 1);
        assert_eq!(sol.flow[a2], 2);
        assert_eq!(sol.flow[a3], 1);
        assert_eq!(sol.flow[a4], 2);
        assert_eq!(sol.total_cost, 18);
    }

    #[test]
    fn negative_cost_arc_mcf() {
        let mut g = McfGraph::new(3);
        g.set_supply(0, 2);
        g.set_supply(2, -2);
        let a0 = g.add_arc(0, 1, 2, -5);
        let a1 = g.add_arc(1, 2, 2, 2);
        let a2 = g.add_arc(0, 2, 2, 1);
        let sol = g.solve().unwrap();
        assert_eq!(sol.flow[a0], 2);
        assert_eq!(sol.flow[a1], 2);
        assert_eq!(sol.flow[a2], 0);
        assert_eq!(sol.total_cost, -6);
    }
}
