//! Pure-Rust deterministic maximum-flow solver (Dinic's algorithm, Dinic 1970) for Stage A balanced integer flow.
//!
//! Uses flat linked-adjacency arrays (`e ^ 1` reverse-edge pairs) and an iterative DFS blocking-flow pass so large
//! planar-like surface dual graphs cannot stack-overflow and produce bit-identical results independent of thread count.
//! Every augmenting phase routes strictly along shortest hop-distance paths in the residual graph, which keeps the L1
//! offset deviation small (Huang et al., SGP 2018, §4.4).

use std::collections::VecDeque;

/// Flat-array Dinic maximum-flow network with signed bidirectional edges.
#[derive(Clone, Debug)]
pub struct MaxFlow {
    n: usize,
    head: Vec<i32>,
    next: Vec<i32>,
    to: Vec<u32>,
    cap: Vec<i64>,
}

impl MaxFlow {
    /// Allocate a network with `n_nodes` vertices and pre-sized capacity for `est_edges` undirected/directed pairs.
    pub fn new(n_nodes: usize, est_edges: usize) -> Self {
        Self {
            n: n_nodes,
            head: vec![-1; n_nodes],
            next: Vec::with_capacity(est_edges * 2),
            to: Vec::with_capacity(est_edges * 2),
            cap: Vec::with_capacity(est_edges * 2),
        }
    }

    /// Number of vertices in the network.
    #[inline]
    pub fn n_nodes(&self) -> usize {
        self.n
    }

    /// Add an edge pair `(u -> v)` with initial capacity `cap_uv >= 0` and reverse `(v -> u)` with initial capacity
    /// `cap_vu >= 0`. Returns the forward half-edge index `e` (its reverse is `e ^ 1`).
    ///
    /// After `solve`, the signed net flow from `u` to `v` is `cap_uv - self.residual_cap(e)`, which lies in
    /// `[-cap_vu, cap_uv]`.
    #[inline]
    pub fn add_edge(&mut self, u: usize, v: usize, cap_uv: i64, cap_vu: i64) -> usize {
        debug_assert!(u < self.n && v < self.n);
        debug_assert!(cap_uv >= 0 && cap_vu >= 0);
        let fwd = self.to.len();
        self.to.push(v as u32);
        self.cap.push(cap_uv);
        self.next.push(self.head[u]);
        self.head[u] = fwd as i32;

        let rev = self.to.len();
        self.to.push(u as u32);
        self.cap.push(cap_vu);
        self.next.push(self.head[v]);
        self.head[v] = rev as i32;

        fwd
    }

    /// Current residual capacity of half-edge `e`.
    #[inline]
    pub fn residual_cap(&self, e: usize) -> i64 {
        self.cap[e]
    }

    /// Net signed flow pushed from `u` to `v` on edge pair `fwd_edge` given its initial forward capacity `init_cap_uv`.
    #[inline]
    pub fn net_flow(&self, fwd_edge: usize, init_cap_uv: i64) -> i64 {
        init_cap_uv - self.cap[fwd_edge]
    }

    /// Compute the maximum flow from `s` to `t` via Dinic's level-graph blocking-flow algorithm.
    ///
    /// Guaranteed to terminate in at most `n` BFS phases and never recurses on the call stack.
    pub fn solve(&mut self, s: usize, t: usize) -> i64 {
        if self.n == 0 || s >= self.n || t >= self.n || s == t {
            return 0;
        }
        let mut level = vec![-1i32; self.n];
        let mut cur = vec![-1i32; self.n];
        let mut q = VecDeque::with_capacity(self.n.min(4096));
        let mut total_flow = 0i64;

        // Explicit DFS stack: (node, incoming_edge_index_from_parent, bottleneck_to_node)
        // We compute blocking flows iteratively by walking forward along level-graph edges and pushing
        // flow whenever `t` is reached (updating capacities along the path and retreating to the first saturated edge).
        let mut path_nodes: Vec<usize> = Vec::with_capacity(256);
        let mut path_edges: Vec<usize> = Vec::with_capacity(256);

        for _phase in 0..self.n {
            // 1. BFS to build shortest-path level graph from `s`.
            level.fill(-1);
            q.clear();
            level[s] = 0;
            q.push_back(s);
            while let Some(u) = q.pop_front() {
                if u == t {
                    break;
                }
                let next_lvl = level[u] + 1;
                let mut e = self.head[u];
                while e != -1 {
                    let eu = e as usize;
                    if self.cap[eu] > 0 {
                        let v = self.to[eu] as usize;
                        if level[v] == -1 {
                            level[v] = next_lvl;
                            q.push_back(v);
                        }
                    }
                    e = self.next[eu];
                }
            }
            if level[t] == -1 {
                break;
            }

            // 2. Iterative blocking flow in the level graph using current-arc pointers.
            cur.copy_from_slice(&self.head);
            path_nodes.clear();
            path_edges.clear();
            path_nodes.push(s);

            while let Some(&u) = path_nodes.last() {
                if u == t {
                    // Find bottleneck capacity along path_edges.
                    let mut push = i64::MAX;
                    let mut first_sat = 0usize;
                    for (idx, &e) in path_edges.iter().enumerate() {
                        if self.cap[e] < push {
                            push = self.cap[e];
                            first_sat = idx;
                        }
                    }
                    debug_assert!(push > 0);
                    for &e in &path_edges {
                        self.cap[e] -= push;
                        self.cap[e ^ 1] += push;
                    }
                    total_flow += push;
                    // Retreat to the tail of the first saturated edge; keep the rest of the prefix!
                    path_nodes.truncate(first_sat + 1);
                    path_edges.truncate(first_sat);
                    continue;
                }

                // Advance cur[u] to the next admissible level-graph edge.
                let want_lvl = level[u] + 1;
                let mut advanced = false;
                while cur[u] != -1 {
                    let e = cur[u] as usize;
                    let v = self.to[e] as usize;
                    if self.cap[e] > 0 && level[v] == want_lvl {
                        path_edges.push(e);
                        path_nodes.push(v);
                        advanced = true;
                        break;
                    }
                    cur[u] = self.next[e];
                }
                if !advanced {
                    // Dead end in this level graph: mark unreachable and backtrack.
                    level[u] = -1;
                    path_nodes.pop();
                    if let Some(prev_e) = path_edges.pop() {
                        if let Some(&prev_u) = path_nodes.last() {
                            cur[prev_u] = self.next[prev_e];
                        }
                    }
                }
            }
        }

        total_flow
    }

    /// Vertices reachable from `s` in the residual graph after `solve` (the source side of a minimum s-t cut).
    pub fn min_cut_source_side(&self, s: usize) -> Vec<bool> {
        let mut vis = vec![false; self.n];
        if s >= self.n {
            return vis;
        }
        let mut q = VecDeque::new();
        vis[s] = true;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            let mut e = self.head[u];
            while e != -1 {
                let eu = e as usize;
                if self.cap[eu] > 0 {
                    let v = self.to[eu] as usize;
                    if !vis[v] {
                        vis[v] = true;
                        q.push_back(v);
                    }
                }
                e = self.next[eu];
            }
        }
        vis
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clrs_textbook_max_flow_and_min_cut() {
        // CLRS Figure 26.1: s=0, v1=1, v2=2, v3=3, v4=4, t=5; expected max flow = 23.
        let mut mf = MaxFlow::new(6, 10);
        let edges = [
            (0, 1, 16),
            (0, 2, 13),
            (1, 2, 10),
            (2, 1, 4),
            (1, 3, 12),
            (2, 4, 14),
            (3, 2, 9),
            (4, 3, 7),
            (3, 5, 20),
            (4, 5, 4),
        ];
        let mut ids = Vec::new();
        for &(u, v, c) in &edges {
            ids.push((u, v, c, mf.add_edge(u, v, c, 0)));
        }
        let flow = mf.solve(0, 5);
        assert_eq!(flow, 23);

        // Verify min-cut capacity equals max-flow (max-flow min-cut theorem).
        let side = mf.min_cut_source_side(0);
        assert!(side[0] && !side[5]);
        let cut_cap: i64 = edges.iter().filter(|&&(u, v, _)| side[u] && !side[v]).map(|&(_, _, c)| c).sum();
        assert_eq!(cut_cap, 23);

        // Verify flow conservation on internal nodes.
        let mut net = [0i64; 6];
        for &(u, v, c, e) in &ids {
            let f = mf.net_flow(e, c);
            assert!((0..=c).contains(&f));
            net[u] -= f;
            net[v] += f;
        }
        assert_eq!(net[0], -23);
        assert_eq!(net[5], 23);
        for (v, &val) in net.iter().enumerate().take(5).skip(1) {
            assert_eq!(val, 0, "conservation violated at node {v}");
        }
    }

    #[test]
    fn bidirectional_signed_flow_and_balanced_ilp() {
        // Balanced ILP modeled as flow (Paper §3.3 Eq. 6 & Fig. 4 structure):
        //   v0: x2 - x3 = -5  (s -> v0 cap 5)
        //   v1: x1 - x4 =  3  (v1 -> t cap 3)
        //   v2: x3 + x4 - x5 = 4  (v2 -> t cap 4)
        //   v3: x5 - x2 - x1 = -2 (s -> v3 cap 2)
        // Sum b = 0, C+ = C- = 7. Allow bidirectional signed variables in [-6, 6].
        let (s, t) = (4, 5);
        let mut mf = MaxFlow::new(6, 10);
        // Variable edges: from (-1 row) to (+1 row)
        let e1 = mf.add_edge(3, 1, 6, 6); // x1: -1 at v3, +1 at v1
        let e2 = mf.add_edge(3, 0, 6, 6); // x2: -1 at v3, +1 at v0
        let e3 = mf.add_edge(0, 2, 6, 6); // x3: -1 at v0, +1 at v2
        let e4 = mf.add_edge(1, 2, 6, 6); // x4: -1 at v1, +1 at v2
        let e5 = mf.add_edge(2, 3, 6, 6); // x5: -1 at v2, +1 at v3
        // Source/sink supply edges
        mf.add_edge(s, 0, 5, 0);
        mf.add_edge(s, 3, 2, 0);
        mf.add_edge(1, t, 3, 0);
        mf.add_edge(2, t, 4, 0);

        let f = mf.solve(s, t);
        assert_eq!(f, 7, "full flow must be reached");

        let x1 = mf.net_flow(e1, 6);
        let x2 = mf.net_flow(e2, 6);
        let x3 = mf.net_flow(e3, 6);
        let x4 = mf.net_flow(e4, 6);
        let x5 = mf.net_flow(e5, 6);
        assert_eq!(x2 - x3, -5);
        assert_eq!(x1 - x4, 3);
        assert_eq!(x3 + x4 - x5, 4);
        assert_eq!(x5 - x2 - x1, -2);
    }

    #[test]
    fn long_chain_no_stack_overflow_and_disconnected_zero() {
        // 10,000-node chain tests iterative DFS without stack overflow.
        let n = 10_000usize;
        let mut mf = MaxFlow::new(n, n);
        for i in 0..n - 1 {
            mf.add_edge(i, i + 1, 7, 0);
        }
        assert_eq!(mf.solve(0, n - 1), 7);

        // Disconnected source and sink -> 0 flow.
        let mut mf2 = MaxFlow::new(4, 2);
        mf2.add_edge(0, 1, 5, 0);
        mf2.add_edge(2, 3, 5, 0);
        assert_eq!(mf2.solve(0, 3), 0);
    }
}
