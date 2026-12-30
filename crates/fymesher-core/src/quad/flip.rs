//! Stage B: Discrete flip elimination on integer edge differences (consistent orientation constraint Eq. 4).
//!
//! Implemented cleanly from Huang, Zhou, Niessner, Shewchuk, Guibas, "QuadriFlow: A Scalable and Robust Method for
//! Quadrangulation" (SGP 2018), §3.4 (Equation 4, "Greedy Method"):
//! - Every triangle `f` with regularity `residual(f) == [0, 0]` and `|d|_inf <= 1` has discrete signed area
//!   `det(e0, e1) in {-1, 0, +1}`. Triangles with `det < 0` are inverted.
//! - Shifting a vertex `u` (or an entire `d == (0,0)` connected cluster `C(u)` consistently rotated across zero edges)
//!   by an integer vector `delta in {-1, 0, 1}^2` modifies incident edge offsets while identically preserving Eq. (3)
//!   on all regular triangles (and explicitly checked on every touched triangle including orientation singularities).
//! - Moves are accepted strictly when they preserve `residual == [0, 0]`, keep `|d|_inf <= 1` (or `<= 2` followed by
//!   `split_long_lattice_edges` in a final bounded pass), and strictly reduce total negative discrete area.
//! - A bounded 2-vertex simultaneous move on the 3 vertices of stubborn inverted triangles resolves local deadlocks
//!   without needing an external SAT solver.

use super::flow::{split_long_lattice_edges, FlowMesh};
use super::offsets::{r90, I2};
use std::collections::{HashMap, VecDeque};

/// Diagnostics for Stage B discrete flip elimination.
#[derive(Clone, Debug, Default)]
pub struct FlipStats {
    pub flipped_before: usize,
    pub flipped_after: usize,
    pub vertex_moves: usize,
    pub cluster_moves: usize,
    pub pair_moves: usize,
    pub subdiv_moves: usize,
    pub seconds: f64,
}

const SHIFTS_8: [I2; 8] = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1],
];

struct Incidence {
    /// Per vertex: incident `(edge_id, other_vertex, is_v_min)`.
    vert_edges: Vec<Vec<(u32, u32, bool)>>,
    /// Per vertex: sorted unique incident triangles.
    vert_faces: Vec<Vec<u32>>,
}

impl Incidence {
    fn build(fm: &FlowMesh) -> Self {
        let nv = fm.pos.len();
        let mut vert_edges = vec![Vec::new(); nv];
        for (eid, &(a, b)) in fm.edges.iter().enumerate() {
            vert_edges[a as usize].push((eid as u32, b, true));
            vert_edges[b as usize].push((eid as u32, a, false));
        }
        let mut vert_faces = vec![Vec::new(); nv];
        for (f, t) in fm.tris.iter().enumerate() {
            for &v in t {
                vert_faces[v as usize].push(f as u32);
            }
        }
        for vf in &mut vert_faces {
            vf.sort_unstable();
            vf.dedup();
        }
        Self { vert_edges, vert_faces }
    }
}

/// Apply integer shifts `shifts: &[(vertex, delta_in_vertex_frame)]` tentatively on `fm`, returning
/// `Some((neg_before, neg_after, drift_score))` if all touched edges stay within `|d|_inf <= max_d` and all touched
/// triangles preserve `residual == [0, 0]`. Always restores `fm.d` before returning unless `commit == true`.
fn evaluate_shifts(
    fm: &mut FlowMesh,
    inc: &Incidence,
    shifts: &[(u32, I2)],
    max_d: i64,
    commit: bool,
) -> Option<(i64, i64, f64)> {
    if shifts.is_empty() {
        return None;
    }
    // Accumulate net delta per touched edge (deterministic sorted edge list).
    let mut edge_delta: Vec<(u32, I2)> = Vec::with_capacity(shifts.len() * 8);
    let mut touched_faces: Vec<u32> = Vec::with_capacity(shifts.len() * 8);

    for &(u, delta_u) in shifts {
        if delta_u == [0, 0] {
            continue;
        }
        for &(eid, _other, is_min) in &inc.vert_edges[u as usize] {
            let de = if is_min {
                [-delta_u[0], -delta_u[1]]
            } else {
                // e = (w, u), stored in w's frame; conv(u -> w) = (4 - edge_rot[e]) & 3.
                r90(delta_u, (4 - fm.edge_rot[eid as usize]) & 3)
            };
            edge_delta.push((eid, de));
        }
        touched_faces.extend_from_slice(&inc.vert_faces[u as usize]);
    }
    if edge_delta.is_empty() {
        return None;
    }
    edge_delta.sort_unstable_by_key(|x| x.0);
    // Merge duplicate edge entries (when both endpoints are in `shifts`).
    let mut merged: Vec<(u32, I2)> = Vec::with_capacity(edge_delta.len());
    for (eid, de) in edge_delta {
        if let Some(last) = merged.last_mut() {
            if last.0 == eid {
                last.1[0] += de[0];
                last.1[1] += de[1];
                continue;
            }
        }
        merged.push((eid, de));
    }
    merged.retain(|x| x.1 != [0, 0]);
    if merged.is_empty() {
        return None;
    }

    // Check max_d bound on every modified edge and compute drift score.
    let mut drift = 0.0f64;
    for &(eid, de) in &merged {
        let old = fm.d[eid as usize];
        let new = [old[0] + de[0], old[1] + de[1]];
        if new[0].abs().max(new[1].abs()) > max_d {
            return None;
        }
        let dc = fm.dc[eid as usize];
        let before_l1 = (old[0] as f64 - dc[0]).abs() + (old[1] as f64 - dc[1]).abs();
        let after_l1 = (new[0] as f64 - dc[0]).abs() + (new[1] as f64 - dc[1]).abs();
        drift += after_l1 - before_l1;
    }

    touched_faces.sort_unstable();
    touched_faces.dedup();

    let mut neg_before = 0i64;
    for &f in &touched_faces {
        let a = fm.signed_area(f as usize);
        if a < 0 {
            neg_before += -a;
        }
    }

    // Apply tentatively.
    for &(eid, de) in &merged {
        fm.d[eid as usize][0] += de[0];
        fm.d[eid as usize][1] += de[1];
    }

    let mut valid = true;
    let mut neg_after = 0i64;
    for &f in &touched_faces {
        if fm.residual(f as usize) != [0, 0] {
            valid = false;
            break;
        }
        let a = fm.signed_area(f as usize);
        if a < 0 {
            neg_after += -a;
        }
    }

    if !valid || !commit {
        for &(eid, de) in &merged {
            fm.d[eid as usize][0] -= de[0];
            fm.d[eid as usize][1] -= de[1];
        }
    }

    if valid {
        Some((neg_before, neg_after, drift))
    } else {
        None
    }
}

/// Collect the `d == [0, 0]` connected cluster containing `seed` together with each member's frame rotation
/// `rot_from_seed` (`conv(seed -> v)`). Returns `None` if the cluster wraps inconsistently around an orientation
/// singularity or exceeds `max_cluster` vertices.
fn collect_zero_cluster(
    fm: &FlowMesh,
    inc: &Incidence,
    seed: u32,
    max_cluster: usize,
) -> Option<Vec<(u32, u8)>> {
    let mut vis: HashMap<u32, u8> = HashMap::new();
    let mut order: Vec<(u32, u8)> = Vec::new();
    let mut q = VecDeque::new();
    vis.insert(seed, 0);
    q.push_back((seed, 0u8));

    while let Some((x, rx)) = q.pop_front() {
        order.push((x, rx));
        if order.len() > max_cluster {
            return None;
        }
        for &(eid, y, is_min) in &inc.vert_edges[x as usize] {
            if fm.d[eid as usize] != [0, 0] {
                continue;
            }
            // conv(x -> y) = r_dir(x, y): edge_rot[eid] if x < y else (4 - edge_rot[eid]) & 3.
            let r_xy = if is_min { fm.edge_rot[eid as usize] } else { (4 - fm.edge_rot[eid as usize]) & 3 };
            let ry = (rx + r_xy) & 3;
            match vis.get(&y) {
                Some(&prev) if prev != ry => return None,
                Some(_) => {}
                None => {
                    vis.insert(y, ry);
                    q.push_back((y, ry));
                }
            }
        }
    }
    order.sort_unstable_by_key(|x| x.0);
    Some(order)
}

/// Try all 8 single-vertex shifts on `u`; commit the best one that strictly reduces negative discrete area.
fn best_vertex_move(fm: &mut FlowMesh, inc: &Incidence, u: u32, max_d: i64) -> bool {
    let mut best: Option<(i64, f64, I2)> = None;
    for &delta in &SHIFTS_8 {
        if let Some((nb, na, drift)) = evaluate_shifts(fm, inc, &[(u, delta)], max_d, false) {
            if na < nb {
                let better = match best {
                    None => true,
                    Some((ba, bd, _)) => na < ba || (na == ba && drift < bd - 1e-12),
                };
                if better {
                    best = Some((na, drift, delta));
                }
            }
        }
    }
    if let Some((_, _, delta)) = best {
        evaluate_shifts(fm, inc, &[(u, delta)], max_d, true).is_some()
    } else {
        false
    }
}

/// Try shifting the entire `d == [0, 0]` cluster of `seed` rigidly by each of the 8 shifts; commit the best strict
/// improvement.
fn best_cluster_move(fm: &mut FlowMesh, inc: &Incidence, seed: u32, max_d: i64, max_cluster: usize) -> bool {
    let Some(cluster) = collect_zero_cluster(fm, inc, seed, max_cluster) else {
        return false;
    };
    if cluster.len() <= 1 {
        return false;
    }
    let mut shifts: Vec<(u32, I2)> = Vec::with_capacity(cluster.len());
    let mut best: Option<(i64, f64, I2)> = None;
    for &delta_seed in &SHIFTS_8 {
        shifts.clear();
        for &(v, rv) in &cluster {
            shifts.push((v, r90(delta_seed, rv)));
        }
        if let Some((nb, na, drift)) = evaluate_shifts(fm, inc, &shifts, max_d, false) {
            if na < nb {
                let better = match best {
                    None => true,
                    Some((ba, bd, _)) => na < ba || (na == ba && drift < bd - 1e-12),
                };
                if better {
                    best = Some((na, drift, delta_seed));
                }
            }
        }
    }
    if let Some((_, _, delta_seed)) = best {
        shifts.clear();
        for &(v, rv) in &cluster {
            shifts.push((v, r90(delta_seed, rv)));
        }
        evaluate_shifts(fm, inc, &shifts, max_d, true).is_some()
    } else {
        false
    }
}

/// Try shifting a pair of vertices `(u, v)` of a stubborn inverted triangle simultaneously (`|d|_inf <= max_d`).
fn best_pair_move(fm: &mut FlowMesh, inc: &Incidence, t: [u32; 3], max_d: i64) -> bool {
    type PairMove = (i64, f64, (u32, I2), (u32, I2));
    let mut best: Option<PairMove> = None;
    for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
        for &du in &SHIFTS_8 {
            for &dv in &SHIFTS_8 {
                if let Some((nb, na, drift)) = evaluate_shifts(fm, inc, &[(u, du), (v, dv)], max_d, false) {
                    if na < nb {
                        let better = match best {
                            None => true,
                            Some((ba, bd, _, _)) => na < ba || (na == ba && drift < bd - 1e-12),
                        };
                        if better {
                            best = Some((na, drift, (u, du), (v, dv)));
                        }
                    }
                }
            }
        }
    }
    if let Some((_, _, s1, s2)) = best {
        evaluate_shifts(fm, inc, &[s1, s2], max_d, true).is_some()
    } else {
        false
    }
}

/// Undo a pass-3 round: restore the mesh and the move counters so reverted moves are not reported.
fn rollback_round(fm: &mut FlowMesh, snapshot: FlowMesh, st: &mut FlipStats, saved: FlipStats) {
    *fm = snapshot;
    st.vertex_moves = saved.vertex_moves;
    st.cluster_moves = saved.cluster_moves;
    st.pair_moves = saved.pair_moves;
    st.subdiv_moves = saved.subdiv_moves;
}

/// Paper §3.4: Eliminate inverted triangles (`det(e0, e1) < 0`) via greedy discrete vertex, cluster, and pair shifts
/// preserving Eq. (3) (`residual == [0, 0]`) and `|d|_inf <= 1`.
pub fn eliminate_flips(fm: &mut FlowMesh, max_iters: usize, max_subdiv_iters: usize) -> FlipStats {
    let t0 = std::time::Instant::now();
    let flipped_before = fm.count_flipped_faces();
    let mut st = FlipStats { flipped_before, flipped_after: flipped_before, ..Default::default() };
    if max_iters == 0 || flipped_before == 0 || fm.tris.is_empty() {
        st.seconds = t0.elapsed().as_secs_f64();
        return st;
    }

    let inc = Incidence::build(fm);
    let max_cluster = 512usize;

    // Pass 1: greedy single-vertex and d=0-cluster moves keeping |d|_inf <= 1.
    for _iter in 0..max_iters {
        let mut progress = false;
        for f in 0..fm.tris.len() {
            if fm.signed_area(f) >= 0 {
                continue;
            }
            let t = fm.tris[f];
            let mut fixed = false;
            for &u in &t {
                if best_vertex_move(fm, &inc, u, 1) {
                    st.vertex_moves += 1;
                    progress = true;
                    fixed = true;
                    if fm.signed_area(f) >= 0 {
                        break;
                    }
                }
            }
            if !fixed && fm.signed_area(f) < 0 {
                for &u in &t {
                    if best_cluster_move(fm, &inc, u, 1, max_cluster) {
                        st.cluster_moves += 1;
                        progress = true;
                        if fm.signed_area(f) >= 0 {
                            break;
                        }
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    // Pass 2: local 2-vertex simultaneous moves on any remaining stubborn inverted triangles (|d|_inf <= 1).
    let pair_rounds = max_iters.min(6);
    for _round in 0..pair_rounds {
        let mut progress = false;
        for f in 0..fm.tris.len() {
            if fm.signed_area(f) >= 0 {
                continue;
            }
            let t = fm.tris[f];
            if best_pair_move(fm, &inc, t, 1) {
                st.pair_moves += 1;
                progress = true;
            } else {
                // Retry single/cluster moves around newly relaxed neighbors.
                for &u in &t {
                    if best_vertex_move(fm, &inc, u, 1) {
                        st.vertex_moves += 1;
                        progress = true;
                    } else if best_cluster_move(fm, &inc, u, 1, max_cluster) {
                        st.cluster_moves += 1;
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }

    // Pass 3 (relaxed cluster/vertex merge + subdivide): interior clusters with neighbors on all sides need
    // temporary |d|_inf == 2 on far-side edges to collapse an inverted triangle, then `split_long_lattice_edges` splits
    // those length-2 edges cleanly back to |d|_inf <= 1 (Paper §3.4 + §3.3 Fig. 6).
    if max_subdiv_iters > 0 && fm.count_flipped_faces() > 0 {
        let relaxed_rounds = max_iters.min(8);
        for _round in 0..relaxed_rounds {
            let flips_start = fm.count_flipped_faces();
            if flips_start == 0 {
                break;
            }
            let snapshot = fm.clone();
            let st_snapshot = st.clone();
            let inc_r = Incidence::build(fm);
            let mut moved_any = false;
            let mut touched_v = vec![false; fm.pos.len()];
            for f in 0..fm.tris.len() {
                if fm.signed_area(f) >= 0 {
                    continue;
                }
                let t = fm.tris[f];
                if t.iter().any(|&v| touched_v[v as usize]) {
                    continue;
                }
                let mut fixed = false;
                for &u in &t {
                    if best_cluster_move(fm, &inc_r, u, 2, max_cluster) {
                        st.subdiv_moves += 1;
                        moved_any = true;
                        fixed = true;
                        break;
                    }
                }
                if !fixed {
                    for &u in &t {
                        if best_vertex_move(fm, &inc_r, u, 2) {
                            st.subdiv_moves += 1;
                            moved_any = true;
                            fixed = true;
                            break;
                        }
                    }
                }
                if !fixed && best_pair_move(fm, &inc_r, t, 2) {
                    st.subdiv_moves += 1;
                    moved_any = true;
                    fixed = true;
                }
                if fixed {
                    for &v in &t {
                        touched_v[v as usize] = true;
                        for &(_, nb, _) in &inc_r.vert_edges[v as usize] {
                            touched_v[nb as usize] = true;
                        }
                    }
                }
            }
            if !moved_any {
                break;
            }
            let (_, long_left) = split_long_lattice_edges(fm, max_subdiv_iters);
            // Follow subdivision with a quick max_d = 1 cleanup pass.
            let inc_post = Incidence::build(fm);
            for _ in 0..max_iters.min(4) {
                let mut p2 = false;
                for f in 0..fm.tris.len() {
                    if fm.signed_area(f) >= 0 {
                        continue;
                    }
                    let t = fm.tris[f];
                    for u in t {
                        if best_vertex_move(fm, &inc_post, u, 1) {
                            st.vertex_moves += 1;
                            p2 = true;
                            break;
                        } else if best_cluster_move(fm, &inc_post, u, 1, max_cluster) {
                            st.cluster_moves += 1;
                            p2 = true;
                            break;
                        }
                    }
                }
                if !p2 {
                    break;
                }
            }
            let flips_end = fm.count_flipped_faces();
            if long_left > 0 || flips_end >= flips_start || fm.count_charged_faces() > 0 {
                rollback_round(fm, snapshot, &mut st, st_snapshot);
                break;
            }
        }
    }

    st.flipped_after = fm.count_flipped_faces();
    st.seconds = t0.elapsed().as_secs_f64();
    st
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{ekey, TriMesh};
    use crate::primitives::icosphere;
    use crate::quad::flow::{solve_integer_flow, split_long_lattice_edges, FlowParams};
    use crate::quad::posfield::{position_field, vertex_normals, vertex_orientation, PosField, PosParams, Snap};

    #[test]
    fn pass3_rollback_drops_reverted_moves_from_stats() {
        let fm0 = hand_built_flipped_grid();
        let mut fm = fm0.clone();
        let saved = FlipStats { vertex_moves: 2, cluster_moves: 1, pair_moves: 3, subdiv_moves: 4, ..Default::default() };
        let mut st = saved.clone();
        st.vertex_moves += 5;
        st.cluster_moves += 6;
        st.pair_moves += 7;
        st.subdiv_moves += 8;
        rollback_round(&mut fm, fm0, &mut st, saved);
        assert_eq!((st.vertex_moves, st.cluster_moves, st.pair_moves, st.subdiv_moves), (2, 1, 3, 4));
    }

    /// Build a 2x2 planar grid (9 vertices, 8 triangles) and hand-flip the center vertex (v4) past its right neighbor
    /// so triangles to its right have `det == -1`, while keeping `residual == [0, 0]` everywhere!
    fn hand_built_flipped_grid() -> FlowMesh {
        // 3x3 grid of vertices at (i, j, 0), i,j in {0, 1, 2}. Center vertex is 4 = (1, 1).
        let mut pos = Vec::new();
        for j in 0..3 {
            for i in 0..3 {
                pos.push([i as f64, j as f64, 0.0]);
            }
        }
        let id = |i: u32, j: u32| j * 3 + i;
        let mut tris = Vec::new();
        for j in 0..2 {
            for i in 0..2 {
                let a = id(i, j);
                let b = id(i + 1, j);
                let c = id(i + 1, j + 1);
                let d = id(i, j + 1);
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        let m = TriMesh::new(pos, tris);
        let n = vec![[0.0, 0.0, 1.0]; 9];
        let q = vec![[1.0, 0.0, 0.0]; 9];
        // Place lattice coordinates: everyone at (i, j) EXCEPT center v4 displaced to (2, 1) -> flips right tris?
        // Actually displacing v4 to (2, 0) folds (4, 5, 2) / (1, 2, 4) with det < 0 while keeping |d|_inf <= 1?
        // Check: neighbors of v4=(1,1) are v0=(0,0), v1=(1,0), v3=(0,1), v5=(2,1), v7=(1,2), v8=(2,2).
        // If we put v4 at (1, 0) (which is v1) -> degenerate det=0; instead put v4 at (2, 1) -> edge (0,4)=(2,1) long.
        // Better: build a 4-vertex umbrella around center v4 with boundary (0,0)-(1,0)-(1,1)-(0,1) and flip v4 across
        // edge (0,0)-(1,0) by putting v4 at (1, 0) and pulling (0,0)->(1,1)? Even simpler:
        // Take square (0,0)=0, (1,0)=1, (1,1)=2, (0,1)=3 and interior vertex 4 connected to all 4 corners!
        // Assign lattice positions: p0=(0,0), p1=(1,0), p2=(1,1), p3=(0,1), and p4=(0,1) -> wait:
        // To get det = -1 with |d|_inf <= 1:
        // Triangle (0, 1, 4): p0=(0,0), p1=(1,0), p4=(0, -1)? Then p4 to p2=(1,1) has dy=2.
        // Instead: put p0=(0,0), p1=(1,0), p2=(1,1), p3=(0,1), and TWO interior vertices 4 and 5:
        // Or put p0=(0,0), p1=(1,0), p2=(1,1), p3=(0,1) and swap p1 <-> p3? No, keep boundary fixed:
        // Put boundary octagon/hexagon:
        // v0=(0,0), v1=(1,0), v2=(1,1), v3=(0,1) with center v4 at lattice (1, 1) and v1 at (0, 1)?
        // Simplest exact hand-built flipped fan with |d|_inf <= 1:
        // Vertices: 0=(0,0), 1=(1,0), 2=(1,1), 3=(0,1), 4=(0,0) (actually assign 2D lattice coords U[v] directly!):
        // Wait: if U[0]=(0,0), U[1]=(1,0), U[2]=(1,1), U[3]=(0,1), and interior v4 has U[4]=(1,0):
        //   tri (0,1,4): (1,0),(0,0) -> det=0
        // To get STRICTLY negative det=-1 with |d|_inf <= 1:
        //   tri (a, b, c) with e0=U[b]-U[a]=(1,0), e1=U[c]-U[b]=(0,-1) => det = -1!
        //   That needs U[a]=(0,1), U[b]=(1,1), U[c]=(1,0) (clockwise!).
        // Place a 6-vertex wheel around interior v0: ring v1=(0,0), v2=(1,0), v3=(1,1), v4=(0,1)
        // Wait: a single triangle (1,2,0) has U[1]=(0,0), U[2]=(1,0), U[0]=(1,0) -> det=0.
        // Put U[1]=(0,1), U[2]=(1,1), U[3]=(1,0), U[4]=(0,0) (CW) vs CCW!
        // Wait: on a regular 2x2 quad domain:
        // Boundary ring (CCW): b0=(0,0), b1=(1,0), b2=(2,0), b3=(2,1), b4=(2,2), b5=(1,2), b6=(0,2), b7=(0,1)
        // Center v_c connected to b1=(1,0), b3=(2,1), b5=(1,2), b7=(0,1) AND corners?
        // Actually with U[b_i] on the boundary of [0,1]^2:
        //   b0=(0,0), b1=(1,0), b2=(1,1), b3=(0,1)
        //   Wait: if interior v_c connects to b0=(0,0), b1=(1,0), b2=(1,1), b3=(0,1), then for EVERY choice of U[v_c] in {0,1}^2:
        //   U[v_c] coincides with a corner, so det in {0, +1}.
        // What if boundary has a pocket (non-convex) OR a vertex folds across an edge of a 2x2 grid?
        // YES! On a 3x3 grid (v0..v8):
        //   Give every vertex its true lattice coord (i, j) EXCEPT swap v4=(1,1) -> (1,0) and v1=(1,0) -> (1,1)!
        //   Check edges of v4=(1,0) and v1=(1,1) in our 3x3 triangulation:
        //   Tri [0, 1, 4]: U[0]=(0,0), U[1]=(1,1), U[4]=(1,0) => e0=(1,1), e1=(0,-1) => det = -1!!
        //   Tri [1, 2, 5]: U[1]=(1,1), U[2]=(2,0), U[5]=(2,1) => e0=(1,-1), e1=(0,1) => det = +1!
        //   Tri [1, 5, 4]: U[1]=(1,1), U[5]=(2,1), U[4]=(1,0) => e0=(1,0), e1=(-1,-1) => det = -1!!
        //   Check max |d|_inf on ALL edges:
        //     v1=(1,1) touches v0=(0,0), v2=(2,0), v4=(1,0), v5=(2,1) -> ALL |d|_inf <= 1!!
        //     v4=(1,0) touches v0=(0,0), v1=(1,1), v3=(0,1), v5=(2,1), v7=(1,2)? Wait: (4,7) has dy=2!
        //   Avoid (4,7) by using a 3x2 grid (6 verts: 0=(0,0), 1=(1,0), 2=(2,0), 3=(0,1), 4=(1,1), 5=(2,1))!
        //   Wait: swap 1=(1,0) and 4=(1,1) on the 3x2 grid!
        //   ALL edges of 1=(1,1) touch {0=(0,0), 2=(2,0), 4=(1,0), 5=(2,1)} -> max |d|_inf == 1!!
        //   ALL edges of 4=(1,0) touch {0=(0,0), 1=(1,1), 3=(0,1), 5=(2,1)} -> max |d|_inf == 1!!
        //   AND tris [0, 1, 4] and [1, 5, 4] BOTH HAVE det == -1!!
        let _ = (m, n, q);
        let pos6 = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        // Two squares [0,1,4,3] and [1,2,5,4], triangulated with diagonals (0,4) and (1,5).
        let tris6 = vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
        let mesh = TriMesh::new(pos6.clone(), tris6);
        let n6 = vec![[0.0, 0.0, 1.0]; 6];
        let q6 = vec![[1.0, 0.0, 0.0]; 6];
        let pf = PosField { n: n6, q: q6, o: pos6, scale: 1.0, rel: Vec::new(), levels: 1, seconds: 0.0 };
        let snap = vec![Snap::None; 6];
        let mut fm = FlowMesh::from_posfield(&mesh, &pf, &snap);

        // Assign exact flipped lattice coordinates: U[1] = (1, 1), U[4] = (1, 0) (swapped!).
        let u_coord: [I2; 6] = [[0, 0], [1, 1], [2, 0], [0, 1], [1, 0], [2, 1]];
        for (eid, &(a, b)) in fm.edges.iter().enumerate() {
            let ua = u_coord[a as usize];
            let ub = u_coord[b as usize];
            fm.d[eid] = [ub[0] - ua[0], ub[1] - ua[1]];
        }
        fm
    }

    #[test]
    fn flip_elimination_fixes_hand_built_flipped_configuration() {
        let mut fm = hand_built_flipped_grid();
        assert_eq!(fm.count_charged_faces(), 0);
        assert_eq!(fm.count_long_edges(), 0);
        assert_eq!(fm.count_flipped_faces(), 2, "must start with 2 flipped triangles");

        let st = eliminate_flips(&mut fm, 20, 12);
        assert_eq!(st.flipped_before, 2);
        assert_eq!(st.flipped_after, 0, "all flips must be eliminated: {st:?}");
        assert_eq!(fm.count_charged_faces(), 0, "Eq. 3 regularity must stay exact");
        assert_eq!(fm.count_long_edges(), 0, "|d|_inf <= 1 must stay exact");
        for f in 0..fm.tris.len() {
            assert!(fm.signed_area(f) >= 0, "face {f} still inverted");
        }
    }

    #[test]
    fn flip_elimination_reduces_flips_after_stage_a_on_sphere() {
        let m = icosphere(1.0, 3);
        let n = vertex_normals(&m);
        let snap = vec![Snap::None; m.n_verts()];
        let fs = crate::FeatureSet::default();
        let (cf, _) = crate::field::cross_field(&m, &fs, None, &Default::default()).unwrap();
        let q = vertex_orientation(&m, &n, &cf.directions(), &snap);
        let pf = position_field(&m, &n, &q, &snap, 0.3, &PosParams::default());
        let mut fm = FlowMesh::from_posfield(&m, &pf, &snap);
        let p = FlowParams::default();
        let _ = solve_integer_flow(&mut fm, &p);
        let _ = split_long_lattice_edges(&mut fm, p.max_subdiv_steps);
        assert_eq!(fm.count_charged_faces(), 0);
        assert_eq!(fm.count_long_edges(), 0);

        let st = eliminate_flips(&mut fm, p.flip_fix_iters, p.max_subdiv_steps);
        assert!(st.flipped_after <= st.flipped_before, "{st:?}");
        assert_eq!(fm.count_charged_faces(), 0, "regularity broke during flip elimination");
        assert_eq!(fm.count_long_edges(), 0, "long edges appeared during flip elimination");
    }

    #[test]
    fn cluster_move_fixes_zero_cluster_flipped_configuration() {
        // Same flipped 3x2 grid, except split vertex 4 into a 2-vertex d=(0,0) cluster {4, 6} sharing the flipped tris!
        // Single-vertex move on 4 alone is blocked by (4, 6) staying at (1, 0), whereas moving cluster {4, 6} fixes it.
        let pos = vec![
            [0.0, 0.0, 0.0], // 0
            [1.0, 0.0, 0.0], // 1
            [2.0, 0.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [1.0, 1.0, 0.0], // 4
            [2.0, 1.0, 0.0], // 5
            [1.0, 0.9, 0.0], // 6 (zero-offset partner of 4)
        ];
        // Replace [0, 1, 4] and [1, 5, 4] so 6 sits on the diagonal between 4 and 1!
        let tris = vec![
            [0, 1, 6],
            [0, 6, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 6],
            [6, 5, 4],
        ];
        let mesh = TriMesh::new(pos.clone(), tris);
        let pf = PosField {
            n: vec![[0.0, 0.0, 1.0]; 7],
            q: vec![[1.0, 0.0, 0.0]; 7],
            o: pos,
            scale: 1.0,
            rel: Vec::new(),
            levels: 1,
            seconds: 0.0,
        };
        let mut fm = FlowMesh::from_posfield(&mesh, &pf, &vec![Snap::None; 7]);
        // Cluster {4, 6} both sit at (1, 0), while v1 sits at (1, 1) -> flips [0, 1, 6] and [1, 5, 6].
        let u_coord: [I2; 7] = [[0, 0], [1, 1], [2, 0], [0, 1], [1, 0], [2, 1], [1, 0]];
        for (eid, &(a, b)) in fm.edges.iter().enumerate() {
            let ua = u_coord[a as usize];
            let ub = u_coord[b as usize];
            fm.d[eid] = [ub[0] - ua[0], ub[1] - ua[1]];
        }
        assert_eq!(fm.d[fm.edge_index[&ekey(4, 6)] as usize], [0, 0]);
        assert_eq!(fm.count_charged_faces(), 0);
        assert_eq!(fm.count_flipped_faces(), 2);

        let st = eliminate_flips(&mut fm, 20, 12);
        assert_eq!(st.flipped_after, 0, "cluster flip elimination must clear all flips: {st:?}");
        assert_eq!(fm.count_charged_faces(), 0);
        assert_eq!(fm.count_long_edges(), 0);
    }
}
