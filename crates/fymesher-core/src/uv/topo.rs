//! Face adjacency of the unwrapper: positions welded by exact equality (a glTF input split at old UV seams is
//! one surface again), an edge joins two faces only when exactly two faces use it with opposite directions
//! (non-manifold and inconsistently oriented edges become seams).

use crate::math::{cross, dist, norm, scale, sub, V3};
use crate::mesh::TriMesh;
use std::collections::HashMap;

/// No neighbour across this edge.
pub(crate) const NONE: u32 = u32::MAX;

pub(crate) struct Topo {
    /// welded vertex ids per face
    pub vid: Vec<[u32; 3]>,
    /// welded positions
    pub pos: Vec<V3>,
    /// unit face normals (zero for degenerate faces)
    pub normal: Vec<V3>,
    pub area: Vec<f64>,
    /// neighbour face across edge k (corner k -> k+1), or [`NONE`]
    pub adj: Vec<[u32; 3]>,
    /// length of edge k
    pub elen: Vec<[f64; 3]>,
    pub centroid: Vec<V3>,
}

impl Topo {
    pub fn n_faces(&self) -> usize {
        self.vid.len()
    }

    pub fn build(m: &TriMesh) -> Topo {
        let mut map: HashMap<[u64; 3], u32> = HashMap::with_capacity(m.positions.len());
        let mut pos: Vec<V3> = Vec::new();
        let remap: Vec<u32> = m
            .positions
            .iter()
            .map(|p| {
                // -0.0 and 0.0 are the same point
                let k = p.map(|x| if x == 0.0 { 0u64 } else { x.to_bits() });
                *map.entry(k).or_insert_with(|| {
                    pos.push(*p);
                    (pos.len() - 1) as u32
                })
            })
            .collect();
        let vid: Vec<[u32; 3]> = m.triangles.iter().map(|t| t.map(|v| remap[v as usize])).collect();
        let nf = vid.len();
        let mut normal = Vec::with_capacity(nf);
        let mut area = Vec::with_capacity(nf);
        let mut elen = Vec::with_capacity(nf);
        let mut centroid = Vec::with_capacity(nf);
        for t in &vid {
            let [a, b, c] = t.map(|v| pos[v as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let l = norm(n);
            area.push(0.5 * l);
            normal.push(if l > 0.0 && l.is_finite() { scale(n, 1.0 / l) } else { [0.0; 3] });
            elen.push([dist(a, b), dist(b, c), dist(c, a)]);
            centroid.push([(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]);
        }
        // undirected edge -> half-edges (face, k)
        let mut edges: HashMap<(u32, u32), Vec<(u32, u8)>> = HashMap::with_capacity(3 * nf / 2 + 1);
        for (f, t) in vid.iter().enumerate() {
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                continue; // index-degenerate face: no neighbours
            }
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edges.entry((a.min(b), a.max(b))).or_default().push((f as u32, k as u8));
            }
        }
        let mut adj = vec![[NONE; 3]; nf];
        for hs in edges.values() {
            if hs.len() != 2 {
                continue;
            }
            let ((f, k), (g, j)) = (hs[0], hs[1]);
            if f == g {
                continue;
            }
            let (tf, tg) = (vid[f as usize], vid[g as usize]);
            // opposite directions = consistent orientation
            if tf[k as usize] == tg[(j as usize + 1) % 3] && tf[(k as usize + 1) % 3] == tg[j as usize] {
                adj[f as usize][k as usize] = g;
                adj[g as usize][j as usize] = f;
            }
        }
        Topo { vid, pos, normal, area, adj, elen, centroid }
    }

    /// FYM-UV7 (`wrap.on` only): joins faces across singular edges (used by more than two faces, e.g. two coincident
    /// sheets or duplicated triangles), as the "cutting" step of Guéziec, Taubin, Lazarus, Horn 2001, "Cutting and
    /// Stitching: Converting Sets of Polygons to Manifold Surfaces" (IEEE TVCG 7(2)), which splits the mesh at singular
    /// edges into manifold pieces: here the half-edges of such an edge are paired (opposite directions = consistent
    /// orientation, two different faces not already neighbours), flattest continuation first (largest normal dot
    /// product, ties by face ids), so each sheet is one surface again. Positions and triangles are not changed.
    /// Deterministic (edges in vertex-id order). Returns the number of pairs made.
    pub(crate) fn pair_singular(&mut self) -> usize {
        let mut edges: HashMap<(u32, u32), Vec<(u32, u8)>> = HashMap::new();
        for (f, t) in self.vid.iter().enumerate() {
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edges.entry((a.min(b), a.max(b))).or_default().push((f as u32, k as u8));
            }
        }
        let mut keys: Vec<(u32, u32)> = edges.iter().filter(|(_, hs)| hs.len() > 2).map(|(k, _)| *k).collect();
        keys.sort_unstable();
        let mut made = 0;
        for key in keys {
            let hs = &edges[&key];
            let mut cand: Vec<(f64, u32, u8, u32, u8)> = Vec::new();
            for (i, &(f, k)) in hs.iter().enumerate() {
                for &(g, j) in &hs[i + 1..] {
                    if f == g {
                        continue;
                    }
                    let (tf, tg) = (self.vid[f as usize], self.vid[g as usize]);
                    if !(tf[k as usize] == tg[(j as usize + 1) % 3] && tf[(k as usize + 1) % 3] == tg[j as usize]) {
                        continue;
                    }
                    let (nf, ng) = (self.normal[f as usize], self.normal[g as usize]);
                    let d = if nf == [0.0; 3] || ng == [0.0; 3] { -2.0 } else { crate::math::dot(nf, ng) };
                    cand.push((d, f, k, g, j));
                }
            }
            cand.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.3).cmp(&(y.1, y.3))));
            for (_, f, k, g, j) in cand {
                if self.adj[f as usize][k as usize] != NONE || self.adj[g as usize][j as usize] != NONE {
                    continue;
                }
                if self.adj[f as usize].contains(&g) {
                    continue;
                }
                self.adj[f as usize][k as usize] = g;
                self.adj[g as usize][j as usize] = f;
                made += 1;
            }
        }
        made
    }
}
