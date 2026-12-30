//! Half-edge connectivity over a triangle mesh, plus a non-failing topology report.
//!
//! Half-edge `h` of face `f` is `3f + i`, running from `tri[f][i]` to `tri[f][(i+1)%3]`, so `next`/`prev`
//! are arithmetic and only `twin` is stored. Our inputs (voxel-remeshed, AI-generated, 1-31 M triangles,
//! double shells) are often non-manifold, so construction reports problems instead of guessing.

use crate::mesh::TriMesh;
use std::collections::HashMap;

pub const INVALID: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct HalfEdgeMesh {
    /// Target vertex of each half-edge.
    pub he_vert: Vec<u32>,
    /// Opposite half-edge or INVALID on a boundary.
    pub he_twin: Vec<u32>,
    /// One outgoing half-edge per vertex (a boundary one if the vertex is on a boundary), INVALID if isolated.
    pub vert_he: Vec<u32>,
}

impl HalfEdgeMesh {
    /// Build connectivity. Fails on a non-manifold edge (3+ faces) or inconsistent orientation.
    pub fn from_mesh(m: &TriMesh) -> crate::Result<Self> {
        let nf = m.n_faces();
        let mut he_vert = vec![0u32; 3 * nf];
        let mut he_twin = vec![INVALID; 3 * nf];
        let mut vert_he = vec![INVALID; m.n_verts()];
        if let Some(bad) = m.triangles.iter().flatten().find(|&&v| v as usize >= m.n_verts()) {
            return Err(crate::Error::Topology(format!(
                "triangle references vertex {bad} but the mesh has {} vertices",
                m.n_verts()
            )));
        }
        let mut dir: HashMap<(u32, u32), u32> = HashMap::with_capacity(3 * nf);
        for (f, t) in m.triangles.iter().enumerate() {
            for i in 0..3 {
                let h = (3 * f + i) as u32;
                let (a, b) = (t[i], t[(i + 1) % 3]);
                he_vert[h as usize] = b;
                if dir.insert((a, b), h).is_some() {
                    return Err(crate::Error::Topology(format!(
                        "directed edge ({a},{b}) used twice: non-manifold edge or flipped face"
                    )));
                }
                if vert_he[a as usize] == INVALID {
                    vert_he[a as usize] = h;
                }
            }
        }
        for (&(a, b), &h) in &dir {
            if let Some(&g) = dir.get(&(b, a)) {
                he_twin[h as usize] = g;
            }
        }
        let mut hm = HalfEdgeMesh { he_vert, he_twin, vert_he };
        // Prefer a boundary outgoing half-edge for boundary vertices (so a CCW walk covers the whole fan).
        for h in 0..hm.he_vert.len() as u32 {
            if hm.he_twin[h as usize] == INVALID {
                let a = hm.source(h);
                hm.vert_he[a as usize] = h;
            }
        }
        Ok(hm)
    }
    #[inline]
    pub fn next(&self, h: u32) -> u32 {
        3 * (h / 3) + (h + 1) % 3
    }
    #[inline]
    pub fn prev(&self, h: u32) -> u32 {
        3 * (h / 3) + (h + 2) % 3
    }
    #[inline]
    pub fn face(&self, h: u32) -> u32 {
        h / 3
    }
    #[inline]
    pub fn source(&self, h: u32) -> u32 {
        self.he_vert[self.prev(h) as usize]
    }
    #[inline]
    pub fn target(&self, h: u32) -> u32 {
        self.he_vert[h as usize]
    }
    #[inline]
    pub fn is_boundary(&self, h: u32) -> bool {
        self.he_twin[h as usize] == INVALID
    }
    /// Outgoing half-edges of `v`, rotating via twin(prev(h)). Handles boundary fans if vert_he is a boundary edge.
    pub fn outgoing(&self, v: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let start = self.vert_he[v as usize];
        if start == INVALID {
            return out;
        }
        let mut h = start;
        loop {
            out.push(h);
            let t = self.he_twin[self.prev(h) as usize];
            if t == INVALID || t == start {
                break;
            }
            h = t;
            if out.len() > 4096 {
                break; // corrupted / non-manifold vertex guard
            }
        }
        out
    }
    pub fn valence(&self, v: u32) -> usize {
        let out = self.outgoing(v);
        if out.is_empty() {
            return 0;
        }
        // On a boundary fan the last face contributes one extra neighbour (the incoming boundary edge's source).
        let last = *out.last().unwrap();
        if self.he_twin[self.prev(last) as usize] == INVALID {
            out.len() + 1
        } else {
            out.len()
        }
    }
    pub fn is_boundary_vertex(&self, v: u32) -> bool {
        let h = self.vert_he[v as usize];
        h != INVALID && self.is_boundary(h)
    }
}

/// What is wrong (or right) with a mesh's topology. Never fails.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct TopologyReport {
    pub vertices: usize,
    pub faces: usize,
    pub edges: usize,
    pub boundary_edges: usize,
    /// Edges with 3+ incident faces (stacked shells glued at an edge, zero-thickness fins).
    pub nonmanifold_edges: usize,
    /// Manifold edges whose two faces traverse it in the same direction (a flipped face).
    pub inconsistent_edges: usize,
    pub degenerate_faces: usize,
    pub isolated_vertices: usize,
    /// Edge-connected face components (a double shell is usually 2+ components).
    pub components: usize,
    /// V - E + F.
    pub euler: i64,
    pub closed_manifold: bool,
}

pub fn topology_report(m: &TriMesh) -> TopologyReport {
    // CSR edge table (M1): sorted half-edge records instead of a HashMap with a Vec per edge
    let et = crate::edges::EdgeTable::build(&m.triangles);
    let c = crate::edges::edge_counts(&m.triangles, &et);
    let degenerate = m.triangles.iter().filter(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]).count();
    let good = |f: usize| {
        let t = m.triangles[f];
        t[0] != t[1] && t[1] != t[2] && t[0] != t[2]
    };
    let (_lab, sizes) = crate::edges::face_components(&m.triangles, &et, good);
    let mut used = vec![false; m.n_verts()];
    for t in m.triangles.iter().filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]) {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let isolated = used.iter().filter(|u| !**u).count();
    let v = m.n_verts() - isolated;
    let f = m.n_faces() - degenerate;
    TopologyReport {
        vertices: m.n_verts(),
        faces: m.n_faces(),
        edges: c.edges,
        boundary_edges: c.boundary,
        nonmanifold_edges: c.nonmanifold,
        inconsistent_edges: c.inconsistent,
        degenerate_faces: degenerate,
        isolated_vertices: isolated,
        components: sizes.len(),
        euler: v as i64 - c.edges as i64 + f as i64,
        closed_manifold: c.boundary == 0 && c.nonmanifold == 0 && c.inconsistent == 0 && degenerate == 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::*;

    #[test]
    fn cube_and_sphere_are_closed_genus0() {
        for m in [cube(), icosphere(1.0, 2)] {
            let r = topology_report(&m);
            assert!(r.closed_manifold, "{r:?}");
            assert_eq!(r.euler, 2);
            assert_eq!(r.components, 1);
            let he = HalfEdgeMesh::from_mesh(&m).unwrap();
            assert!(he.he_twin.iter().all(|&t| t != INVALID));
        }
    }

    #[test]
    fn out_of_range_vertex_index_is_an_error_not_a_panic() {
        let mut m = cube();
        let n = m.n_verts() as u32;
        m.triangles[0][1] = n + 7;
        assert!(HalfEdgeMesh::from_mesh(&m).is_err());
    }

    #[test]
    fn icosphere_valences() {
        let m = icosphere(1.0, 2);
        let he = HalfEdgeMesh::from_mesh(&m).unwrap();
        let v5 = (0..m.n_verts() as u32).filter(|&v| he.valence(v) == 5).count();
        let v6 = (0..m.n_verts() as u32).filter(|&v| he.valence(v) == 6).count();
        assert_eq!(v5, 12);
        assert_eq!(v5 + v6, m.n_verts());
    }

    #[test]
    fn grid_boundary() {
        let m = grid(4);
        let r = topology_report(&m);
        assert_eq!(r.boundary_edges, 16);
        assert_eq!(r.euler, 1);
        let he = HalfEdgeMesh::from_mesh(&m).unwrap();
        assert!(he.is_boundary_vertex(0));
        assert_eq!(he.valence(0), 3); // corner with a diagonal: (1,0), (1,1), (0,1)
        assert!(!he.is_boundary_vertex(6));
        assert_eq!(he.valence(6), 6);
    }

    #[test]
    fn nonmanifold_and_double_shell_reported() {
        // three triangles on one edge
        let m = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        );
        let r = topology_report(&m);
        assert_eq!(r.nonmanifold_edges, 1);
        assert!(HalfEdgeMesh::from_mesh(&m).is_err());
        // two disjoint spheres = a double shell
        let mut a = icosphere(1.0, 1);
        let b = icosphere(0.9, 1);
        let off = a.n_verts() as u32;
        a.positions.extend(b.positions);
        a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        let r = topology_report(&a);
        assert_eq!(r.components, 2);
        assert_eq!(r.euler, 4);
    }
}
