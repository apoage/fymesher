//! Sharp-feature detection: dihedral-angle creases + open boundaries, classified per vertex.
//!
//! M0 is the classic dihedral threshold. Voxel-remeshed inputs round every crease over 1-3 voxels, so a
//! single-edge dihedral test under-detects there; M1 adds normal-voting / multi-ring tests (docs/DESIGN.md §features).

use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum VertexKind {
    /// No feature edge: free to move tangentially.
    Smooth,
    /// Exactly two feature edges: slides along the feature line.
    Feature,
    /// One or 3+ feature edges (a corner, a line end): pinned.
    Corner,
}

#[derive(Clone, Debug, Default)]
pub struct FeatureSet {
    /// Sorted vertex pairs.
    pub edges: HashSet<(u32, u32)>,
    pub kinds: Vec<VertexKind>,
}

impl FeatureSet {
    pub fn is_feature(&self, a: u32, b: u32) -> bool {
        self.edges.contains(&ekey(a, b))
    }
    pub fn n_corners(&self) -> usize {
        self.kinds.iter().filter(|k| **k == VertexKind::Corner).count()
    }
    /// Recompute vertex kinds from the edge set and promote a degree-2 vertex to `Corner` when its
    /// two feature edges turn by more than `turn_deg` (the corner of a square boundary, a box lid's corner).
    pub fn classify_with_turn(&mut self, positions: &[V3], turn_deg: f64) {
        self.classify(positions.len());
        let cos_t = turn_deg.to_radians().cos();
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); positions.len()];
        for &(a, b) in &self.edges {
            if self.kinds[a as usize] == VertexKind::Feature {
                nb[a as usize].push(b);
            }
            if self.kinds[b as usize] == VertexKind::Feature {
                nb[b as usize].push(a);
            }
        }
        for (v, n) in nb.iter().enumerate() {
            if n.len() == 2 {
                let p = positions[v];
                let d0 = normalize(sub(p, positions[n[0] as usize]));
                let d1 = normalize(sub(positions[n[1] as usize], p));
                if dot(d0, d1) < cos_t {
                    self.kinds[v] = VertexKind::Corner;
                }
            }
        }
    }
    /// Recompute vertex kinds from the edge set (degree only).
    pub fn classify(&mut self, n_verts: usize) {
        let mut deg = vec![0u32; n_verts];
        for &(a, b) in &self.edges {
            deg[a as usize] += 1;
            deg[b as usize] += 1;
        }
        self.kinds = deg
            .iter()
            .map(|&d| match d {
                0 => VertexKind::Smooth,
                2 => VertexKind::Feature,
                _ => VertexKind::Corner,
            })
            .collect();
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only: number of `detect_features` calls on this thread that took the HashMap fallback.
    static FALLBACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Test-only: work of `bridge_gaps`' own-stretch walks on this thread: (vertex expansions, vertices reached).
    static STRETCH_WORK: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// Feature edges = edges whose dihedral angle (between face normals) exceeds `angle_deg`,
/// plus boundary edges, plus non-manifold edges (kept so the remesher never smears them).
///
/// Cost note: one triangle with a repeated index (a degenerate face) sends the whole call to the legacy
/// `HashMap<edge, Vec<face>>` path (`detect_features_map`), i.e. the old memory footprint. The CLI and Python
/// always weld first (welding drops such faces), so this only affects library callers on unwelded meshes.
pub fn detect_features(m: &TriMesh, angle_deg: f64) -> FeatureSet {
    // The EdgeTable skips degenerate triangles (repeated index) while the legacy map counted their edges; keep the
    // legacy path for such meshes so the edge set stays identical.
    if m.triangles.iter().any(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
        #[cfg(test)]
        FALLBACKS.with(|c| c.set(c.get() + 1));
        return detect_features_map(m, angle_deg);
    }
    let cos_t = angle_deg.to_radians().cos();
    let normals: Vec<V3> = (0..m.n_faces()).map(|f| m.face_normal(f)).collect();
    // CSR edges: the faces of an edge are in ascending face order, like the legacy map's push order.
    let et = crate::edges::EdgeTable::build(&m.triangles);
    let mut fs = FeatureSet::default();
    for e in 0..et.len() {
        let inc = et.incidences(e);
        let sharp = match inc.len() {
            2 => dot(normals[(inc[0] >> 2) as usize], normals[(inc[1] >> 2) as usize]) < cos_t,
            _ => true,
        };
        if sharp {
            fs.edges.insert(crate::edges::unkey(et.keys[e]));
        }
    }
    drop(et);
    fs.classify_with_turn(&m.positions, angle_deg);
    fs
}

/// The M0 `HashMap<edge, Vec<face>>` detector: fallback for meshes with degenerate triangles, and the test oracle.
fn detect_features_map(m: &TriMesh, angle_deg: f64) -> FeatureSet {
    let cos_t = angle_deg.to_radians().cos();
    let normals: Vec<V3> = (0..m.n_faces()).map(|f| m.face_normal(f)).collect();
    let mut emap: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity(3 * m.n_faces() / 2);
    for (f, t) in m.triangles.iter().enumerate() {
        for i in 0..3 {
            emap.entry(ekey(t[i], t[(i + 1) % 3])).or_default().push(f as u32);
        }
    }
    let mut fs = FeatureSet::default();
    for (e, fl) in emap {
        let sharp = match fl.len() {
            2 => dot(normals[fl[0] as usize], normals[fl[1] as usize]) < cos_t,
            _ => true,
        };
        if sharp {
            fs.edges.insert(e);
        }
    }
    fs.classify_with_turn(&m.positions, angle_deg);
    fs
}

/// Total length of feature edges (a cheap invariant: remeshing must not change it on a CAD-like part).
pub fn feature_length(m: &TriMesh, fs: &FeatureSet) -> f64 {
    // sorted edge order: f64 addition is not associative, so hash-set order would change the last bits run to run
    let mut e: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
    e.sort_unstable();
    e.iter().map(|&(a, b)| dist(m.positions[a as usize], m.positions[b as usize])).sum()
}

/// [`feature_length`] / sqrt(area): a scale-free measure of how much crease a surface has. Unlike the share of
/// feature EDGES it does not change when the same surface is tessellated more finely (FYM-FIX306). Boundary and
/// non-manifold edges count, as in [`detect_features`]. 0 for a mesh without area.
pub fn feature_length_per_sqrt_area(m: &TriMesh, fs: &FeatureSet) -> f64 {
    let area = m.area();
    if area > 0.0 {
        feature_length(m, fs) / area.sqrt()
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::*;
    const GOLDEN_N: usize = 2668;
    const GOLDEN_H: u64 = 0xbfb481f5c40f9255;
    #[test]
    fn cube_has_12_creases_8_corners() {
        let m = cube();
        let fs = detect_features(&m, 30.0);
        assert_eq!(fs.edges.len(), 12); // the 6 face diagonals are flat
        assert_eq!(fs.n_corners(), 8);
        assert!((feature_length(&m, &fs) - 12.0).abs() < 1e-12);
    }
    /// 1 -> 4 midpoint subdivision: the same surface, four times the triangles.
    fn midpoint_subdivide(m: &TriMesh) -> TriMesh {
        let mut out = m.clone();
        out.triangles.clear();
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &m.triangles {
            let h: [u32; 3] = std::array::from_fn(|i| {
                let (a, b) = ekey(t[i], t[(i + 1) % 3]);
                *mid.entry((a, b)).or_insert_with(|| {
                    let (p, q) = (m.positions[a as usize], m.positions[b as usize]);
                    out.positions.push([(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0, (p[2] + q[2]) / 2.0]);
                    out.positions.len() as u32 - 1
                })
            });
            out.triangles.extend([[t[0], h[0], h[2]], [h[0], t[1], h[1]], [h[2], h[1], t[2]], [h[0], h[1], h[2]]]);
        }
        out
    }

    #[test]
    fn crease_length_per_sqrt_area_ignores_tessellation() {
        // unit cube: twelve edges of length 1 over an area of 6
        let want = 12.0 / 6f64.sqrt();
        let mut m = cube();
        for level in 0..=3 {
            let got = feature_length_per_sqrt_area(&m, &detect_features(&m, 35.0));
            assert!((got - want).abs() < 1e-12, "level {level}: {got} != {want}");
            m = midpoint_subdivide(&m);
        }
        assert_eq!(feature_length_per_sqrt_area(&TriMesh::default(), &FeatureSet::default()), 0.0);
    }

    /// Oracle: CSR path == HashMap path; `csr` cases must NOT take the fallback (else the comparison is vacuous).
    fn assert_oracle(m: &TriMesh, csr: bool) {
        for ang in [0.0, 5.0, 30.0, 80.0] {
            let before = FALLBACKS.with(|c| c.get());
            let a = detect_features(m, ang);
            let took = FALLBACKS.with(|c| c.get()) - before;
            assert_eq!(took == 0, csr, "fallback use (angle {ang})");
            let b = detect_features_map(m, ang);
            assert_eq!(a.edges, b.edges, "edges at angle {ang}");
            assert_eq!(a.kinds, b.kinds, "kinds at angle {ang}");
        }
    }
    fn nondegenerate(m: &TriMesh) -> bool {
        !m.triangles.iter().any(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2])
    }
    #[test]
    fn csr_dihedral_matches_map_oracle() {
        let mut meshes = vec![cube(), grid(5), icosphere(1.0, 2)];
        // real non-manifold fins: a 3rd face on the diagonal 0-2 and a 3rd + 4th face on edge 0-1
        let mut nm = cube();
        nm.positions.push([0.0, 0.0, -1.0]);
        nm.positions.push([0.2, -1.0, -0.7]);
        nm.triangles.push([0, 2, 8]);
        nm.triangles.push([1, 0, 9]);
        nm.triangles.push([0, 1, 9]);
        let et = crate::edges::EdgeTable::build(&nm.triangles);
        assert!((0..et.len()).any(|e| et.degree(e) == 3), "no 3-face edge");
        assert!((0..et.len()).any(|e| et.degree(e) >= 4), "no 4-face edge");
        meshes.push(nm);
        // flipped faces
        let mut fl = icosphere(1.0, 2);
        for i in (0..fl.triangles.len()).step_by(7) {
            fl.triangles[i].swap(1, 2);
        }
        meshes.push(fl);
        // cube + duplicated face (same and reversed winding) + isolated vertex
        let mut d = cube();
        let t3 = d.triangles[3];
        d.triangles.push(t3);
        d.triangles.push([t3[0], t3[2], t3[1]]);
        d.positions.push([5.0, 5.0, 5.0]);
        meshes.push(d);
        // sparse vertex ids: v -> 3v + 5, unused positions in between
        let g = icosphere(1.0, 2);
        let mut sp = TriMesh::new(vec![[0.0; 3]; 3 * g.positions.len() + 6], Vec::new());
        for (v, &p) in g.positions.iter().enumerate() {
            sp.positions[3 * v + 5] = p;
        }
        sp.triangles = g.triangles.iter().map(|t| [3 * t[0] + 5, 3 * t[1] + 5, 3 * t[2] + 5]).collect();
        meshes.push(sp);
        // zero-area face with distinct ids (kept by both paths)
        let mut z = grid(4);
        let n = z.positions.len() as u32;
        z.positions.extend([[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [12.0, 0.0, 0.0]]);
        z.triangles.push([n, n + 1, n + 2]);
        meshes.push(z);
        for m in &meshes {
            assert!(nondegenerate(m));
            assert_oracle(m, true);
        }
        // degenerate (repeated index) faces take the documented fallback
        for bad in [[0, 0, 1], [0, 1, 0], [1, 0, 0]] {
            let mut dg = grid(4);
            dg.triangles.push(bad);
            assert_oracle(&dg, false);
        }
    }
    /// Seeded box fixture shaped like the accept.sh box: an n x n grid per side on [-1, 1]^3, consistent diagonals,
    /// welded cube-edge vertices, outward winding, seeded coordinate noise, seeded holes, plus an inner 0.97 shell.
    fn seeded_box(n: usize, noise: f64, holes: f64) -> TriMesh {
        let mut st = 0x2545F4914F6CDD1Du64;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut idx: HashMap<[usize; 3], u32> = HashMap::new();
        let mut pos: Vec<V3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        for axis in 0..3 {
            for side in [0, n] {
                let mut vid = |a: usize, b: usize| -> u32 {
                    let mut c = [0; 3];
                    c[axis] = side;
                    c[(axis + 1) % 3] = a;
                    c[(axis + 2) % 3] = b;
                    *idx.entry(c).or_insert_with(|| {
                        pos.push(c.map(|k| 2.0 * k as f64 / n as f64 - 1.0 + noise * (rnd() - 0.5)));
                        (pos.len() - 1) as u32
                    })
                };
                for i in 0..n {
                    for j in 0..n {
                        let (a, b, c, d) = (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1));
                        tris.extend([[a, b, c], [a, c, d]]);
                    }
                }
            }
        }
        let mut tris: Vec<[u32; 3]> = tris.into_iter().filter(|_| rnd() >= holes).collect();
        let (n0, nv0) = (tris.len(), pos.len());
        for k in 0..n0 {
            let t = tris[k];
            tris.push(t.map(|x| x + nv0 as u32));
        }
        for k in 0..nv0 {
            pos.push(scale(pos[k], 0.97));
        }
        let mut m = TriMesh::new(pos, tris);
        // orient every face outward
        for f in 0..m.n_faces() {
            let (a, b, c) = m.tri(f);
            if dot(cross(sub(b, a), sub(c, a)), add(add(a, b), c)) < 0.0 {
                m.triangles[f].swap(1, 2);
            }
        }
        m
    }
    /// The own-stretch walk of `bridge_gaps` must expand a vertex at most once per walk, and the total work must stay
    /// linear in faces. The noise amplitude shrinks as 1/n, so noise / edge length stays fixed and the feature graph
    /// stays dense and cyclic (the regime of the 30.72 M box); a label-correcting stack walk expands vertices of such
    /// a graph many times over.
    #[test]
    fn bridge_gaps_stretch_walk_expands_each_vertex_once() {
        for n in [24, 48, 96] {
            let m = seeded_box(n, 1.6 / n as f64, 0.0);
            STRETCH_WORK.with(|c| c.set((0, 0)));
            // bridge radius r = 10 edge lengths (the default 1 % of the diagonal is 28 edges on the 30.72 M box)
            let p = VotingParams { bridge_rel: 20.0 / (n as f64 * m.bbox_diag()), ..Default::default() };
            detect_features_voting(&m, &p, None);
            let (expanded, reached) = STRETCH_WORK.with(|c| c.get());
            assert!(reached > 0, "no walk ran (vacuous)");
            assert!(expanded <= reached, "n {n}: {expanded} expansions for {reached} reached vertices");
            // r is fixed in edge lengths, so one walk's stretch has bounded size and the total work is linear in faces
            assert!(expanded <= 20 * m.n_faces() as u64, "n {n}: {expanded} expansions for {} faces", m.n_faces());
        }
    }
    #[test]
    fn ve_rows_ascend_edge_order() {
        let m = seeded_box(6, 0.0, 0.0);
        let et = crate::edges::EdgeTable::build(&m.triangles);
        let ends: Vec<(u32, u32)> = et.keys.iter().map(|&k| crate::edges::unkey(k)).collect();
        let ve = vertex_edges(m.n_verts(), &ends);
        let mut tot = 0;
        for v in 0..m.n_verts() {
            let row = &ve[v];
            tot += row.len();
            assert!(row.windows(2).all(|w| w[0] < w[1]), "row {v} not ascending");
            assert!(row.iter().all(|&e| ends[e as usize].0 as usize == v || ends[e as usize].1 as usize == v));
        }
        assert_eq!(tot, 2 * ends.len());
    }
    /// Regression pin of the end-to-end voting output on a seeded, holed, double-shell box (the `ve` order itself
    /// is pinned by `ve_rows_ascend_edge_order`; this fixture's output happens not to change under a reversed `ve`).
    #[test]
    fn voting_golden_on_seeded_box() {
        let m = seeded_box(40, 0.002, 0.005);
        let fs = detect_features_voting(&m, &VotingParams::default(), None);
        let mut e: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
        e.sort_unstable();
        let mut h = 0xcbf29ce484222325u64;
        for (a, b) in &e {
            for x in [*a, *b] {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
        }
        eprintln!("GOLDEN n={} hash={h:#x}", e.len());
        assert_eq!((e.len(), h), (GOLDEN_N, GOLDEN_H));
    }
    #[test]
    fn csr_rows_keep_push_order() {
        let c = Csr::build(4, |push| {
            for (r, x) in [(2usize, 9u32), (0, 1), (2, 5), (0, 3), (3, 7)] {
                push(r, x);
            }
        });
        assert_eq!(&c[0], &[1, 3]);
        assert!(c[1].is_empty());
        assert_eq!(&c[2], &[9, 5]);
        assert_eq!(&c[3], &[7]);
    }
    #[test]
    fn sphere_has_no_creases_grid_has_boundary() {
        assert!(detect_features(&icosphere(1.0, 3), 30.0).edges.is_empty());
        let g = grid(3);
        let fs = detect_features(&g, 30.0);
        assert_eq!(fs.edges.len(), 12);
        assert_eq!(fs.n_corners(), 4); // the square's corners turn by 90 degrees
    }
}

// ------------------------------------------------------------------------------------------------ M1: voting
/// Parameters of the M1 feature detector (multi-ring voting + hysteresis + chain filter).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VotingParams {
    /// Seed threshold on the multi-ring crease strength (degrees).
    pub angle_hi: f64,
    /// Continuation threshold (degrees): a chain grows through edges at least this strong.
    pub angle_lo: f64,
    /// Neighbourhood radius in vertex rings around the edge.
    pub rings: usize,
    /// Drop feature chains shorter than this fraction of the bounding-box diagonal.
    pub min_chain_rel: f64,
    /// Non-maximum suppression across the crease (rounded creases give a band of strong edges).
    pub nms: bool,
    /// M2: bridge the gaps NMS leaves: from each chain end, a shortest path (<= bridge_rel x diagonal) through edges
    /// with strength >= `bridge_deg` to another chain (not the end's own stretch). 0 = off (M1 behaviour).
    pub bridge_rel: f64,
    pub bridge_deg: f64,
    /// M2: prune spurs: a dangling branch shorter than spur_rel x diagonal that hangs off a junction. 0 = off.
    pub spur_rel: f64,
    /// M2: strength = max over the scales 0..=rings (see `crease_strength_ms`); false = M1 (rings only).
    pub multiscale: bool,
    /// M2: a chain (connected component) also needs at least this many edges (the single diagonals that point into
    /// a box corner: their rings see the corner's three planes). 0 = off.
    pub min_chain_edges: usize,
}

impl Default for VotingParams {
    fn default() -> Self {
        VotingParams { angle_hi: 35.0, angle_lo: 20.0, rings: 2, min_chain_rel: 0.02, nms: true, bridge_rel: 0.01, bridge_deg: 20.0, spur_rel: 0.01, multiscale: true, min_chain_edges: 3 }
    }
}

impl VotingParams {
    /// The M1 detector exactly (no bridging, no spur pruning): kept for ablations.
    pub fn m1() -> Self {
        VotingParams { bridge_rel: 0.0, spur_rel: 0.0, multiscale: false, min_chain_edges: 0, ..Default::default() }
    }
}

/// Multi-ring crease strength per undirected edge (same order as `edges::EdgeTable::build(&m.triangles)`).
/// For edge e with faces f1, f2: the faces within `rings` vertex rings of e's endpoints are split by the side
/// of the plane through e (spanned by e and the mean normal of f1, f2) their centroid lies on; strength =
/// angle between the area-weighted mean normals of the two sides. On a crease rounded over 1-3 voxels the
/// single-edge dihedral is small, but the two sides' mean normals still differ by the crease angle.
pub fn crease_strength(m: &TriMesh, et: &crate::edges::EdgeTable, rings: usize) -> Vec<f64> {
    crease_strength_ms(m, et, rings, false)
}

/// `multiscale` (M2): the strength is the maximum over the scales 0..=rings, where scale 0 is the edge's own dihedral
/// and scale r the side-split test over r vertex rings. One fixed ring count fails both ways on a QEM working copy:
/// a narrow feature (the barrel's chime, a bung's rim: 2-12 mm) is diluted when the rings reach past it, and a rounded
/// crease is missed when they do not reach across it (V-FYMESHER-M1 item 3, "topological 2-ring dilution on QEM tris").
pub fn crease_strength_ms(m: &TriMesh, et: &crate::edges::EdgeTable, rings: usize, multiscale: bool) -> Vec<f64> {
    use rayon::prelude::*;
    let nf = m.n_faces();
    let fnr: Vec<V3> = (0..nf).map(|f| tri_normal_raw_of(m, f)).collect();
    let cen: Vec<V3> = (0..nf)
        .map(|f| {
            let (a, b, c) = m.tri(f);
            scale(add(add(a, b), c), 1.0 / 3.0)
        })
        .collect();
    let vf = Csr::build(m.n_verts(), |push| {
        for (f, t) in m.triangles.iter().enumerate() {
            for &v in t {
                push(v as usize, f as u32);
            }
        }
    });
    (0..et.len())
        .into_par_iter()
        .map(|e| {
            let s = et.incidences(e);
            if s.len() != 2 {
                return 180.0;
            }
            let (f1, f2) = ((s[0] >> 2) as usize, (s[1] >> 2) as usize);
            let (a, b) = crate::edges::unkey(et.keys[e]);
            let (pa, pb) = (m.positions[a as usize], m.positions[b as usize]);
            let dir = normalize(sub(pb, pa));
            let navg = normalize(add(normalize(fnr[f1]), normalize(fnr[f2])));
            let mut u = normalize(cross(dir, navg));
            // u points into f1's side
            if dot(sub(cen[f1], pa), u) < 0.0 {
                u = scale(u, -1.0);
            }
            let mid_ = mid(pa, pb);
            let side_split = |faces: &[u32]| -> f64 {
                let (mut n1, mut n2) = ([0.0; 3], [0.0; 3]);
                for &f in faces {
                    let side = dot(sub(cen[f as usize], mid_), u);
                    if side > 0.0 {
                        n1 = add(n1, fnr[f as usize]);
                    } else if side < 0.0 {
                        n2 = add(n2, fnr[f as usize]);
                    }
                }
                let (n1, n2) = (normalize(n1), normalize(n2));
                if norm(n1) == 0.0 || norm(n2) == 0.0 {
                    return 0.0;
                }
                dot(n1, n2).clamp(-1.0, 1.0).acos().to_degrees()
            };
            let mut best: f64 = if multiscale {
                dot(normalize(fnr[f1]), normalize(fnr[f2])).clamp(-1.0, 1.0).acos().to_degrees()
            } else {
                0.0
            };
            // gather faces within `rings` vertex rings
            let mut verts = vec![a, b];
            let mut faces: Vec<u32> = Vec::new();
            let nr = rings.max(1);
            for r in 0..nr {
                let mut nv = Vec::new();
                for &v in &verts {
                    for &f in &vf[v as usize] {
                        faces.push(f);
                        nv.extend(m.triangles[f as usize]);
                    }
                }
                nv.sort_unstable();
                nv.dedup();
                verts = nv;
                faces.sort_unstable();
                faces.dedup();
                if multiscale || r + 1 == nr {
                    best = best.max(side_split(&faces));
                }
            }
            best
        })
        .collect()
}


/// Compressed rows: `row(i)` = the u32 items of row i, in push order (a stable counting sort).
struct Csr {
    off: Vec<u32>,
    data: Vec<u32>,
}
impl Csr {
    /// `pairs(push)` calls `push(row, item)` for every item in the order the legacy `Vec<Vec<u32>>` was filled.
    fn build(n_rows: usize, pairs: impl Fn(&mut dyn FnMut(usize, u32))) -> Csr {
        let mut off = vec![0u32; n_rows + 1];
        pairs(&mut |r, _| off[r + 1] += 1);
        for i in 0..n_rows {
            off[i + 1] += off[i];
        }
        let mut data = vec![0u32; off[n_rows] as usize];
        let mut cur: Vec<u32> = off[..n_rows].to_vec();
        pairs(&mut |r, x| {
            data[cur[r] as usize] = x;
            cur[r] += 1;
        });
        Csr { off, data }
    }
}
impl std::ops::Index<usize> for Csr {
    type Output = [u32];
    #[inline]
    fn index(&self, r: usize) -> &[u32] {
        &self.data[self.off[r] as usize..self.off[r + 1] as usize]
    }
}

fn tri_normal_raw_of(m: &TriMesh, f: usize) -> V3 {
    let (a, b, c) = m.tri(f);
    tri_normal_raw(a, b, c)
}

/// Vertex -> incident edge ids, each row in ascending edge order (the hysteresis growth order, `bridge_gaps`' Dijkstra
/// tie order and `stroke_edges` depend on it; `prune_spurs`' `.find` does not; pinned by `ve_rows_ascend_edge_order`).
fn vertex_edges(nv: usize, ends: &[(u32, u32)]) -> Csr {
    Csr::build(nv, |push| {
        for (e, &(a, b)) in ends.iter().enumerate() {
            push(a as usize, e as u32);
            push(b as usize, e as u32);
        }
    })
}

/// M1 feature detection: multi-ring crease strength, non-maximum suppression across the crease, hysteresis
/// (seeds >= angle_hi grow along edges >= angle_lo), a chain-length filter, plus boundary / non-manifold edges
/// and the guides' feature strokes (snapped to shortest edge paths).
pub fn detect_features_voting(m: &TriMesh, p: &VotingParams, guides: Option<&crate::Guides>) -> FeatureSet {
    crate::progress::stage("features");
    let et = crate::edges::EdgeTable::build(&m.triangles);
    let s = crease_strength_ms(m, &et, p.rings, p.multiscale);
    let ne = et.len();
    let ends: Vec<(u32, u32)> = et.keys.iter().map(|&k| crate::edges::unkey(k)).collect();
    // vertex -> incident edges
    let ve = vertex_edges(m.n_verts(), &ends);
    // ascending rows are load-bearing (hysteresis growth order, bridge_gaps' Dijkstra ties, stroke_edges); debug builds
    // only, zero release cost
    debug_assert!((0..m.n_verts()).all(|v| ve[v].windows(2).all(|w| w[0] < w[1])), "ve rows must ascend");
    let dirv = |e: usize| normalize(sub(m.positions[ends[e].1 as usize], m.positions[ends[e].0 as usize]));
    // NMS: an edge is suppressed when a roughly parallel edge at the opposite vertex of one of its faces is
    // strictly stronger (the next row of a rounded band)
    let cos_par = 35f64.to_radians().cos();
    let mut alive = vec![true; ne];
    // M2: an edge's own dihedral and convexity. NMS exists for ROUNDED creases (a band of weak single edges); it must
    // not let one sharp crease suppress another sharp crease one triangle away (the barrel's chime: foot and top of a
    // 5 mm lip), nor a concave crease suppress a convex one.
    let (dih, convex): (Vec<f64>, Vec<bool>) = (0..ne)
        .map(|e| {
            let inc = et.incidences(e);
            if inc.len() != 2 {
                return (180.0, true);
            }
            let (f1, f2) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            let (n1, n2) = (m.face_normal(f1), m.face_normal(f2));
            let t2 = m.triangles[f2];
            let o2 = t2[((inc[1] & 3) as usize + 2) % 3];
            let (a, _) = ends[e];
            let cv = dot(sub(m.positions[o2 as usize], m.positions[a as usize]), n1) <= 0.0;
            (dot(n1, n2).clamp(-1.0, 1.0).acos().to_degrees(), cv)
        })
        .unzip();
    if p.nms {
        for e in 0..ne {
            let inc = et.incidences(e);
            if inc.len() != 2 || s[e] < p.angle_lo {
                continue;
            }
            if p.multiscale && dih[e] >= p.angle_hi {
                continue;
            }
            // M2: an edge that is not sharp itself but touches a sharp edge of the same convexity owes its multi-ring
            // strength to that crease (the diagonals beside a box edge: 110 extra edges on a 5,486-face cube)
            if p.multiscale {
                let (a, b) = ends[e];
                let near_sharp = ve[a as usize].iter().chain(ve[b as usize].iter()).any(|&g| {
                    let g = g as usize;
                    g != e && dih[g] >= p.angle_hi && convex[g] == convex[e] && et.degree(g) == 2
                });
                if near_sharp {
                    alive[e] = false;
                    continue;
                }
            }
            let de = dirv(e);
            'outer: for &i in inc {
                let t = m.triangles[(i >> 2) as usize];
                let o = t[((i & 3) as usize + 2) % 3];
                for &g in &ve[o as usize] {
                    let g = g as usize;
                    // M2 tie-break: on a clean crease the side-split strength of the edge one row off equals the
                    // crease's (both see the two planes); the crease has the larger own dihedral (cube: 110 extra edges)
                    let dominates = s[g] > s[e] + 1e-9 || (p.multiscale && s[g] >= s[e] - 1.0 && dih[g] > dih[e] + 1.0);
                    if g != e && dot(dirv(g), de).abs() > cos_par && dominates && (!p.multiscale || convex[g] == convex[e]) {
                        alive[e] = false;
                        break 'outer;
                    }
                }
            }
        }
    }
    // hysteresis
    let mut feat = vec![false; ne];
    let mut stack: Vec<usize> = (0..ne).filter(|&e| alive[e] && s[e] >= p.angle_hi).collect();
    for &e in &stack {
        feat[e] = true;
    }
    while let Some(e) = stack.pop() {
        for v in [ends[e].0, ends[e].1] {
            for &g in &ve[v as usize] {
                let g = g as usize;
                if !feat[g] && alive[g] && s[g] >= p.angle_lo && dot(dirv(g), dirv(e)).abs() > 0.5 {
                    feat[g] = true;
                    stack.push(g);
                }
            }
        }
    }
    let elen = |e: usize| dist(m.positions[ends[e].0 as usize], m.positions[ends[e].1 as usize]);
    // M2 gap bridging (V-FYMESHER-M1 item 3: NMS cuts rims / bungs into fragments the chain filter then drops)
    if p.bridge_rel > 0.0 {
        bridge_gaps(&mut feat, &s, &ends, &ve, &elen, p.bridge_rel * m.bbox_diag(), p.bridge_deg, m.n_verts());
    }
    // chain filter: connected components of feature edges shorter than min_chain_rel * diag
    let lmin = p.min_chain_rel * m.bbox_diag();
    let mut d = crate::edges::Dsu::new(m.n_verts());
    for e in 0..ne {
        if feat[e] {
            d.union(ends[e].0, ends[e].1);
        }
    }
    let mut len: std::collections::HashMap<u32, (f64, usize)> = std::collections::HashMap::new();
    for e in 0..ne {
        if feat[e] {
            let r = d.find(ends[e].0);
            let x = len.entry(r).or_default();
            x.0 += dist(m.positions[ends[e].0 as usize], m.positions[ends[e].1 as usize]);
            x.1 += 1;
        }
    }
    for e in 0..ne {
        if feat[e] {
            let r = d.find(ends[e].0);
            if len[&r].0 < lmin || len[&r].1 < p.min_chain_edges {
                feat[e] = false;
            }
        }
    }
    if p.spur_rel > 0.0 {
        prune_spurs(&mut feat, &ends, &ve, &elen, p.spur_rel * m.bbox_diag(), m.n_verts());
    }
    let mut fs = FeatureSet::default();
    for e in 0..ne {
        if feat[e] || et.degree(e) != 2 {
            fs.edges.insert(ends[e]);
        }
    }
    if let Some(g) = guides {
        for e in stroke_edges(m, &ve, &ends, g) {
            fs.edges.insert(e);
        }
    }
    fs.classify_with_turn(&m.positions, p.angle_hi);
    fs
}

fn feat_degree(feat: &[bool], ends: &[(u32, u32)], nv: usize) -> Vec<u32> {
    let mut deg = vec![0u32; nv];
    for (e, &f) in feat.iter().enumerate() {
        if f {
            deg[ends[e].0 as usize] += 1;
            deg[ends[e].1 as usize] += 1;
        }
    }
    deg
}

/// Join chain ends across the gaps non-maximum suppression leaves. For each end u (feature degree 1, in vertex
/// order: deterministic), the feature vertices within 2 x `r` along u's own chain are excluded; a Dijkstra from u
/// through edges with strength >= `min_deg`, bounded by `r`, stops at the first other feature vertex and adds the path.
#[allow(clippy::too_many_arguments)]
fn bridge_gaps(feat: &mut [bool], s: &[f64], ends: &[(u32, u32)], ve: &Csr, elen: &impl Fn(usize) -> f64, r: f64, min_deg: f64, nv: usize) {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};
    let mut deg = feat_degree(feat, ends, nv);
    let other = |e: usize, v: u32| if ends[e].0 == v { ends[e].1 } else { ends[e].0 };
    for u in 0..nv as u32 {
        if deg[u as usize] != 1 {
            continue;
        }
        // own stretch: the vertices within 2r of u along the feature graph, by a Dijkstra walk (every vertex is
        // expanded at most once; a stack walk that re-expands on each shorter way is super-linear on the dense,
        // cyclic feature graph of a noisy mesh). Walked LAZILY: only as far as needed to answer whether a candidate
        // target is in it (a vertex with any distance <= 2r is; "not in it" needs the whole walk).
        let mut excl: HashMap<u32, f64> = HashMap::from([(u, 0.0)]);
        let mut own = BinaryHeap::from([Reverse((0u64, u))]);
        let mut in_own_stretch = |v: u32| {
            while !excl.contains_key(&v) {
                let Some(Reverse((dk, x))) = own.pop() else { return false };
                let dx = f64::from_bits(dk);
                if dx > excl[&x] {
                    continue;
                }
                #[cfg(test)]
                STRETCH_WORK.with(|c| c.set((c.get().0 + 1, c.get().1)));
                for &e in &ve[x as usize] {
                    let e = e as usize;
                    if feat[e] {
                        let w = other(e, x);
                        let dw = dx + elen(e);
                        if dw <= 2.0 * r && excl.get(&w).is_none_or(|&old| dw < old) {
                            #[cfg(test)]
                            if !excl.contains_key(&w) {
                                STRETCH_WORK.with(|c| c.set((c.get().0, c.get().1 + 1)));
                            }
                            excl.insert(w, dw);
                            own.push(Reverse((dw.to_bits(), w)));
                        }
                    }
                }
            }
            true
        };
        #[cfg(test)]
        STRETCH_WORK.with(|c| c.set((c.get().0, c.get().1 + 1)));
        let mut dm: HashMap<u32, f64> = HashMap::new();
        let mut prev: HashMap<u32, usize> = HashMap::new();
        let mut heap = BinaryHeap::new();
        dm.insert(u, 0.0);
        heap.push(Reverse((0u64, u)));
        let mut target = None;
        while let Some(Reverse((dk, v))) = heap.pop() {
            let dv = f64::from_bits(dk);
            if dv > dm[&v] {
                continue;
            }
            if v != u && deg[v as usize] >= 1 && !in_own_stretch(v) {
                target = Some(v);
                break;
            }
            for &e in &ve[v as usize] {
                let e = e as usize;
                if s[e] < min_deg || feat[e] {
                    continue;
                }
                let w = other(e, v);
                let nd = dv + elen(e);
                if nd <= r && dm.get(&w).is_none_or(|&x| nd < x) {
                    dm.insert(w, nd);
                    prev.insert(w, e);
                    heap.push(Reverse((nd.to_bits(), w)));
                }
            }
        }
        if let Some(mut v) = target {
            while v != u {
                let e = prev[&v];
                feat[e] = true;
                deg[ends[e].0 as usize] += 1;
                deg[ends[e].1 as usize] += 1;
                v = other(e, v);
            }
        }
    }
}

/// Remove dangling branches shorter than `r` that hang off a junction (feature degree >= 3). Isolated chains are
/// left to the chain filter.
fn prune_spurs(feat: &mut [bool], ends: &[(u32, u32)], ve: &Csr, elen: &impl Fn(usize) -> f64, r: f64, nv: usize) {
    let other = |e: usize, v: u32| if ends[e].0 == v { ends[e].1 } else { ends[e].0 };
    for _ in 0..2 {
        let deg = feat_degree(feat, ends, nv);
        let mut cut: Vec<usize> = Vec::new();
        for u in 0..nv as u32 {
            if deg[u as usize] != 1 {
                continue;
            }
            let (mut v, mut from, mut len, mut path) = (u, usize::MAX, 0.0, Vec::new());
            loop {
                let next = ve[v as usize].iter().map(|&e| e as usize).find(|&e| feat[e] && e != from);
                let Some(e) = next else { break };
                path.push(e);
                len += elen(e);
                v = other(e, v);
                from = e;
                if len > r || deg[v as usize] != 2 {
                    break;
                }
            }
            if len <= r && deg[v as usize] >= 3 {
                cut.extend(path);
            }
        }
        if cut.is_empty() {
            break;
        }
        for e in cut {
            feat[e] = false;
        }
    }
}

/// Guide strokes of kind `feature`, snapped to the mesh: each stroke point goes to the nearest vertex, and
/// consecutive vertices are joined by a shortest edge path (Dijkstra, bounded).
fn stroke_edges(m: &TriMesh, ve: &Csr, ends: &[(u32, u32)], g: &crate::Guides) -> Vec<(u32, u32)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let strokes: Vec<&crate::guides::Stroke> = g.strokes.iter().filter(|s| s.kind == crate::guides::StrokeKind::Feature).collect();
    if strokes.is_empty() || m.n_verts() == 0 || m.n_faces() == 0 {
        return Vec::new();
    }
    let bvh = crate::bvh::Bvh::from_mesh(m);
    let snap = |p: V3| -> Option<u32> {
        let h = bvh.closest(p)?;
        let t = m.triangles.get(h.prim as usize)?;
        t.iter()
            .copied()
            .min_by(|&a, &b| dist(m.positions[a as usize], h.point).total_cmp(&dist(m.positions[b as usize], h.point)))
    };
    let mut out = Vec::new();
    for s in strokes {
        let mut pts: Vec<V3> = s.points.clone();
        if s.closed && !pts.is_empty() {
            pts.push(pts[0]);
        }
        let vs: Vec<u32> = pts.iter().filter_map(|&p| snap(p)).collect();
        for w in vs.windows(2) {
            let (src, dst) = (w[0], w[1]);
            if src == dst {
                continue;
            }
            // Dijkstra
            let mut distm: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
            let mut prev: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            let mut heap = BinaryHeap::new();
            distm.insert(src, 0.0);
            heap.push(Reverse((0u64, src)));
            let bound = 1e6 as usize;
            let mut visited = 0;
            while let Some(Reverse((dk, v))) = heap.pop() {
                let dv = f64::from_bits(dk);
                if v == dst || visited > bound {
                    break;
                }
                if dv > distm[&v] {
                    continue;
                }
                visited += 1;
                for &e in &ve[v as usize] {
                    let (a, b) = ends[e as usize];
                    let u = if a == v { b } else { a };
                    let nd = dv + dist(m.positions[v as usize], m.positions[u as usize]);
                    if distm.get(&u).is_none_or(|&x| nd < x) {
                        distm.insert(u, nd);
                        prev.insert(u, v);
                        heap.push(Reverse((nd.to_bits(), u)));
                    }
                }
            }
            let mut v = dst;
            while let Some(&pv) = prev.get(&v) {
                out.push(crate::mesh::ekey(pv, v));
                if pv == src {
                    break;
                }
                v = pv;
            }
        }
    }
    out
}

#[cfg(test)]
mod voting_tests {
    use super::*;
    use crate::primitives::*;

    /// A cube whose 12 edges are rounded over a band (voxel-like), remeshed fine: the single-edge dihedral
    /// test misses the creases at a high threshold, voting finds them.
    fn rounded_cube() -> TriMesh {
        let c = cube();
        let (mut m, _) = crate::remesh_isotropic(&c, &crate::IsotropicParams { target_edge: 0.04, ..Default::default() }, None).unwrap();
        // pull every vertex toward a rounded box (radius 0.08) - a smooth crease band of 2-3 edges
        let r = 0.08;
        for p in &mut m.positions {
            let q = p.map(|x| x.clamp(-0.5 + r, 0.5 - r));
            let d = sub(*p, q);
            let l = norm(d);
            if l > 0.0 {
                *p = add(q, scale(d, r / l));
            }
        }
        m
    }

    #[test]
    fn voting_finds_rounded_creases_dihedral_misses_them() {
        let m = rounded_cube();
        let dih = detect_features(&m, 35.0);
        let vot = detect_features_voting(&m, &VotingParams::default(), None);
        let ld = feature_length(&m, &dih);
        let lv = feature_length(&m, &vot);
        // the 12 crease lines are ~12 * (1 - 2r) = 10.1 long; dihedral at 35 deg finds (almost) nothing
        assert!(ld < 2.0, "dihedral length {ld}");
        assert!(lv > 7.0 && lv < 16.0, "voting length {lv}");
    }

    #[test]
    fn voting_sphere_has_no_features() {
        let s = icosphere(1.0, 3);
        let f = detect_features_voting(&s, &VotingParams::default(), None);
        assert!(f.edges.is_empty());
        assert!(detect_features_voting(&s, &VotingParams::m1(), None).edges.is_empty());
    }

    #[test]
    fn feature_strokes_become_edges() {
        let s = icosphere(1.0, 3);
        let g: crate::Guides = serde_json::from_str(
            r#"{"version":1,"strokes":[{"id":"eq","kind":"feature","points":[[1,0,0],[0,1,0],[-1,0,0]]}]}"#,
        )
        .unwrap();
        let f = detect_features_voting(&s, &VotingParams::default(), Some(&g));
        assert!(!f.edges.is_empty());
        assert!(feature_length(&s, &f) > 2.5);
    }
}

#[cfg(test)]
mod m2_feature_tests {
    use super::*;
    use crate::primitives::*;

    /// The M1 voting failure on the barrel working copy (V-FYMESHER-M1 item 3): on a QEM working copy the
    /// rounded crease band is cut into short anisotropic triangles; non-maximum suppression leaves gaps and the
    /// chain filter then drops the short fragments. A rounded cube (radius 0.03, a voxel-like band), remeshed fine
    /// and QEM-decimated, reproduces it.
    pub(crate) fn rounded_cube_qem(faces: usize) -> TriMesh {
        let c = cube();
        let (mut m, _) = crate::remesh_isotropic(&c, &crate::IsotropicParams { target_edge: 0.015, ..Default::default() }, None).unwrap();
        let r = 0.03;
        for p in &mut m.positions {
            let q = p.map(|x| x.clamp(-0.5 + r, 0.5 - r));
            let d = sub(*p, q);
            let l = norm(d);
            if l > 0.0 {
                *p = add(q, scale(d, r / l));
            }
        }
        let (d, _) = crate::decimate::decimate(&m, &crate::decimate::DecimateParams { target_faces: faces, ..Default::default() });
        d
    }

    /// Recall of the 12 crease lines (the rounded band's mid-lines): share of 40 samples per line with a feature
    /// edge within `tol`; and the feature length relative to the 12 lines' length.
    pub(crate) fn cube_crease_recall(m: &TriMesh, fs: &FeatureSet, tol: f64) -> (f64, f64) {
        let r = 0.03;
        let c = 0.5 - r + r * std::f64::consts::FRAC_1_SQRT_2; // the band's middle
        let segs: Vec<(V3, V3)> = fs.edges.iter().map(|&(a, b)| (m.positions[a as usize], m.positions[b as usize])).collect();
        let (mut hit, mut tot) = (0, 0);
        for axis in 0..3 {
            for (s1, s2) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                for k in 0..40 {
                    let t = -0.5 + r + (1.0 - 2.0 * r) * (k as f64 + 0.5) / 40.0;
                    let mut p = [0.0; 3];
                    p[axis] = t;
                    p[(axis + 1) % 3] = s1 * c;
                    p[(axis + 2) % 3] = s2 * c;
                    tot += 1;
                    if segs.iter().any(|&(a, b)| dist(closest_on_segment(p, a, b), p) < tol) {
                        hit += 1;
                    }
                }
            }
        }
        (hit as f64 / tot as f64, feature_length(m, fs) / (12.0 * (1.0 - 2.0 * r)))
    }

    /// A 1 x 1 m height field with what the barrel's lid has: a narrow raised lip (a chime: 4 close parallel creases,
    /// 12 mm wide, 8 mm high, rounded over 2 mm) and a bung (a raised disc r = 40 mm, 8 mm high). Sampled on a 2.5 mm
    /// grid, then QEM-decimated like the S1b working copy. Returns the mesh and the crease samples (lip top corners
    /// and bung top rim, the creases a voxel-rounded scan keeps sharpest).
    pub(crate) fn lid_patch_qem(faces: usize) -> (TriMesh, Vec<V3>) {
        let n = 400usize;
        let h = |x: f64, y: f64| -> f64 {
            let ramp = |d: f64| -> f64 { (d / 0.002).clamp(0.0, 1.0) }; // 2 mm rounding
            let lip = ramp(0.006 - (x - 0.3).abs()) * 0.008;
            let rb = ((x - 0.7).powi(2) + (y - 0.5).powi(2)).sqrt();
            let bung = ramp(0.04 - rb) * 0.008;
            // a gentle dome: a perfectly flat field makes every QEM cost 0 and the decimator crawls (366 s measured)
            lip.max(bung) + 0.05 * (1.0 - (x - 0.5).powi(2) - (y - 0.5).powi(2))
        };
        let mut pos = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
                pos.push([x, y, h(x, y)]);
            }
        }
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        let mut tris = Vec::new();
        for j in 0..n {
            for i in 0..n {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let m = TriMesh::new(pos, tris);
        let (d, _) = crate::decimate::decimate(&m, &crate::decimate::DecimateParams { target_faces: faces, ..Default::default() });
        let mut samples = Vec::new();
        for k in 0..200 {
            let y = 0.05 + 0.9 * (k as f64 + 0.5) / 200.0;
            let dome = |x: f64| 0.05 * (1.0 - (x - 0.5f64).powi(2) - (y - 0.5).powi(2));
            samples.push([0.3 - 0.004, y, 0.008 + dome(0.296)]);
            samples.push([0.3 + 0.004, y, 0.008 + dome(0.304)]);
        }
        for k in 0..100 {
            let a = std::f64::consts::TAU * k as f64 / 100.0;
            let (x, y) = (0.7 + 0.038 * a.cos(), 0.5 + 0.038 * a.sin());
            samples.push([x, y, 0.008 + 0.05 * (1.0 - (x - 0.5).powi(2) - (y - 0.5).powi(2))]);
        }
        (d, samples)
    }

    fn recall_of(m: &TriMesh, fs: &FeatureSet, samples: &[V3], tol: f64) -> f64 {
        let segs: Vec<(V3, V3)> = fs.edges.iter().map(|&(a, b)| (m.positions[a as usize], m.positions[b as usize])).collect();
        let hit = samples.iter().filter(|&&p| segs.iter().any(|&(a, b)| dist(closest_on_segment(p, a, b), p) < tol)).count();
        hit as f64 / samples.len() as f64
    }

    #[test]
    fn voting_on_a_clean_cube_is_exactly_the_12_creases() {
        let c = cube();
        let (m, _) = crate::remesh_isotropic(&c, &crate::IsotropicParams { target_edge: 0.05, ..Default::default() }, None).unwrap();
        let fs = detect_features_voting(&m, &VotingParams::default(), None);
        let on = |p: V3| p.iter().filter(|x| (x.abs() - 0.5).abs() < 1e-9).count() >= 2;
        let off = fs.edges.iter().filter(|&&(a, b)| !(on(m.positions[a as usize]) && on(m.positions[b as usize]))).count();
        assert_eq!(off, 0, "{} feature edges off the creases", off);
        assert!((feature_length(&m, &fs) - 12.0).abs() < 1e-9);
    }

    #[test]
    fn voting_keeps_lip_and_bung_creases_on_a_qem_working_copy() {
        let (m, samples) = lid_patch_qem(12000);
        let (lip, bung) = samples.split_at(400);
        let r = |p: &VotingParams| {
            let fs = detect_features_voting(&m, p, None);
            (recall_of(&m, &fs, lip, 0.003), recall_of(&m, &fs, bung, 0.003))
        };
        let (l1, b1) = r(&VotingParams::m1());
        let (l2, b2) = r(&VotingParams::default());
        eprintln!("lid patch ({} faces): M1 lip {l1:.3} bung {b1:.3}; M2 lip {l2:.3} bung {b2:.3}", m.n_faces());
        // red first (2026-12-02): M1 found lip 0.160 / bung 0.340 here, the barrel's rim / bung loss in miniature
        assert!(l1 < 0.5 && b1 < 0.5, "the M1 baseline changed: lip {l1} bung {b1}");
        assert!(l2 > 0.95 && b2 > 0.95, "M2 lip {l2} bung {b2}");
    }

    #[test]
    fn voting_keeps_rounded_creases_on_a_qem_working_copy() {
        let m = rounded_cube_qem(4000);
        let (r1, l1) = cube_crease_recall(&m, &detect_features_voting(&m, &VotingParams::m1(), None), 0.03);
        let (r2, l2) = cube_crease_recall(&m, &detect_features_voting(&m, &VotingParams::default(), None), 0.03);
        eprintln!("qem rounded cube ({} faces): M1 recall {r1:.3} length {l1:.3}; M2 recall {r2:.3} length {l2:.3}", m.n_faces());
        assert!(r2 > 0.95 && r2 > r1, "recall {r2} (M1 {r1})");
        // at 4,000 faces the 30 mm rounding is narrower than a triangle: QEM leaves two sharp parallel edges per crease
        // (both > 35 deg), and M2 keeps both; never a wide band
        assert!(l2 < 2.0, "length ratio {l2}");
    }
}

/// rework-1 (V-FYMESHER-M2 MUST (M2): thin the voting bands): resolve dense junctions (a junction with another
/// junction within `hops` feature edges, `field::split_clusters`' cluster rule) into chains. At each dense junction,
/// in vertex order, only the two incident feature edges that continue each other best (most opposite directions)
/// stay; then components with fewer than `min_edges` edges go. Repeats until no dense junction is left (at most
/// `rounds`). Isolated junctions (a box corner) are untouched. Boundary edges are never removed.
pub fn thin_bands(m: &TriMesh, fs: &FeatureSet, hops: usize, min_edges: usize, rounds: usize) -> (FeatureSet, usize) {
    let et = crate::edges::EdgeTable::build(&m.triangles);
    let boundary: HashSet<(u32, u32)> = (0..et.len()).filter(|&e| et.degree(e) != 2).map(|e| crate::edges::unkey(et.keys[e])).collect();
    let mut edges: HashSet<(u32, u32)> = fs.edges.clone();
    let mut removed = 0usize;
    let nv = m.n_verts();
    for _ in 0..rounds {
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for &(a, b) in &edges {
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
        for l in nb.iter_mut() {
            l.sort_unstable();
        }
        let junction = |v: u32, nb: &Vec<Vec<u32>>| nb[v as usize].len() >= 3;
        let mut dense = Vec::new();
        for v in 0..nv as u32 {
            if !junction(v, &nb) {
                continue;
            }
            let mut frontier = vec![v];
            let mut seen = HashSet::from([v]);
            'h: for _ in 0..hops {
                let mut nx = Vec::new();
                for &u in &frontier {
                    for &w in &nb[u as usize] {
                        if seen.insert(w) {
                            if junction(w, &nb) {
                                dense.push(v);
                                break 'h;
                            }
                            nx.push(w);
                        }
                    }
                }
                frontier = nx;
            }
        }
        if dense.is_empty() {
            break;
        }
        for v in dense {
            let inc: Vec<u32> = nb[v as usize].clone();
            if inc.len() < 3 {
                continue;
            }
            let p = m.positions[v as usize];
            let dirs: Vec<V3> = inc.iter().map(|&w| normalize(sub(m.positions[w as usize], p))).collect();
            let mut best = (f64::INFINITY, 0usize, 1usize);
            for i in 0..inc.len() {
                for j in i + 1..inc.len() {
                    let c = dot(dirs[i], dirs[j]);
                    if c < best.0 {
                        best = (c, i, j);
                    }
                }
            }
            for (k, &w) in inc.iter().enumerate() {
                if k == best.1 || k == best.2 {
                    continue;
                }
                let e = ekey(v, w);
                if boundary.contains(&e) {
                    continue;
                }
                if edges.remove(&e) {
                    removed += 1;
                    nb[v as usize].retain(|&x| x != w);
                    nb[w as usize].retain(|&x| x != v);
                }
            }
        }
        // drop components that became too small (and closed 3-edge loops)
        removed += drop_small_chains(&mut edges, nv, min_edges, &boundary);
    }
    // rework-2: closed 3-edge loops go even when no dense junction was left to thin
    removed += drop_small_chains(&mut edges, nv, 0, &boundary);
    let mut out = FeatureSet { edges, kinds: Vec::new() };
    out.classify_with_turn(&m.positions, 35.0);
    (out, removed)
}

/// Remove the feature components with fewer than `min_edges` edges, and (rework-2, V-FYMESHER-M2.2 item (3)) every
/// closed 3-edge loop (one triangle's outline, all three vertices of degree 2: a pimple's rim, not a crease). Boundary
/// edges stay. Returns the edges removed.
fn drop_small_chains(edges: &mut HashSet<(u32, u32)>, nv: usize, min_edges: usize, boundary: &HashSet<(u32, u32)>) -> usize {
    let mut d = crate::edges::Dsu::new(nv);
    for &(a, b) in edges.iter() {
        d.union(a, b);
    }
    let mut cnt: HashMap<u32, usize> = HashMap::new();
    let mut deg: HashMap<u32, usize> = HashMap::new();
    for &(a, b) in edges.iter() {
        *cnt.entry(d.find(a)).or_default() += 1;
        *deg.entry(a).or_default() += 1;
        *deg.entry(b).or_default() += 1;
    }
    let mut open_v: HashMap<u32, bool> = HashMap::new();
    for (&v, &k) in &deg {
        *open_v.entry(d.find(v)).or_default() |= k != 2;
    }
    let gone: Vec<(u32, u32)> = edges
        .iter()
        .copied()
        .filter(|&(a, b)| {
            let r = d.find(a);
            (cnt[&r] < min_edges || (cnt[&r] == 3 && !open_v[&r])) && !boundary.contains(&(a, b))
        })
        .collect();
    for e in &gone {
        edges.remove(e);
    }
    gone.len()
}

/// rework-1: chain-level non-maximum suppression. A crumpled chime at the quad scale gives 3-4 parallel crease chains
/// where the reference has one. Chains (feature components) are ranked by length x mean dihedral; a chain is dropped
/// when more than `overlap` of its vertices have a vertex of an already kept chain within `radius` whose tangent is
/// parallel (|cos| > cos 30 deg). Boundary edges are never dropped. Returns the kept set and the edges dropped.
pub fn suppress_parallel_chains(m: &TriMesh, fs: &FeatureSet, radius: f64, overlap: f64) -> (FeatureSet, usize) {
    let et = crate::edges::EdgeTable::build(&m.triangles);
    let nv = m.n_verts();
    let mut d = crate::edges::Dsu::new(nv);
    for &(a, b) in &fs.edges {
        d.union(a, b);
    }
    let mut comps: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for &(a, b) in &fs.edges {
        comps.entry(d.find(a)).or_default().push((a, b));
    }
    let dih = |a: u32, b: u32| -> (f64, bool) {
        match et.find(a, b) {
            Some(e) if et.incidences(e).len() == 2 => {
                let inc = et.incidences(e);
                let (n1, n2) = (m.face_normal((inc[0] >> 2) as usize), m.face_normal((inc[1] >> 2) as usize));
                (dot(n1, n2).clamp(-1.0, 1.0).acos().to_degrees(), false)
            }
            _ => (180.0, true),
        }
    };
    struct Ch {
        edges: Vec<(u32, u32)>,
        verts: Vec<(V3, V3)>,
        score: f64,
        boundary: bool,
    }
    let mut chains: Vec<Ch> = Vec::new();
    let mut roots: Vec<u32> = comps.keys().copied().collect();
    roots.sort_unstable();
    for r in roots {
        let mut edges = comps.remove(&r).unwrap();
        edges.sort_unstable();
        let mut tang: HashMap<u32, V3> = HashMap::new();
        let (mut wd, mut bnd) = (0.0, false);
        for &(a, b) in &edges {
            let t = sub(m.positions[b as usize], m.positions[a as usize]);
            let l = norm(t);
            let (dd, bd) = dih(a, b);
            bnd |= bd;
            wd += l * dd;
            let tn = normalize(t);
            for v in [a, b] {
                let x = tang.entry(v).or_insert([0.0; 3]);
                // align before summing (a tangent's sign is arbitrary)
                let s = if dot(*x, tn) < 0.0 { -1.0 } else { 1.0 };
                *x = add(*x, scale(tn, s));
            }
        }
        let mut vs: Vec<u32> = tang.keys().copied().collect();
        vs.sort_unstable();
        let verts = vs.iter().map(|v| (m.positions[*v as usize], normalize(tang[v]))).collect();
        chains.push(Ch { edges, verts, score: wd, boundary: bnd });
    }
    let mut order: Vec<usize> = (0..chains.len()).collect();
    order.sort_by(|&i, &j| chains[j].score.total_cmp(&chains[i].score).then(i.cmp(&j)));
    let cos_par = 30f64.to_radians().cos();
    let r2 = radius * radius;
    let mut kept: Vec<usize> = Vec::new();
    let mut out = FeatureSet::default();
    let mut dropped = 0usize;
    for i in order {
        let c = &chains[i];
        let near = c.verts.iter().filter(|(p, t)| {
            kept.iter().any(|&k| chains[k].verts.iter().any(|(q, u)| norm2(sub(*p, *q)) <= r2 && dot(*t, *u).abs() > cos_par))
        }).count();
        if !c.boundary && near as f64 > overlap * c.verts.len() as f64 {
            dropped += c.edges.len();
            continue;
        }
        kept.push(i);
        out.edges.extend(c.edges.iter().copied());
    }
    out.classify_with_turn(&m.positions, 35.0);
    (out, dropped)
}

#[cfg(test)]
mod bridge_excl_tests {
    use super::*;

    /// Own-stretch exclusion must use shortest feature distances: vertex 5 is 5 from end 0 via 0-1-2-4-5 but the first
    /// walk reaches 4 the long way (0-1-3-4, 9) and would never expand 5 (11 > 2r = 10), so the bridge 0-5 (non-feature,
    /// length 3 <= r = 5) wrongly joined the chain to itself.
    #[test]
    fn bridge_gaps_excludes_own_chain_reached_first_the_long_way() {
        let ends: Vec<(u32, u32)> = vec![(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (0, 5)];
        let lens = [1.0, 1.0, 7.0, 1.0, 1.0, 2.0, 3.0];
        let mut feat = vec![true, true, true, true, true, true, false];
        let s = vec![100.0; 7];
        let ve = vertex_edges(6, &ends);
        bridge_gaps(&mut feat, &s, &ends, &ve, &|e: usize| lens[e], 5.0, 10.0, 6);
        assert!(!feat[6], "own-chain vertex 5 (distance 5 <= 2r) must not be a bridge target");
    }
}

#[cfg(test)]
mod thin_tests {
    use super::*;
    use crate::primitives::*;

    /// A band of three parallel feature rows on a grid, cross-linked by rungs every 2 columns (dense junctions): thinning
    /// leaves no dense junction; the cube's isolated corners are untouched.
    #[test]
    fn thin_bands_resolves_dense_junctions_and_keeps_cube_corners() {
        let g = grid(20);
        let n = 21u32;
        let id = |i: u32, j: u32| j * n + i;
        let mut fs = FeatureSet::default();
        for j in 9..=11 {
            for i in 2..18 {
                fs.edges.insert(ekey(id(i, j), id(i + 1, j)));
            }
        }
        for i in (2..=18).step_by(2) {
            for j in 9..11 {
                fs.edges.insert(ekey(id(i, j), id(i, j + 1)));
            }
        }
        let (t, removed) = thin_bands(&g, &fs, 2, 3, 8);
        assert!(removed > 0);
        let (_, cl) = crate::field::split_clusters(&g, &t, 2);
        assert!(cl.is_empty(), "{} cluster edges left", cl.len());
        assert!(!t.edges.is_empty());
        let (c, _) = crate::remesh_isotropic(&cube(), &crate::IsotropicParams { target_edge: 0.1, ..Default::default() }, None).unwrap();
        let fc = detect_features(&c, 30.0);
        let (tc, rc) = thin_bands(&c, &fc, 2, 3, 8);
        assert_eq!(rc, 0);
        assert_eq!(tc.edges, fc.edges);
    }

    /// rework-2 (V-FYMESHER-M2.2 item (3)): a closed 3-edge loop (one triangle's outline) goes, also with no dense
    /// junction to thin; a 3-edge open chain and a long chain stay.
    #[test]
    fn thin_bands_drops_single_triangle_loops() {
        let g = grid(20);
        let n = 21u32;
        let id = |i: u32, j: u32| j * n + i;
        let mut fs = FeatureSet::default();
        for i in 2..12 {
            fs.edges.insert(ekey(id(i, 2), id(i + 1, 2)));
        }
        for i in 2..5 {
            fs.edges.insert(ekey(id(i, 15), id(i + 1, 15)));
        }
        // the outline of face [id(10,10), id(11,10), id(11,11)]
        for (a, b) in [(id(10, 10), id(11, 10)), (id(11, 10), id(11, 11)), (id(11, 11), id(10, 10))] {
            fs.edges.insert(ekey(a, b));
        }
        let (t, removed) = thin_bands(&g, &fs, 2, 3, 8);
        assert_eq!(removed, 3);
        assert_eq!(t.edges.len(), 13);
        assert!(!t.edges.contains(&ekey(id(10, 10), id(11, 10))));
    }
}
