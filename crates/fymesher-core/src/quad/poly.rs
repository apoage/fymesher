//! A small polygon mesh (triangles + quads) for the quad stages (S6-S8), its checks and its triangulation.

use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolyMesh {
    pub positions: Vec<V3>,
    /// Faces of 3 or 4 vertices, counter-clockwise seen from outside.
    pub faces: Vec<Vec<u32>>,
}

/// Topology numbers of a polygon mesh (`PolyMesh::check`).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct PolyCheck {
    pub faces: usize,
    pub quads: usize,
    pub tris: usize,
    pub other: usize,
    /// Triangle count of the triangulated mesh (sum of n - 2): the number the project's budgets count.
    pub tri_count: usize,
    pub vertices: usize,
    pub boundary_edges: usize,
    /// Edges used by more than two faces.
    pub nonmanifold_edges: usize,
    /// Directed edges run by more than one face (inconsistent orientation).
    pub inconsistent_edges: usize,
    /// Faces with a repeated vertex or (near-)zero area.
    pub degenerate_faces: usize,
    /// Vertices whose faces form more than one fan (pinch).
    pub pinch_vertices: usize,
    /// Triangles of the triangulation with (near-)zero area (the project's gate trips on them after its 1 um weld).
    pub degenerate_tris: usize,
    /// Edges of the triangulation used by more than two triangles (a diagonal that duplicates an edge).
    pub tri_nonmanifold_edges: usize,
    /// Faces whose vertex set repeats an earlier face's (an antiparallel duplicate: same vertices, opposite
    /// orientation, e.g. a two-quad "pillow"; every edge still has two faces, so no other counter sees it). Left out
    /// of the JSON while 0, so reports of meshes without such faces are unchanged.
    #[serde(skip_serializing_if = "is_zero")]
    pub duplicate_faces: usize,
    pub quad_share: f64,
    pub euler: i64,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl PolyMesh {
    /// Number of vertex-connected components of the faces (unused vertices do not count).
    pub fn n_components(&self) -> usize {
        face_components(self.positions.len(), self.faces.iter().map(|f| f.as_slice()))
    }
    pub fn tri_count(&self) -> usize {
        self.faces.iter().map(|f| f.len().saturating_sub(2)).sum()
    }
    pub fn n_quads(&self) -> usize {
        self.faces.iter().filter(|f| f.len() == 4).count()
    }
    pub fn n_tris(&self) -> usize {
        self.faces.iter().filter(|f| f.len() == 3).count()
    }
    pub fn from_tri(m: &TriMesh) -> Self {
        PolyMesh { positions: m.positions.clone(), faces: m.triangles.iter().map(|t| t.to_vec()).collect() }
    }

    /// Normal of a polygon (Newell), unnormalised (length = 2 x area for planar polygons).
    pub fn face_normal_raw(&self, f: usize) -> V3 {
        let fv = &self.faces[f];
        let mut n = [0.0; 3];
        for i in 0..fv.len() {
            let a = self.positions[fv[i] as usize];
            let b = self.positions[fv[(i + 1) % fv.len()] as usize];
            n = add(n, cross(a, b));
        }
        n
    }
    pub fn face_centroid(&self, f: usize) -> V3 {
        let fv = &self.faces[f];
        let mut c = [0.0; 3];
        for &v in fv {
            c = add(c, self.positions[v as usize]);
        }
        scale(c, 1.0 / fv.len() as f64)
    }

    /// Two triangles of a quad along diagonal 0 (v0-v2) or 1 (v1-v3).
    pub fn quad_split(q: &[u32], diag: usize) -> [[u32; 3]; 2] {
        if diag == 0 {
            [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
        } else {
            [[q[0], q[1], q[3]], [q[1], q[2], q[3]]]
        }
    }

    /// The diagonal a quad is triangulated along: the flatter split (smaller angle between the two triangles' normals),
    /// ties (within 1 degree) to the shorter diagonal.
    pub fn quad_diagonal(&self, q: &[u32]) -> usize {
        quad_diagonal_at(&|v: u32| self.positions[v as usize], q)
    }

    /// The faces as an OBJ file should list them. A reader triangulates a quad itself (`io::triangulate_obj_polygon`);
    /// when its diagonal is already a mesh edge (or an earlier quad's diagonal) the edge would get 3+ triangles. Such a
    /// quad starts one vertex later, or (concave: only one diagonal from the reader's side) is written as two triangles.
    pub fn obj_faces(&self) -> Vec<Vec<u32>> {
        let mut used: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        for f in &self.faces {
            for i in 0..f.len() {
                used.insert(ekey(f[i], f[(i + 1) % f.len()]));
            }
        }
        let diag = |q: &[u32]| {
            let (mut t, mut s) = (Vec::new(), Default::default());
            crate::io::triangulate_obj_polygon(&self.positions, q, 0, &mut t, &mut s);
            let has = |a: u32, b: u32| t.iter().all(|x| x.contains(&a) && x.contains(&b));
            if has(q[0], q[2]) { ekey(q[0], q[2]) } else { ekey(q[1], q[3]) }
        };
        let mut out = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.len() != 4 || used.insert(diag(f)) {
                out.push(f.clone());
                continue;
            }
            let mut g = f.clone();
            g.rotate_left(1);
            if used.insert(diag(&g)) {
                out.push(g);
                continue;
            }
            let taken = diag(f);
            let d = usize::from(taken == ekey(f[0], f[2]));
            used.insert(if d == 0 { ekey(f[0], f[2]) } else { ekey(f[1], f[3]) });
            out.extend(Self::quad_split(f, d).iter().map(|t| t.to_vec()));
        }
        out
    }

    /// Triangulated mesh (quads along `quad_diagonal`) and, per triangle, its polygon.
    pub fn triangulate_with_map(&self) -> (TriMesh, Vec<u32>) {
        let mut t = Vec::with_capacity(self.tri_count());
        let mut map = Vec::with_capacity(self.tri_count());
        // a diagonal must not duplicate an existing edge or another quad's diagonal (that edge would get 4 triangles)
        let mut used: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        for f in &self.faces {
            for i in 0..f.len() {
                used.insert(ekey(f[i], f[(i + 1) % f.len()]));
            }
        }
        for (fi, f) in self.faces.iter().enumerate() {
            match f.len() {
                3 => {
                    t.push([f[0], f[1], f[2]]);
                    map.push(fi as u32);
                }
                4 => {
                    let pref = self.quad_diagonal(f);
                    let dk = |d: usize| if d == 0 { ekey(f[0], f[2]) } else { ekey(f[1], f[3]) };
                    let d = if used.contains(&dk(pref)) && !used.contains(&dk(1 - pref)) { 1 - pref } else { pref };
                    used.insert(dk(d));
                    for tri in Self::quad_split(f, d) {
                        t.push(tri);
                        map.push(fi as u32);
                    }
                }
                n => {
                    // an empty (or 1-2 vertex) face has no triangles; `n - 1` would underflow at n == 0
                    for k in 1..n.saturating_sub(1) {
                        t.push([f[0], f[k], f[k + 1]]);
                        map.push(fi as u32);
                    }
                }
            }
        }
        (TriMesh::new(self.positions.clone(), t), map)
    }
    pub fn triangulate(&self) -> TriMesh {
        self.triangulate_with_map().0
    }

    /// Undirected edge -> (face, index of the edge's first vertex in the face). A BTreeMap: callers iterate it, and
    /// a HashMap's random order changed float summation order run to run (M3 outputs were not bit-identical).
    pub fn edge_faces(&self) -> std::collections::BTreeMap<(u32, u32), Vec<(u32, u8)>> {
        let mut m: std::collections::BTreeMap<(u32, u32), Vec<(u32, u8)>> = std::collections::BTreeMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            for i in 0..f.len() {
                m.entry(ekey(f[i], f[(i + 1) % f.len()])).or_default().push((fi as u32, i as u8));
            }
        }
        m
    }

    /// Vertex -> incident faces.
    pub fn vertex_faces(&self) -> Vec<Vec<u32>> {
        let mut vf = vec![Vec::new(); self.positions.len()];
        for (fi, f) in self.faces.iter().enumerate() {
            for &v in f {
                vf[v as usize].push(fi as u32);
            }
        }
        vf
    }

    pub fn check(&self) -> PolyCheck {
        let mut c = PolyCheck { faces: self.faces.len(), tri_count: self.tri_count(), ..Default::default() };
        let mut used = vec![false; self.positions.len()];
        let scale_ref = {
            let ef = self.edge_faces();
            let mut s = 0.0;
            for &(a, b) in ef.keys() {
                s += dist(self.positions[a as usize], self.positions[b as usize]);
            }
            (s / ef.len().max(1) as f64).max(f64::MIN_POSITIVE)
        };
        for (fi, f) in self.faces.iter().enumerate() {
            match f.len() {
                3 => c.tris += 1,
                4 => c.quads += 1,
                _ => c.other += 1,
            }
            for &v in f {
                used[v as usize] = true;
            }
            let mut s = f.clone();
            s.sort_unstable();
            s.dedup();
            if s.len() != f.len() || norm(self.face_normal_raw(fi)) <= 1e-12 * scale_ref * scale_ref {
                c.degenerate_faces += 1;
            }
        }
        c.vertices = used.iter().filter(|&&u| u).count();
        let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
        let ef = self.edge_faces();
        for (fi, f) in self.faces.iter().enumerate() {
            let _ = fi;
            for i in 0..f.len() {
                *directed.entry((f[i], f[(i + 1) % f.len()])).or_default() += 1;
            }
        }
        c.inconsistent_edges = ef
            .keys()
            .filter(|&&(a, b)| directed.get(&(a, b)).copied().unwrap_or(0) > 1 || directed.get(&(b, a)).copied().unwrap_or(0) > 1)
            .count();
        for v in ef.values() {
            match v.len() {
                1 => c.boundary_edges += 1,
                2 => {}
                _ => c.nonmanifold_edges += 1,
            }
        }
        c.pinch_vertices = self.pinch_vertices().len();
        let tm = self.triangulate();
        c.degenerate_tris = (0..tm.n_faces()).filter(|&f| tm.face_area(f) <= 1e-12 * scale_ref * scale_ref).count();
        let mut tcount: HashMap<(u32, u32), u32> = HashMap::new();
        for tr in &tm.triangles {
            for i in 0..3 {
                *tcount.entry(ekey(tr[i], tr[(i + 1) % 3])).or_default() += 1;
            }
        }
        c.tri_nonmanifold_edges = tcount.values().filter(|&&n| n > 2).count();
        c.duplicate_faces = self.duplicate_faces().len();
        let n = (c.quads + c.tris + c.other).max(1);
        c.quad_share = c.quads as f64 / n as f64;
        c.euler = c.vertices as i64 - ef.len() as i64 + self.faces.len() as i64;
        c
    }

    /// Faces that repeat the vertex set of an earlier face (any orientation), as indices; the first face of each set
    /// is not listed.
    pub fn duplicate_faces(&self) -> Vec<usize> {
        let mut seen: HashMap<Vec<u32>, usize> = HashMap::with_capacity(self.faces.len());
        let mut out = Vec::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let mut k = f.clone();
            k.sort_unstable();
            if seen.insert(k, fi).is_some() {
                out.push(fi);
            }
        }
        out
    }

    /// Remove the antiparallel duplicate faces (same vertex set, opposite orientation: BOTH faces of each pair go, they
    /// bound a zero-volume pillow) and the extra same-orientation copies (the first stays). Returns the number of
    /// faces removed.
    pub fn drop_duplicate_faces(&mut self) -> usize {
        fn canon(f: &[u32]) -> Vec<u32> {
            let k = (0..f.len()).min_by_key(|&i| f[i]).unwrap_or(0);
            (0..f.len()).map(|i| f[(k + i) % f.len()]).collect()
        }
        let mut groups: std::collections::BTreeMap<Vec<u32>, Vec<usize>> = std::collections::BTreeMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let mut k = f.clone();
            k.sort_unstable();
            groups.entry(k).or_default().push(fi);
        }
        let mut drop = vec![false; self.faces.len()];
        for g in groups.values().filter(|g| g.len() > 1) {
            let mut fwd: Vec<(Vec<u32>, usize)> = Vec::new();
            for &fi in g {
                let c = canon(&self.faces[fi]);
                let mut r = c.clone();
                r.reverse();
                let rc = canon(&r);
                if let Some(pos) = fwd.iter().position(|(k, _)| *k == rc) {
                    let (_, other) = fwd.swap_remove(pos);
                    drop[other] = true;
                    drop[fi] = true;
                } else if !fwd.is_empty() {
                    drop[fi] = true;
                } else {
                    fwd.push((c, fi));
                }
            }
        }
        let n = drop.iter().filter(|&&d| d).count();
        if n > 0 {
            let mut i = 0;
            self.faces.retain(|_| {
                i += 1;
                !drop[i - 1]
            });
        }
        n
    }

    /// Remove the degenerate faces `check` counts (a repeated vertex or (near-)zero area); returns the number removed.
    pub fn drop_degenerate_faces(&mut self) -> usize {
        let scale_ref = {
            let ef = self.edge_faces();
            let mut s = 0.0;
            for &(a, b) in ef.keys() {
                s += dist(self.positions[a as usize], self.positions[b as usize]);
            }
            (s / ef.len().max(1) as f64).max(f64::MIN_POSITIVE)
        };
        let bad: Vec<bool> = (0..self.faces.len())
            .map(|fi| {
                let f = &self.faces[fi];
                let mut s = f.clone();
                s.sort_unstable();
                s.dedup();
                s.len() != f.len() || norm(self.face_normal_raw(fi)) <= 1e-12 * scale_ref * scale_ref
            })
            .collect();
        let n = bad.iter().filter(|&&d| d).count();
        if n > 0 {
            let mut i = 0;
            self.faces.retain(|_| {
                i += 1;
                !bad[i - 1]
            });
        }
        n
    }

    /// Vertices whose incident faces split into more than one edge-connected fan.
    pub fn pinch_vertices(&self) -> Vec<u32> {
        let vf = self.vertex_faces();
        let mut out = Vec::new();
        for (v, fs) in vf.iter().enumerate() {
            if fs.len() < 2 {
                continue;
            }
            // union faces sharing an edge through v
            let mut parent: Vec<usize> = (0..fs.len()).collect();
            fn find(p: &mut [usize], mut x: usize) -> usize {
                while p[x] != x {
                    p[x] = p[p[x]];
                    x = p[x];
                }
                x
            }
            let mut nb: HashMap<u32, usize> = HashMap::new();
            for (k, &f) in fs.iter().enumerate() {
                let fv = &self.faces[f as usize];
                let i = fv.iter().position(|&x| x == v as u32).unwrap();
                for w in [fv[(i + 1) % fv.len()], fv[(i + fv.len() - 1) % fv.len()]] {
                    if let Some(&k2) = nb.get(&w) {
                        let (a, b) = (find(&mut parent, k), find(&mut parent, k2));
                        parent[a] = b;
                    } else {
                        nb.insert(w, k);
                    }
                }
            }
            let mut roots: Vec<usize> = (0..fs.len()).map(|k| find(&mut parent, k)).collect();
            roots.sort_unstable();
            roots.dedup();
            if roots.len() > 1 {
                out.push(v as u32);
            }
        }
        out
    }

    /// Drop unreferenced vertices (keeps order).
    pub fn compact(&mut self) {
        self.compact_map();
    }

    /// `compact`, returning the old -> new vertex index map (`u32::MAX` for a dropped vertex).
    pub fn compact_map(&mut self) -> Vec<u32> {
        let mut map = vec![u32::MAX; self.positions.len()];
        let mut pos = Vec::new();
        for f in &mut self.faces {
            for v in f.iter_mut() {
                if map[*v as usize] == u32::MAX {
                    map[*v as usize] = pos.len() as u32;
                    pos.push(self.positions[*v as usize]);
                }
                *v = map[*v as usize];
            }
        }
        self.positions = pos;
        map
    }

    /// Valence (number of incident edges) per vertex.
    pub fn valences(&self) -> Vec<u32> {
        let mut val = vec![0u32; self.positions.len()];
        for &(a, b) in self.edge_faces().keys() {
            val[a as usize] += 1;
            val[b as usize] += 1;
        }
        val
    }
}

/// `PolyMesh::quad_diagonal` with the positions given by `pos` (FYM-Q6: the ring check evaluates the result of a ring
/// without building it; same arithmetic, so the same choice bit for bit).
pub fn quad_diagonal_at(pos: &dyn Fn(u32) -> V3, q: &[u32]) -> usize {
    let p = |i: usize| pos(q[i]);
    let fold = |d: usize| {
        let t = PolyMesh::quad_split(q, d);
        let n0 = normalize(tri_normal_raw(pos(t[0][0]), pos(t[0][1]), pos(t[0][2])));
        let n1 = normalize(tri_normal_raw(pos(t[1][0]), pos(t[1][1]), pos(t[1][2])));
        dot(n0, n1).clamp(-1.0, 1.0).acos().to_degrees()
    };
    let (f0, f1) = (fold(0), fold(1));
    if (f0 - f1).abs() > 1.0 {
        return if f0 < f1 { 0 } else { 1 };
    }
    if dist2(p(0), p(2)) <= dist2(p(1), p(3)) {
        0
    } else {
        1
    }
}

/// Number of topological defects (non-manifold + inconsistent edges, degenerate faces, pinch vertices, duplicate faces).
pub fn defects(p: &PolyMesh) -> usize {
    let c = p.check();
    c.nonmanifold_edges + c.inconsistent_edges + c.degenerate_faces + c.pinch_vertices + c.degenerate_tris + c.tri_nonmanifold_edges + c.duplicate_faces
}

/// True when the faces form a mesh with no non-manifold edge, no inconsistent edge, no degenerate face and no pinch.
pub fn is_valid(p: &PolyMesh) -> bool {
    let c = p.check();
    c.nonmanifold_edges == 0 && c.inconsistent_edges == 0 && c.degenerate_faces == 0 && c.pinch_vertices == 0 && c.duplicate_faces == 0
}

/// Vertex-connected components over a face list (`n_verts` vertices; vertices in no face are not counted).
pub fn face_components<'a>(n_verts: usize, faces: impl Iterator<Item = &'a [u32]>) -> usize {
    let mut dsu = crate::edges::Dsu::new(n_verts);
    let mut used = vec![false; n_verts];
    for f in faces {
        for &v in f {
            used[v as usize] = true;
            dsu.union(f[0], v);
        }
    }
    (0..n_verts as u32).filter(|&v| used[v as usize] && dsu.find(v) == v).count()
}

/// FYM-Q8v: orient outward any closed, consistently wound edge-connected component of `pm` whose triangulated signed
/// volume (on its f32 position-welded copy, matching [`crate::watertight::topo_summary`]) is strictly negative
/// (`< -1e-9 * comp_diag^3`) and that is NOT enclosed as an interior cavity inside other closed 3D components
/// (`solid-angle winding < 0.5`). Each face of such a component is reversed as `[f[0], rev(f[1..])]`, preserving both
/// quad diagonals `(f[0], f[2])` and `(f[1], f[3])` so [`PolyMesh::triangulate`] picks the exact same diagonal edges
/// with opposite triangle winding (`vol -> -vol > 0`). Returns the number of components re-oriented.
pub fn orient_exposed_inverted_components(pm: &mut PolyMesh) -> usize {
    if pm.faces.len() < 4 {
        return 0;
    }
    let (tm, tri_to_poly) = pm.triangulate_with_map();
    if tm.triangles.is_empty() {
        return 0;
    }
    // Weld f32 positions (as `watertight::position_welded`), keeping the polygon index of each surviving triangle.
    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(tm.n_verts());
    let mut pos = Vec::new();
    let remap: Vec<u32> = tm
        .positions
        .iter()
        .map(|p| {
            *ids.entry(crate::watertight::key(p)).or_insert_with(|| {
                pos.push(*p);
                (pos.len() - 1) as u32
            })
        })
        .collect();
    let mut w_tris = Vec::with_capacity(tm.triangles.len());
    let mut w_poly = Vec::with_capacity(tm.triangles.len());
    for (ti, t) in tm.triangles.iter().enumerate() {
        let wt = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
        if wt[0] != wt[1] && wt[1] != wt[2] && wt[0] != wt[2] {
            w_tris.push(wt);
            w_poly.push(tri_to_poly[ti] as usize);
        }
    }
    if w_tris.is_empty() {
        return 0;
    }
    let et = crate::edges::EdgeTable::build(&w_tris);
    let (lab, sizes) = crate::edges::face_components(&w_tris, &et, |_| true);
    let nc = sizes.len();
    if nc == 0 {
        return 0;
    }
    let mut comp_closed_consistent = vec![true; nc];
    for e in 0..et.len() {
        let s = et.incidences(e);
        if s.len() != 2 || crate::edges::EdgeTable::forward(&w_tris, s[0]) == crate::edges::EdgeTable::forward(&w_tris, s[1]) {
            for &inc in s {
                comp_closed_consistent[lab[(inc >> 2) as usize] as usize] = false;
            }
        }
    }
    // Every polygon face of a flipped component must belong unambiguously to that component and be closed &
    // consistently wound in `pm`'s own vertex-indexed edge graph as well.
    let mut poly_comp: Vec<Option<usize>> = vec![None; pm.faces.len()];
    for (wi, &pi) in w_poly.iter().enumerate() {
        let c = lab[wi] as usize;
        match poly_comp[pi] {
            None => poly_comp[pi] = Some(c),
            Some(prev) if prev != c => {
                comp_closed_consistent[prev] = false;
                comp_closed_consistent[c] = false;
            }
            Some(_) => {}
        }
    }
    let ef = pm.edge_faces();
    let mut directed: HashMap<(u32, u32), u32> = HashMap::with_capacity(ef.len() * 2);
    for f in &pm.faces {
        if f.len() < 3 {
            continue;
        }
        for i in 0..f.len() {
            *directed.entry((f[i], f[(i + 1) % f.len()])).or_default() += 1;
        }
    }
    for (fi, f) in pm.faces.iter().enumerate() {
        if f.len() < 3 {
            if let Some(c) = poly_comp[fi] {
                comp_closed_consistent[c] = false;
            }
        }
    }
    for (&(a, b), inc_faces) in &ef {
        if inc_faces.len() != 2
            || directed.get(&(a, b)).copied().unwrap_or(0) != 1
            || directed.get(&(b, a)).copied().unwrap_or(0) != 1
            || poly_comp[inc_faces[0].0 as usize] != poly_comp[inc_faces[1].0 as usize]
            || poly_comp[inc_faces[0].0 as usize].is_none()
        {
            for &(fi, _) in inc_faces {
                if let Some(c) = poly_comp[fi as usize] {
                    comp_closed_consistent[c] = false;
                }
            }
        }
    }

    let mut comp_lo = vec![[f64::INFINITY; 3]; nc];
    let mut comp_hi = vec![[f64::NEG_INFINITY; 3]; nc];
    let mut best_area2 = vec![-1.0f64; nc];
    let mut best_face = vec![0usize; nc];
    for (f, t) in w_tris.iter().enumerate() {
        let comp = lab[f] as usize;
        for &v in t {
            let p = pos[v as usize];
            for k in 0..3 {
                comp_lo[comp][k] = comp_lo[comp][k].min(p[k]);
                comp_hi[comp][k] = comp_hi[comp][k].max(p[k]);
            }
        }
        let (pa, pb, pc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let area2 = nx * nx + ny * ny + nz * nz;
        if area2 > best_area2[comp] {
            best_area2[comp] = area2;
            best_face[comp] = f;
        }
    }
    let mut vol = vec![0.0f64; nc];
    for (f, t) in w_tris.iter().enumerate() {
        let comp = lab[f] as usize;
        let o = [
            0.5 * (comp_lo[comp][0] + comp_hi[comp][0]),
            0.5 * (comp_lo[comp][1] + comp_hi[comp][1]),
            0.5 * (comp_lo[comp][2] + comp_hi[comp][2]),
        ];
        let (pa, pb, pc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        let a = [pa[0] - o[0], pa[1] - o[1], pa[2] - o[2]];
        let b = [pb[0] - o[0], pb[1] - o[1], pb[2] - o[2]];
        let cc = [pc[0] - o[0], pc[1] - o[1], pc[2] - o[2]];
        vol[comp] +=
            (a[0] * (b[1] * cc[2] - b[2] * cc[1]) - a[1] * (b[0] * cc[2] - b[2] * cc[0]) + a[2] * (b[0] * cc[1] - b[1] * cc[0])) / 6.0;
    }
    let comp_diag: Vec<f64> = (0..nc)
        .map(|k| {
            ((comp_hi[k][0] - comp_lo[k][0]).powi(2)
                + (comp_hi[k][1] - comp_lo[k][1]).powi(2)
                + (comp_hi[k][2] - comp_lo[k][2]).powi(2))
            .sqrt()
        })
        .collect();
    let comp_eps: Vec<f64> = comp_diag.iter().map(|d| 1e-9 * d.powi(3)).collect();

    let mut flip_comp = vec![false; nc];
    let mut flipped = 0usize;
    for k in 0..nc {
        if !comp_closed_consistent[k] || !vol[k].is_finite() || vol[k] >= -comp_eps[k] {
            continue;
        }
        let tf = w_tris[best_face[k]];
        let (pa, pb, pc) = (pos[tf[0] as usize], pos[tf[1] as usize], pos[tf[2] as usize]);
        let pt = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0];
        let candidate_shell: Vec<bool> = (0..nc)
            .map(|j| {
                let pad = 1e-12 * comp_diag[j];
                j != k
                    && comp_closed_consistent[j]
                    && vol[j].abs() > comp_eps[j]
                    && (0..3).all(|d| pt[d] >= comp_lo[j][d] - pad && pt[d] <= comp_hi[j][d] + pad)
            })
            .collect();
        let enclosed = if !candidate_shell.iter().any(|&x| x) {
            false
        } else {
            let mut omega = 0.0f64;
            for (f, t) in w_tris.iter().enumerate() {
                if candidate_shell[lab[f] as usize] {
                    omega += crate::watertight::solid_angle_tri(
                        pt,
                        pos[t[0] as usize],
                        pos[t[1] as usize],
                        pos[t[2] as usize],
                    );
                }
            }
            omega / (4.0 * std::f64::consts::PI) >= 0.5
        };
        if !enclosed {
            flip_comp[k] = true;
            flipped += 1;
        }
    }
    if flipped > 0 {
        for (fi, f) in pm.faces.iter_mut().enumerate() {
            if poly_comp[fi].is_some_and(|c| flip_comp[c]) {
                f[1..].reverse();
            }
        }
    }
    flipped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_face_does_not_panic_triangulate_or_check() {
        let pm = PolyMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![vec![], vec![0, 1, 2]],
        };
        let (tm, map) = pm.triangulate_with_map();
        assert_eq!(tm.triangles.len(), 1);
        assert_eq!(map, vec![1]);
        let c = pm.check();
        assert_eq!(c.faces, 2);
        assert!(c.degenerate_faces >= 1);
    }

    fn box_poly(scale: f64, shift: [f64; 3], invert: bool) -> PolyMesh {
        let s = 0.5 * scale;
        let pos = vec![
            [-s + shift[0], -s + shift[1], -s + shift[2]],
            [s + shift[0], -s + shift[1], -s + shift[2]],
            [s + shift[0], s + shift[1], -s + shift[2]],
            [-s + shift[0], s + shift[1], -s + shift[2]],
            [-s + shift[0], -s + shift[1], s + shift[2]],
            [s + shift[0], -s + shift[1], s + shift[2]],
            [s + shift[0], s + shift[1], s + shift[2]],
            [-s + shift[0], s + shift[1], s + shift[2]],
        ];
        let mut faces = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![2, 3, 7, 6],
            vec![1, 2, 6, 5],
            vec![3, 0, 4, 7],
        ];
        if invert {
            for f in &mut faces {
                f[1..].reverse();
            }
        }
        PolyMesh { positions: pos, faces }
    }

    #[test]
    fn triangulate_with_map_survives_empty_and_short_faces() {
        let mut m = box_poly(1.0, [0.0; 3], false);
        let base = m.triangulate_with_map().1.len();
        m.faces.push(vec![]);
        m.faces.push(vec![0]);
        m.faces.push(vec![0, 1]);
        let (t, map) = m.triangulate_with_map();
        assert_eq!(map.len(), base);
        assert_eq!(t.triangles.len(), base);
    }

    fn merge_poly(a: &PolyMesh, b: &PolyMesh) -> PolyMesh {
        let off = a.positions.len() as u32;
        let mut positions = a.positions.clone();
        positions.extend_from_slice(&b.positions);
        let mut faces = a.faces.clone();
        faces.extend(b.faces.iter().map(|f| f.iter().map(|&v| v + off).collect()));
        PolyMesh { positions, faces }
    }

    #[test]
    fn triangulate_skips_degenerate_faces_without_panic() {
        let m = PolyMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![vec![], vec![0], vec![0, 1], vec![0, 1, 2]],
        };
        let (t, map) = m.triangulate_with_map();
        assert_eq!(t.triangles.len(), 1);
        assert_eq!(map, vec![3]);
    }

    #[test]
    fn orient_exposed_inverted_flips_disjoint_inverted_part_but_keeps_cavity() {
        // 1. Disjoint exposed inverted small box next to a larger outward box: flipped outward.
        let mut disjoint = merge_poly(&box_poly(4.0, [0.0, 0.0, 0.0], false), &box_poly(0.5, [5.0, 0.0, 0.0], true));
        assert!(!crate::watertight::topo_summary(&disjoint.triangulate()).watertight);
        assert_eq!(orient_exposed_inverted_components(&mut disjoint), 1);
        let s = crate::watertight::topo_summary(&disjoint.triangulate());
        assert!(s.watertight && s.nonpositive_volume_components == 0, "{s:?}");
        assert!(is_valid(&disjoint));

        // 2. Enclosed inward cavity box inside an outward outer box: NOT flipped.
        let mut hollow = merge_poly(&box_poly(4.0, [0.0, 0.0, 0.0], false), &box_poly(1.0, [0.0, 0.0, 0.0], true));
        let before = hollow.faces.clone();
        assert_eq!(orient_exposed_inverted_components(&mut hollow), 0);
        assert_eq!(hollow.faces, before);
        let sh = crate::watertight::topo_summary(&hollow.triangulate());
        assert!(sh.watertight && sh.nonpositive_volume_components == 1, "{sh:?}");
    }
}
