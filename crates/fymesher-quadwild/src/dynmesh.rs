// SPDX-License-Identifier: GPL-3.0-or-later
//! A triangle mesh that traces are inserted into (edge splits), with the per-face cross-field.
//!
//! QuadWild (Pietroni et al. 2021) traces field-aligned separatrices and splits the mesh along them so every patch
//! boundary is a chain of mesh edges. This module holds that mutable mesh: directed-edge -> face map, vertex -> faces,
//! the cut-edge set (feature edges + inserted traces) and the face field (one representative direction per face; the
//! other three are its quarter turns about the face normal). Generic: nothing here knows any shape.

use fymesher_core::math::*;
use fymesher_core::mesh::{ekey, TriMesh};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Who owns a cut edge.
pub const FEATURE: usize = usize::MAX;
pub const BORDER: usize = usize::MAX - 1;

#[derive(Clone)]
pub struct DynMesh {
    pub pos: Vec<V3>,
    pub tri: Vec<[u32; 3]>,
    /// Unit field direction per face (in the face plane).
    pub dir: Vec<V3>,
    /// Unit face normal (of the original face the piece came from).
    pub nrm: Vec<V3>,
    /// Directed edge (a, b) -> the face that runs a -> b.
    pub he: HashMap<(u32, u32), u32>,
    pub vf: Vec<Vec<u32>>,
    /// Undirected cut edge -> owner (trace id, `FEATURE` or `BORDER`).
    pub cut: HashMap<(u32, u32), usize>,
    /// Number of cut edges at each vertex.
    pub cut_deg: Vec<u32>,
}

pub fn wrap_quarter(a: f64) -> f64 {
    let mut x = (a + FRAC_PI_4).rem_euclid(FRAC_PI_2) - FRAC_PI_4;
    if x <= -FRAC_PI_4 {
        x += FRAC_PI_2;
    }
    x
}

impl DynMesh {
    pub fn new(m: &TriMesh, face_dirs: &[V3]) -> Self {
        let nf = m.n_faces();
        let mut nrm = Vec::with_capacity(nf);
        let mut dir = Vec::with_capacity(nf);
        for f in 0..nf {
            let (a, b, c) = m.tri(f);
            let n = normalize(cross(sub(b, a), sub(c, a)));
            let d0 = face_dirs.get(f).copied().unwrap_or([1.0, 0.0, 0.0]);
            let mut d = sub(d0, scale(n, dot(d0, n)));
            if norm(d) < 1e-12 {
                d = sub(b, a);
            }
            nrm.push(n);
            dir.push(normalize(d));
        }
        let mut he = HashMap::with_capacity(3 * nf);
        let mut vf = vec![Vec::new(); m.n_verts()];
        for (f, t) in m.triangles.iter().enumerate() {
            for k in 0..3 {
                he.insert((t[k], t[(k + 1) % 3]), f as u32);
                vf[t[k] as usize].push(f as u32);
            }
        }
        let mut dm = DynMesh { pos: m.positions.clone(), tri: m.triangles.clone(), dir, nrm, he, vf, cut: HashMap::new(), cut_deg: vec![0; m.n_verts()] };
        // open borders are cuts (a patch can end there)
        let border: Vec<(u32, u32)> = dm.he.keys().filter(|&&(a, b)| !dm.he.contains_key(&(b, a))).map(|&(a, b)| ekey(a, b)).collect();
        for e in border {
            dm.set_cut(e.0, e.1, BORDER);
        }
        dm
    }

    pub fn n_verts(&self) -> usize {
        self.pos.len()
    }

    pub fn is_cut(&self, a: u32, b: u32) -> bool {
        self.cut.contains_key(&ekey(a, b))
    }

    pub fn set_cut(&mut self, a: u32, b: u32, owner: usize) {
        if self.cut.insert(ekey(a, b), owner).is_none() {
            self.cut_deg[a as usize] += 1;
            self.cut_deg[b as usize] += 1;
        }
    }

    pub fn clear_cut(&mut self, a: u32, b: u32) {
        if self.cut.remove(&ekey(a, b)).is_some() {
            self.cut_deg[a as usize] -= 1;
            self.cut_deg[b as usize] -= 1;
        }
    }

    pub fn has_edge(&self, a: u32, b: u32) -> bool {
        self.he.contains_key(&(a, b)) || self.he.contains_key(&(b, a))
    }

    /// The face rotated so that `v` comes first: (v, a, b).
    pub fn rot(&self, f: u32, v: u32) -> [u32; 3] {
        let t = self.tri[f as usize];
        let k = t.iter().position(|&x| x == v).expect("vertex in face");
        [t[k], t[(k + 1) % 3], t[(k + 2) % 3]]
    }

    /// Faces around `v` in counter-clockwise order (seen from outside), and whether the fan is closed. For face
    /// (v, a, b) the next face CCW holds the directed edge v -> b.
    pub fn fan(&self, v: u32) -> (Vec<u32>, bool) {
        let faces = &self.vf[v as usize];
        if faces.is_empty() {
            return (Vec::new(), false);
        }
        // rewind to the start of an open fan
        let mut start = faces[0];
        let mut closed = false;
        let mut guard = 0;
        loop {
            let [_, a, _] = self.rot(start, v);
            match self.he.get(&(a, v)) {
                Some(&pf) if pf == faces[0] => {
                    closed = true;
                    break;
                }
                Some(&pf) => {
                    start = pf;
                }
                None => break,
            }
            guard += 1;
            if guard > faces.len() + 1 {
                break;
            }
        }
        if closed {
            start = faces[0];
        }
        let mut out = vec![start];
        let mut cur = start;
        loop {
            let [_, _, b] = self.rot(cur, v);
            match self.he.get(&(v, b)) {
                Some(&nf) if nf == start => break,
                Some(&nf) => {
                    if out.len() > faces.len() {
                        break;
                    }
                    out.push(nf);
                    cur = nf;
                }
                None => break,
            }
        }
        (out, closed)
    }

    /// Angle of a vector in the face's field frame (field direction = 0).
    pub fn angle_in(&self, f: u32, d: V3) -> f64 {
        let fi = f as usize;
        let p = cross(self.nrm[fi], self.dir[fi]);
        dot(d, p).atan2(dot(d, self.dir[fi]))
    }

    /// The field direction of face f at relative angle `a` (a multiple of pi/2 for a field direction).
    pub fn dir_at(&self, f: u32, a: f64) -> V3 {
        let fi = f as usize;
        let p = cross(self.nrm[fi], self.dir[fi]);
        add(scale(self.dir[fi], a.cos()), scale(p, a.sin()))
    }

    /// Corner angle of face f at vertex v.
    pub fn corner_angle(&self, f: u32, v: u32) -> f64 {
        let [_, a, b] = self.rot(f, v);
        let pv = self.pos[v as usize];
        let (da, db) = (normalize(sub(self.pos[a as usize], pv)), normalize(sub(self.pos[b as usize], pv)));
        dot(da, db).clamp(-1.0, 1.0).acos()
    }

    /// Field rotation (matched, in (-pi/4, pi/4]) crossing from face f to face g over the spoke v -> s.
    pub fn crossing_rotation(&self, f: u32, g: u32, v: u32, s: u32) -> f64 {
        let d = sub(self.pos[s as usize], self.pos[v as usize]);
        wrap_quarter(self.angle_in(f, d) - self.angle_in(g, d))
    }

    /// Field index x 4 of an interior vertex (0 regular; +1 valence 3; -1 valence 5).
    pub fn index4(&self, v: u32) -> i32 {
        let (fan, closed) = self.fan(v);
        if !closed || fan.len() < 3 {
            return 0;
        }
        let mut sum = 0.0;
        let mut ang = 0.0;
        for (j, &f) in fan.iter().enumerate() {
            let g = fan[(j + 1) % fan.len()];
            let [_, _, b] = self.rot(f, v);
            ang += self.corner_angle(f, v);
            sum += self.crossing_rotation(f, g, v, b);
        }
        (4.0 * (sum + TAU - ang) / TAU).round() as i32
    }

    /// Split edge (a, b) at parameter t (0 = a): returns the new vertex. Cut ownership, field and normals carry over.
    pub fn split_edge(&mut self, a: u32, b: u32, t: f64) -> u32 {
        let x = self.pos.len() as u32;
        let p = lerp(self.pos[a as usize], self.pos[b as usize], t);
        self.pos.push(p);
        self.vf.push(Vec::new());
        self.cut_deg.push(0);
        let owner = self.cut.get(&ekey(a, b)).copied();
        if owner.is_some() {
            self.clear_cut(a, b);
        }
        for (u, w) in [(a, b), (b, a)] {
            let Some(&f) = self.he.get(&(u, w)) else { continue };
            // f = (u, w, c) -> (u, x, c) and new (x, w, c)
            let [_, _, c] = self.rot(f, u);
            let g = self.tri.len() as u32;
            self.tri[f as usize] = [u, x, c];
            self.tri.push([x, w, c]);
            self.dir.push(self.dir[f as usize]);
            self.nrm.push(self.nrm[f as usize]);
            self.he.remove(&(u, w));
            self.he.insert((u, x), f);
            self.he.insert((x, c), f);
            self.he.insert((x, w), g);
            self.he.insert((w, c), g);
            self.he.insert((c, x), g);
            // vertex -> faces
            let vw = &mut self.vf[w as usize];
            if let Some(k) = vw.iter().position(|&h| h == f) {
                vw[k] = g;
            }
            self.vf[c as usize].push(g);
            self.vf[x as usize].push(f);
            self.vf[x as usize].push(g);
        }
        if let Some(o) = owner {
            self.set_cut(a, x, o);
            self.set_cut(x, b, o);
        }
        x
    }

    pub fn to_trimesh(&self) -> TriMesh {
        TriMesh { positions: self.pos.clone(), triangles: self.tri.clone() }
    }
}

impl DynMesh {
    /// Cut neighbours of v.
    pub fn cut_neighbours(&self, v: u32) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for &f in &self.vf[v as usize] {
            for w in self.tri[f as usize] {
                if w != v && self.is_cut(v, w) && !out.contains(&w) {
                    out.push(w);
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Point reached walking along the cut graph from v through its neighbour a (away from v) for `reach` length or
    /// until a vertex whose cut degree is not 2.
    pub fn walk_cut(&self, v: u32, a: u32, reach: f64) -> V3 {
        let (mut prev, mut cur) = (v, a);
        let mut len = dist(self.pos[v as usize], self.pos[a as usize]);
        let mut guard = 0;
        while len < reach && self.cut_deg[cur as usize] == 2 && guard < 10_000 {
            let nb = self.cut_neighbours(cur);
            let Some(&nx) = nb.iter().find(|&&w| w != prev) else { break };
            len += dist(self.pos[cur as usize], self.pos[nx as usize]);
            prev = cur;
            cur = nx;
            guard += 1;
        }
        self.pos[cur as usize]
    }

    /// A regular vertex on one curve (cut degree 2, field index 0) whose curve turns by less than 45 degrees over
    /// chords of `reach` each way: a straight pass-through (2 quarter turns on each side), whatever the mesh-scale
    /// zigzag of the curve.
    pub fn is_flat_pass(&self, v: u32, reach: f64) -> bool {
        if reach <= 0.0 || self.cut_deg[v as usize] != 2 || self.index4(v) != 0 {
            return false;
        }
        let nb = self.cut_neighbours(v);
        if nb.len() != 2 {
            return false;
        }
        let pv = self.pos[v as usize];
        let (pa, pb) = (self.walk_cut(v, nb[0], reach), self.walk_cut(v, nb[1], reach));
        let (da, db) = (sub(pv, pa), sub(pb, pv));
        if norm(da) < 1e-12 || norm(db) < 1e-12 {
            return false;
        }
        dot(normalize(da), normalize(db)) > std::f64::consts::FRAC_1_SQRT_2
    }
}

/// Relative angle helpers for a sector of a vertex fan.
pub struct Sector {
    /// Faces of the sector in CCW order.
    pub faces: Vec<u32>,
    /// Continued field-relative angle of the start spoke and of each face's start spoke.
    pub lo: Vec<f64>,
    /// Continued angle at the end of each face.
    pub hi: Vec<f64>,
    /// Local relative angle of each face's start spoke (in that face's frame).
    pub local0: Vec<f64>,
}

impl Sector {
    /// Sector of `v` running CCW over `faces` (consecutive in the fan).
    pub fn new(m: &DynMesh, v: u32, faces: &[u32]) -> Self {
        let mut lo = Vec::with_capacity(faces.len());
        let mut hi = Vec::with_capacity(faces.len());
        let mut local0 = Vec::with_capacity(faces.len());
        let pv = m.pos[v as usize];
        let mut cur = 0.0;
        for (j, &f) in faces.iter().enumerate() {
            let [_, a, _] = m.rot(f, v);
            let l0 = m.angle_in(f, sub(m.pos[a as usize], pv));
            if j == 0 {
                cur = l0;
            } else {
                let pf = faces[j - 1];
                cur -= m.crossing_rotation(pf, f, v, a);
            }
            lo.push(cur);
            local0.push(l0);
            cur += m.corner_angle(f, v);
            hi.push(cur);
        }
        Sector { faces: faces.to_vec(), lo, hi, local0 }
    }

    pub fn total(&self) -> f64 {
        match (self.lo.first(), self.hi.last()) {
            (Some(a), Some(b)) => b - a,
            _ => 0.0,
        }
    }

    /// Quarter turns of the sector (field units).
    pub fn quarters(&self) -> i32 {
        (self.total() / FRAC_PI_2).round() as i32
    }

    /// The 3D field direction at continued angle `t` and the face it starts in.
    pub fn direction_at(&self, m: &DynMesh, t: f64) -> Option<(u32, V3)> {
        if self.faces.is_empty() {
            return None;
        }
        let mut best = (f64::INFINITY, 0usize);
        for j in 0..self.faces.len() {
            let d = if t < self.lo[j] { self.lo[j] - t } else if t > self.hi[j] { t - self.hi[j] } else { 0.0 };
            if d < best.0 {
                best = (d, j);
            }
        }
        let j = best.1;
        // keep it strictly inside the wedge
        let span = self.hi[j] - self.lo[j];
        let tt = t.clamp(self.lo[j] + 0.02 * span, self.hi[j] - 0.02 * span);
        let local = tt - self.lo[j] + self.local0[j];
        Some((self.faces[j], m.dir_at(self.faces[j], local)))
    }

    /// The continued angle of the start spoke snapped to a field direction.
    pub fn base(&self) -> f64 {
        (self.lo[0] / FRAC_PI_2).round() * FRAC_PI_2
    }
}

/// Split a vertex fan at cut spokes into sectors (each a list of consecutive faces). A fan without cut spokes is one
/// sector (`closed_free` = true).
pub fn sectors(m: &DynMesh, v: u32) -> (Vec<Vec<u32>>, bool) {
    let (fan, closed) = m.fan(v);
    if fan.is_empty() {
        return (Vec::new(), false);
    }
    // spoke at the start of face j: rot(f, v)[1]
    let starts: Vec<bool> = fan.iter().map(|&f| m.is_cut(v, m.rot(f, v)[1])).collect();
    if closed {
        let k0 = starts.iter().position(|&s| s);
        let Some(k0) = k0 else { return (vec![fan], true) };
        let n = fan.len();
        let mut out: Vec<Vec<u32>> = Vec::new();
        for j in 0..n {
            let idx = (k0 + j) % n;
            if starts[idx] || out.is_empty() {
                out.push(Vec::new());
            }
            out.last_mut().unwrap().push(fan[idx]);
        }
        (out, false)
    } else {
        let mut out: Vec<Vec<u32>> = Vec::new();
        for (j, &f) in fan.iter().enumerate() {
            if j == 0 || starts[j] {
                out.push(Vec::new());
            }
            out.last_mut().unwrap().push(f);
        }
        (out, false)
    }
}

/// Angle helper for tests and reports.
pub fn deg(r: f64) -> f64 {
    r * 180.0 / PI
}

/// Feature-line clean-up before tracing (generic, scale-aware): close gaps between dangling feature ends closer than
/// `gap_r` (shortest non-cut edge path; nearest pairs first, facing pairs preferred), then drop dangling spurs shorter
/// than `spur_len` (and isolated chains shorter than 2 x `spur_len`). Returns (gaps closed, spur edges dropped).
pub fn clean_features(m: &mut DynMesh, gap_r: f64, spur_len: f64) -> (usize, usize) {
    let mut closed = 0;
    if gap_r > 0.0 {
        let ends: Vec<u32> = (0..m.n_verts() as u32).filter(|&v| m.cut_deg[v as usize] == 1).collect();
        let out_dir = |m: &DynMesh, v: u32| -> V3 {
            let nb = m.cut_neighbours(v);
            match nb.first() {
                Some(&q) => normalize(sub(m.pos[v as usize], m.walk_cut(v, q, gap_r * 0.5))),
                None => [0.0; 3],
            }
        };
        let mut pairs: Vec<(f64, u32, u32)> = Vec::new();
        for (i, &a) in ends.iter().enumerate() {
            for &b in &ends[i + 1..] {
                let d = dist(m.pos[a as usize], m.pos[b as usize]);
                if d < gap_r {
                    let (oa, ob) = (out_dir(m, a), out_dir(m, b));
                    let ab = normalize(sub(m.pos[b as usize], m.pos[a as usize]));
                    // facing: a points toward b and b toward a
                    let facing = dot(oa, ab) > 0.0 && dot(ob, ab) < 0.0;
                    pairs.push((if facing { d } else { d * 3.0 }, a, b));
                }
            }
        }
        pairs.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap().then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        for (_, a, b) in pairs {
            if m.cut_deg[a as usize] != 1 || m.cut_deg[b as usize] != 1 {
                continue;
            }
            if let Some(path) = shortest_free_path(m, a, b, 2.0 * gap_r) {
                let mut prev = a;
                for &w in &path {
                    m.set_cut(prev, w, FEATURE);
                    prev = w;
                }
                closed += 1;
            }
        }
    }
    let mut dropped = 0;
    if spur_len > 0.0 {
        loop {
            let mut changed = false;
            let ends: Vec<u32> = (0..m.n_verts() as u32).filter(|&v| m.cut_deg[v as usize] == 1).collect();
            for a in ends {
                if m.cut_deg[a as usize] != 1 || m.cut.values().next().is_none() {
                    continue;
                }
                // walk the chain to the first vertex with degree != 2
                let mut chain = vec![a];
                let (mut prev, mut cur) = (a, m.cut_neighbours(a)[0]);
                let mut len = dist(m.pos[a as usize], m.pos[cur as usize]);
                chain.push(cur);
                while m.cut_deg[cur as usize] == 2 && len < 2.0 * spur_len {
                    let nb = m.cut_neighbours(cur);
                    let Some(&nx) = nb.iter().find(|&&w| w != prev) else { break };
                    len += dist(m.pos[cur as usize], m.pos[nx as usize]);
                    prev = cur;
                    cur = nx;
                    chain.push(cur);
                }
                let isolated = m.cut_deg[cur as usize] == 1;
                let owners_feature = chain.windows(2).all(|w| m.cut.get(&ekey(w[0], w[1])) == Some(&FEATURE));
                if owners_feature && (len < spur_len || isolated && len < 2.0 * spur_len) {
                    for w in chain.windows(2) {
                        m.clear_cut(w[0], w[1]);
                        dropped += 1;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
    (closed, dropped)
}

/// Shortest path a -> b over edges that are not cuts and through vertices that are not on a cut (except b).
pub fn shortest_free_path(m: &DynMesh, a: u32, b: u32, max_len: f64) -> Option<Vec<u32>> {
    let mut best: HashMap<u32, (f64, u32)> = HashMap::new();
    best.insert(a, (0.0, a));
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u32)>> = std::collections::BinaryHeap::new();
    heap.push(std::cmp::Reverse((0, a)));
    while let Some(std::cmp::Reverse((dk, v))) = heap.pop() {
        let dv = f64::from_bits(dk);
        if dv > best[&v].0 {
            continue;
        }
        if v == b {
            let mut path = vec![b];
            let mut cur = b;
            while best[&cur].1 != a {
                cur = best[&cur].1;
                path.push(cur);
            }
            path.reverse();
            return Some(path);
        }
        if v != a && m.cut_deg[v as usize] > 0 {
            continue;
        }
        for &f in &m.vf[v as usize] {
            for w in m.tri[f as usize] {
                if w == v || m.is_cut(v, w) {
                    continue;
                }
                let nd = dv + dist(m.pos[v as usize], m.pos[w as usize]);
                if nd <= max_len && best.get(&w).map(|x| nd < x.0).unwrap_or(true) {
                    best.insert(w, (nd, v));
                    heap.push(std::cmp::Reverse((nd.to_bits(), w)));
                }
            }
        }
    }
    None
}
