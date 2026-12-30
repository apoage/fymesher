//! FYM-RM1f: per-shell orientation of CLOSED components, for the opt-in guarded remesh (`remesh --guarded`).
//!
//! Two pieces, both on the POSITION-welded copy (the weld of [`crate::watertight`]: bit-identical f32 positions are one
//! vertex, faces that repeat a vertex after the weld are skipped):
//!
//! * [`orient_repaired_shells_outward`]: after `clean::repair_manifold` (which orients each component by the AREA
//!   MAJORITY of its original winding and has no outward test), a closed component that the repair RE-WOUND (some of
//!   its faces changed winding) and that is inside-out (own signed volume `< -1e-9 * diag^3`) is decided against the
//!   FINAL orientation of the shells that enclose it (FYM-RM1g): enclosure is tested sign-normalised at up to 33
//!   face centroids per shell, enclosing shells are decided first; an exposed candidate is reversed, one whose
//!   innermost enclosing shell ends outward is kept (a cavity), one inside an alternating chain that ends inward is
//!   reversed, anything else (mixed samples, a non-alternating chain) is AMBIGUOUS and nothing is reversed (the
//!   guarded driver then refuses the input, exit 2). Positive shells and untouched components (a consistently wound
//!   inside-out input) are never reversed. `clean::repair_manifold` itself is unchanged. Unsampled crossings or
//!   tangencies can escape the ambiguity test; a positive immediate parent ends the chain walk.
//! * [`orientation_check`]: every closed 3D shell of the OUTPUT is matched to closed shells of the SOURCE by the
//!   nearest source face at up to 9 of its face centroids (8 spread over its face order + its largest face), and the
//!   signs of their own volumes are compared. A positive source shell that comes out negative is a NEW inside-out
//!   shell whether it is exposed or nested inside another shell (the watertight cavity rule accepts any enclosed
//!   negative shell, so it cannot see a nested one); a negative source shell that comes out positive is a FLIPPED
//!   cavity / inside-out shell. FYM-RM1h: a negative source shell that lay inside another closed source shell and
//!   comes out negative but inside NO closed output shell is an EXPOSED former cavity (its parent was lost: a solid
//!   became an exposed inside-out shell) and fails; a negative shell with the same containment on both sides is
//!   inherited (a cavity that stays enclosed, or an inside-out part that was and stays exposed). Containment is
//!   judged per enclosing shell (|winding| >= 0.5 of that shell alone, either orientation) at ONE probe point, the
//!   centroid of the shell's largest face. When the samples match several source shells whose verdicts differ and
//!   one of those verdicts fails, the shell is `ambiguous_lineage` and fails (the plurality is not taken as the
//!   lineage); a split between shells of one verdict is not ambiguous and the plurality (ties to the lowest label)
//!   is reported. Shells whose source match is open or flat (|V| <= eps) are `undetermined` and do not fail the
//!   check. Open output parts are not classified (their sign depends on the origin).
//!
//! Limits (GPT-RM1fr finding 3, not removed): correspondence is geometric (nearest faces, no provenance through the
//! remesh), so an output shell that lands on a different source shell of the same verdict passes; at most 9 samples
//! and one containment probe per shell (intersecting or folded shells can be misjudged); positions are welded by
//! f32 bit pattern; an OUTPUT shell with |V| <= `1e-9 * diag^3` (e.g. a reversed 1e-10-thin box) is flat and not
//! classified at all (neither failed nor undetermined); the check runs on the in-memory output before it is serialised (the saved bytes are not
//! re-read).
//!
//! Single-threaded and deterministic (the BVH breaks ties by id).

use crate::bvh::Bvh;
use crate::edges::{face_components, EdgeTable};
use crate::mesh::TriMesh;
use crate::watertight::{key, solid_angle_tri};

/// Per-component data of a mesh's position-welded copy.
struct Shells {
    /// welded positions
    pos: Vec<[f64; 3]>,
    /// welded faces
    tris: Vec<[u32; 3]>,
    /// welded face -> face of the original mesh
    face_of: Vec<usize>,
    /// component label per welded face
    lab: Vec<u32>,
    nc: usize,
    /// every edge of the component has exactly 2 faces wound opposite
    closed: Vec<bool>,
    /// signed volume about the component's own bbox centre (independent of the origin for a closed component)
    vol: Vec<f64>,
    eps: Vec<f64>,
    lo: Vec<[f64; 3]>,
    hi: Vec<[f64; 3]>,
    /// largest-area welded face of the component (its centroid is the winding probe)
    best: Vec<usize>,
    faces_per: Vec<usize>,
}

impl Shells {
    fn build(m: &TriMesh) -> Self {
        let mut ids: std::collections::HashMap<[u32; 3], u32> = std::collections::HashMap::with_capacity(m.n_verts());
        let mut pos: Vec<[f64; 3]> = Vec::new();
        let remap: Vec<u32> = m
            .positions
            .iter()
            .map(|p| {
                *ids.entry(key(p)).or_insert_with(|| {
                    pos.push(*p);
                    (pos.len() - 1) as u32
                })
            })
            .collect();
        let mut tris = Vec::with_capacity(m.n_faces());
        let mut face_of = Vec::with_capacity(m.n_faces());
        for (f, t) in m.triangles.iter().enumerate() {
            let w = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
            if w[0] != w[1] && w[1] != w[2] && w[0] != w[2] {
                tris.push(w);
                face_of.push(f);
            }
        }
        let et = EdgeTable::build(&tris);
        let (lab, sizes) = face_components(&tris, &et, |_| true);
        let nc = sizes.len();
        let mut closed = vec![true; nc];
        for e in 0..et.len() {
            let s = et.incidences(e);
            if s.len() != 2 || EdgeTable::forward(&tris, s[0]) == EdgeTable::forward(&tris, s[1]) {
                for &inc in s {
                    closed[lab[(inc >> 2) as usize] as usize] = false;
                }
            }
        }
        drop(et);
        let mut lo = vec![[f64::INFINITY; 3]; nc];
        let mut hi = vec![[f64::NEG_INFINITY; 3]; nc];
        let mut best_a = vec![-1.0f64; nc];
        let mut best = vec![0usize; nc];
        let mut faces_per = vec![0usize; nc];
        for (f, t) in tris.iter().enumerate() {
            let c = lab[f] as usize;
            faces_per[c] += 1;
            for &v in t {
                let p = pos[v as usize];
                for k in 0..3 {
                    lo[c][k] = lo[c][k].min(p[k]);
                    hi[c][k] = hi[c][k].max(p[k]);
                }
            }
            let (a, b, cc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let a2 = area2(a, b, cc);
            if a2 > best_a[c] {
                best_a[c] = a2;
                best[c] = f;
            }
        }
        let mut vol = vec![0.0f64; nc];
        for (f, t) in tris.iter().enumerate() {
            let c = lab[f] as usize;
            let o = [0.5 * (lo[c][0] + hi[c][0]), 0.5 * (lo[c][1] + hi[c][1]), 0.5 * (lo[c][2] + hi[c][2])];
            let sub = |p: [f64; 3]| [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
            let (a, b, cc) = (sub(pos[t[0] as usize]), sub(pos[t[1] as usize]), sub(pos[t[2] as usize]));
            vol[c] += (a[0] * (b[1] * cc[2] - b[2] * cc[1]) - a[1] * (b[0] * cc[2] - b[2] * cc[0])
                + a[2] * (b[0] * cc[1] - b[1] * cc[0]))
                / 6.0;
        }
        let eps = (0..nc)
            .map(|c| {
                let d = ((hi[c][0] - lo[c][0]).powi(2) + (hi[c][1] - lo[c][1]).powi(2) + (hi[c][2] - lo[c][2]).powi(2)).sqrt();
                1e-9 * d.powi(3)
            })
            .collect();
        Shells { pos, tris, face_of, lab, nc, closed, vol, eps, lo, hi, best, faces_per }
    }

    /// +1 / -1 for a closed component with |V| > eps, 0 otherwise (open, flat or non-finite).
    fn sign(&self, c: usize) -> i8 {
        if !self.closed[c] || !self.vol[c].is_finite() || self.vol[c].abs() <= self.eps[c] {
            0
        } else if self.vol[c] > 0.0 {
            1
        } else {
            -1
        }
    }

    fn centroid(&self, f: usize) -> [f64; 3] {
        let t = self.tris[f];
        let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
        [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
    }

    /// FYM-RM1h: component `k` lies inside at least one OTHER closed 3D component, judged per component (|winding|
    /// `>= 0.5` at `k`'s probe point from that component alone, either orientation), so an inside-out parent and the
    /// cancelling windings of a deeper chain (outer +, cavity -, island at depth 2: sum 0) still count as enclosure.
    /// One probe point: the centroid of the component's largest face.
    fn contained(&self, k: usize) -> bool {
        let pt = self.centroid(self.best[k]);
        let cand: Vec<bool> = (0..self.nc)
            .map(|j| {
                let dj = ((self.hi[j][0] - self.lo[j][0]).powi(2)
                    + (self.hi[j][1] - self.lo[j][1]).powi(2)
                    + (self.hi[j][2] - self.lo[j][2]).powi(2))
                .sqrt();
                let pad = 1e-12 * dj;
                j != k
                    && self.sign(j) != 0
                    && (0..3).all(|d| pt[d] >= self.lo[j][d] - pad && pt[d] <= self.hi[j][d] + pad)
            })
            .collect();
        if !cand.iter().any(|&x| x) {
            return false;
        }
        let mut omega = vec![0.0f64; self.nc];
        for (f, t) in self.tris.iter().enumerate() {
            let j = self.lab[f] as usize;
            if cand[j] {
                omega[j] += solid_angle_tri(pt, self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
            }
        }
        omega.iter().any(|w| (w / (4.0 * std::f64::consts::PI)).abs() >= 0.5)
    }
}

fn area2(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    n[0] * n[0] + n[1] * n[1] + n[2] * n[2]
}

/// Position-key triple of a face, rotated so the smallest key comes first (winding preserved).
fn rot_key(m: &TriMesh, t: [u32; 3]) -> [[u32; 3]; 3] {
    let k = [key(&m.positions[t[0] as usize]), key(&m.positions[t[1] as usize]), key(&m.positions[t[2] as usize])];
    let i = (0..3).min_by_key(|&i| k[i]).unwrap();
    [k[i], k[(i + 1) % 3], k[(i + 2) % 3]]
}

/// Containment of one closed shell in another, judged at sample points of the inner one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Contain {
    Outside,
    Inside,
    /// the samples disagree, or one is neither clearly inside nor clearly outside (intersecting / touching shells)
    Ambiguous,
}

/// Result of [`orient_repaired_shells_outward`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RepairOrientation {
    /// components reversed to face outward
    pub reversed: usize,
    /// re-wound inside-out components whose nesting could not be resolved (intersecting or touching shells, an
    /// enclosing chain that does not alternate, or an enclosing shell that was not decided first). When this is > 0
    /// NOTHING is reversed (the mesh is left as the repair wrote it) and the guarded caller refuses the input.
    pub ambiguous: usize,
}

impl Shells {
    /// Welded faces of every component, in face order.
    fn members(&self) -> Vec<Vec<usize>> {
        let mut m: Vec<Vec<usize>> = vec![Vec::new(); self.nc];
        for (f, &c) in self.lab.iter().enumerate() {
            m[c as usize].push(f);
        }
        m
    }

    /// Up to `most` evenly spaced face centroids of component `c` plus the centroid of its largest face.
    fn probe_points(&self, members: &[Vec<usize>], c: usize, most: usize) -> Vec<[f64; 3]> {
        let fs = &members[c];
        let n = fs.len().min(most);
        let mut faces: Vec<usize> = (0..n).map(|i| fs[i * fs.len() / n]).collect();
        faces.push(self.best[c]);
        faces.sort_unstable();
        faces.dedup();
        faces.into_iter().map(|f| self.centroid(f)).collect()
    }

    /// Is the shell sampled by `pts` inside closed shell `j`? The winding of `j` is normalised by `j`'s OWN sign, so
    /// the answer does not depend on how `j` is currently wound (a parent that is itself being repaired cannot fake
    /// or hide an enclosure). A closed shell's normalised winding is 0 outside and 1 inside; a sample farther than
    /// 0.25 from both is ambiguous.
    fn contained_in(&self, members: &[Vec<usize>], pts: &[[f64; 3]], j: usize) -> Contain {
        let sj = self.sign(j) as f64;
        let dj = ((self.hi[j][0] - self.lo[j][0]).powi(2)
            + (self.hi[j][1] - self.lo[j][1]).powi(2)
            + (self.hi[j][2] - self.lo[j][2]).powi(2))
        .sqrt();
        let pad = 1e-12 * dj;
        let (mut ins, mut outs) = (0usize, 0usize);
        for pt in pts {
            let v = if (0..3).all(|d| pt[d] >= self.lo[j][d] - pad && pt[d] <= self.hi[j][d] + pad) {
                let mut omega = 0.0;
                for &f in &members[j] {
                    let t = self.tris[f];
                    omega += solid_angle_tri(*pt, self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
                }
                sj * omega / (4.0 * std::f64::consts::PI)
            } else {
                0.0
            };
            if v.abs() <= 0.25 {
                outs += 1;
            } else if (v - 1.0).abs() <= 0.25 {
                ins += 1;
            } else {
                return Contain::Ambiguous;
            }
        }
        match (ins, outs) {
            (0, _) => Contain::Outside,
            (_, 0) => Contain::Inside,
            _ => Contain::Ambiguous,
        }
    }
}

/// See the module doc. `orig` is the mesh BEFORE the repair, `rep` the repaired one (same positions, faces kept or
/// re-wound).
///
/// FYM-RM1g: the decision for a nested shell uses the FINAL orientation of the shells that enclose it, not their
/// pre-flip winding. Enclosure is tested sign-normalised (independent of how the parent is wound), candidates are
/// decided outermost first, and a candidate (re-wound and inside-out) is
/// * reversed when nothing encloses it (exposed, as in RM1f);
/// * kept (a cavity) when its innermost enclosing shell ends up outward;
/// * reversed when its innermost enclosing shell ends up inward and the enclosing chain alternates in sign (an
///   island inside a cavity, or a part of an inside-out input);
/// * ambiguous otherwise (see [`RepairOrientation::ambiguous`]); then nothing is reversed.
///
/// Positive shells are never reversed, and nested shells are never flipped wholesale.
pub fn orient_repaired_shells_outward(orig: &TriMesh, rep: &mut TriMesh) -> RepairOrientation {
    // original winding of every face, by position keys (the repair keeps positions; faces are kept or reversed)
    let mut wound: std::collections::HashSet<[[u32; 3]; 3]> = std::collections::HashSet::with_capacity(orig.n_faces());
    for &t in &orig.triangles {
        wound.insert(rot_key(orig, t));
    }
    let s = Shells::build(rep);
    let mut rewound = vec![false; s.nc];
    for (f, &mf) in s.face_of.iter().enumerate() {
        if !wound.contains(&rot_key(rep, rep.triangles[mf])) {
            rewound[s.lab[f] as usize] = true;
        }
    }
    let cands: Vec<usize> = (0..s.nc).filter(|&c| rewound[c] && s.sign(c) < 0).collect();
    if cands.is_empty() {
        return RepairOrientation::default();
    }
    let members = s.members();
    let mut pts_cache: Vec<Option<Vec<[f64; 3]>>> = vec![None; s.nc];
    let mut pts = |c: usize| -> Vec<[f64; 3]> { pts_cache[c].get_or_insert_with(|| s.probe_points(&members, c, 32)).clone() };
    let mut ambiguous = vec![false; s.nc];
    // enclosing closed shells of every candidate
    let mut containers: Vec<Vec<usize>> = vec![Vec::new(); s.nc];
    for &k in &cands {
        let pk = pts(k);
        for j in 0..s.nc {
            if j == k || s.sign(j) == 0 {
                continue;
            }
            match s.contained_in(&members, &pk, j) {
                Contain::Inside => containers[k].push(j),
                Contain::Outside => {}
                Contain::Ambiguous => ambiguous[k] = true,
            }
        }
    }
    // order of each candidate's enclosing chain: depth of container j = number of the other containers enclosing it;
    // a proper nesting chain has the depths 0, 1, .., n-1
    let mut chain: Vec<Vec<usize>> = vec![Vec::new(); s.nc];
    for &k in &cands {
        if ambiguous[k] || containers[k].is_empty() {
            continue;
        }
        let cs = containers[k].clone();
        let mut depth: Vec<(usize, usize)> = Vec::with_capacity(cs.len());
        for &j in &cs {
            let pj = pts(j);
            let mut d = 0usize;
            for &i in &cs {
                if i == j {
                    continue;
                }
                match s.contained_in(&members, &pj, i) {
                    Contain::Inside => d += 1,
                    Contain::Outside => {}
                    Contain::Ambiguous => ambiguous[k] = true,
                }
            }
            depth.push((d, j));
        }
        depth.sort_unstable();
        if depth.iter().enumerate().any(|(i, &(d, _))| d != i) {
            ambiguous[k] = true;
        }
        chain[k] = depth.into_iter().map(|(_, j)| j).collect();
    }
    let n_amb = cands.iter().filter(|&&k| ambiguous[k]).count();
    if n_amb > 0 {
        return RepairOrientation { reversed: 0, ambiguous: n_amb };
    }
    // decide outermost first, with the final signs of the enclosing shells
    let mut order = cands.clone();
    order.sort_by_key(|&k| (containers[k].len(), k));
    let mut is_cand = vec![false; s.nc];
    for &k in &cands {
        is_cand[k] = true;
    }
    let mut decided = vec![false; s.nc];
    let mut final_sign: Vec<i8> = (0..s.nc).map(|c| s.sign(c)).collect();
    let mut flip = vec![false; s.nc];
    let mut n_amb = 0usize;
    for &k in &order {
        let ch = &chain[k];
        if ch.iter().any(|&j| is_cand[j] && !decided[j]) {
            n_amb += 1;
            decided[k] = true;
            continue;
        }
        let rev = match ch.last() {
            None => true,
            Some(&p) if final_sign[p] > 0 => false,
            Some(_) => {
                if ch.windows(2).all(|w| final_sign[w[0]] != final_sign[w[1]]) {
                    true
                } else {
                    n_amb += 1;
                    false
                }
            }
        };
        if rev {
            flip[k] = true;
            final_sign[k] = 1;
        }
        decided[k] = true;
    }
    if n_amb > 0 {
        return RepairOrientation { reversed: 0, ambiguous: n_amb };
    }
    let n = flip.iter().filter(|&&x| x).count();
    for (f, &mf) in s.face_of.iter().enumerate() {
        if flip[s.lab[f] as usize] {
            rep.triangles[mf].swap(1, 2);
        }
    }
    RepairOrientation { reversed: n, ambiguous: 0 }
}

/// One output shell whose orientation is reported (not the plain positive-to-positive ones).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ShellRecord {
    /// faces of the output shell (welded)
    pub faces: usize,
    /// its own signed volume
    pub volume: f64,
    /// inside at least one other closed shell of the output (FYM-RM1h: |winding| >= 0.5 from that shell alone, at the
    /// centroid of the shell's largest face)
    pub enclosed: bool,
    /// signed volume of the matched source shell (None: no closed 3D source shell matched, or the lineage is
    /// ambiguous)
    pub source_volume: Option<f64>,
    /// FYM-RM1h: the matched negative source shell lay inside another closed source shell (None: not judged, i.e.
    /// the source shell is not negative or the lineage is ambiguous)
    pub source_enclosed: Option<bool>,
    /// `new_inside_out` | `flipped_negative_source` | `exposed_negative_source` | `ambiguous_lineage` |
    /// `inherited_inside_out` | `undetermined`
    pub verdict: &'static str,
    /// FYM-RM1h, `ambiguous_lineage` only: the verdict each distinct matched source shell would give, with its votes
    /// (largest first); empty otherwise
    pub candidates: Vec<(&'static str, usize)>,
}

/// Result of [`orientation_check`] (the `orientation_check` member of the `remesh --guarded` report).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct OrientationCheck {
    /// closed 3D shells of the output that were classified
    pub closed_shells: usize,
    /// output shells with a negative own volume
    pub negative_shells: usize,
    /// positive source shell -> negative output shell (exposed or nested): a new inside-out shell
    pub new_inside_out: usize,
    /// negative source shell (cavity or inherited inside-out) -> positive output shell
    pub flipped_negative_source: usize,
    /// negative source shell -> negative output shell with the same containment (a cavity that stays enclosed, or an
    /// inside-out input part that was and stays exposed)
    pub inherited_inside_out: usize,
    /// FYM-RM1h: negative source shell that lay inside another closed source shell -> negative output shell that lies
    /// inside none (its enclosing parent was lost or it moved out): a solid turned into an exposed inside-out shell
    pub exposed_negative_source: usize,
    /// FYM-RM1h: the nearest-face samples of the output shell matched several source shells whose verdicts differ
    /// and at least one of them fails; no lineage is chosen, the shell fails the check
    pub ambiguous_lineage: usize,
    /// negative output shell whose source match is open or flat
    pub undetermined: usize,
    /// components the input repair re-wound and then reversed to face outward ([`orient_repaired_shells_outward`])
    pub repair_shells_reoriented: usize,
    /// the non-trivial shells, largest first, at most 32
    pub shells: Vec<ShellRecord>,
}

impl OrientationCheck {
    /// The output changed the orientation of at least one closed shell.
    pub fn failed(&self) -> bool {
        self.new_inside_out + self.flipped_negative_source + self.exposed_negative_source + self.ambiguous_lineage > 0
    }
}

/// See the module doc.
pub fn orientation_check(src: &TriMesh, out: &TriMesh) -> OrientationCheck {
    let s = Shells::build(src);
    let o = Shells::build(out);
    let mut r = OrientationCheck::default();
    if s.tris.is_empty() || o.tris.is_empty() {
        return r;
    }
    let bvh = Bvh::from_parts(s.pos.clone(), s.tris.clone());
    // welded faces of each output component, in face order
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); o.nc];
    for (f, &c) in o.lab.iter().enumerate() {
        members[c as usize].push(f);
    }
    let mut src_contained: std::collections::HashMap<usize, bool> = std::collections::HashMap::new();
    for c in 0..o.nc {
        let sg = o.sign(c);
        if sg == 0 {
            continue;
        }
        r.closed_shells += 1;
        if sg < 0 {
            r.negative_shells += 1;
        }
        let fs = &members[c];
        let mut samples: Vec<usize> = (0..8).map(|i| fs[i * fs.len() / 8]).collect();
        samples.push(o.best[c]);
        samples.sort_unstable();
        samples.dedup();
        let mut votes: Vec<(u32, usize)> = Vec::new();
        for &f in &samples {
            if let Some(h) = bvh.closest(o.centroid(f)) {
                let sc = s.lab[h.prim as usize];
                match votes.iter_mut().find(|v| v.0 == sc) {
                    Some(v) => v.1 += 1,
                    None => votes.push((sc, 1)),
                }
            }
        }
        // most votes, ties to the lowest source label
        votes.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        // FYM-RM1h: the verdict every matched source shell would give; output containment only matters (and is only
        // computed) for a negative output shell matched to a negative source shell, source containment is cached
        let mut out_contained: Option<bool> = None;
        let mut verdict_of = |w: usize| -> Option<&'static str> {
            match (s.sign(w), sg) {
                (0, -1) => Some("undetermined"),
                (0, _) => None,
                (1, -1) => Some("new_inside_out"),
                (-1, 1) => Some("flipped_negative_source"),
                (-1, -1) => {
                    let se = *src_contained.entry(w).or_insert_with(|| s.contained(w));
                    let oe = *out_contained.get_or_insert_with(|| o.contained(c));
                    Some(if se && !oe { "exposed_negative_source" } else { "inherited_inside_out" })
                }
                _ => None,
            }
        };
        let cands: Vec<(Option<&'static str>, usize, usize)> =
            votes.iter().map(|&(w, n)| (verdict_of(w as usize), n, w as usize)).collect();
        let failing = |v: Option<&'static str>| {
            matches!(v, Some("new_inside_out" | "flipped_negative_source" | "exposed_negative_source"))
        };
        let split = cands.iter().any(|x| x.0 != cands[0].0) && cands.iter().any(|x| failing(x.0));
        let win = cands.first().map(|x| x.2);
        let verdict = if split {
            "ambiguous_lineage"
        } else {
            match cands.first().and_then(|x| x.0) {
                Some(v) => v,
                None => continue,
            }
        };
        match verdict {
            "undetermined" => r.undetermined += 1,
            "new_inside_out" => r.new_inside_out += 1,
            "flipped_negative_source" => r.flipped_negative_source += 1,
            "exposed_negative_source" => r.exposed_negative_source += 1,
            "ambiguous_lineage" => r.ambiguous_lineage += 1,
            _ => r.inherited_inside_out += 1,
        }
        let judged = !split && win.is_some_and(|w| s.sign(w) < 0);
        r.shells.push(ShellRecord {
            faces: o.faces_per[c],
            volume: o.vol[c],
            enclosed: out_contained.unwrap_or_else(|| o.contained(c)),
            source_volume: win.filter(|&w| !split && s.sign(w) != 0).map(|w| s.vol[w]),
            source_enclosed: win.filter(|_| judged).and_then(|w| src_contained.get(&w).copied()),
            verdict,
            candidates: if split { cands.iter().map(|x| (x.0.unwrap_or("none"), x.1)).collect() } else { Vec::new() },
        });
    }
    r.shells.sort_by(|a, b| b.faces.cmp(&a.faces).then(a.volume.total_cmp(&b.volume)));
    r.shells.truncate(32);
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::icosphere;

    fn shifted(m: &TriMesh, s: f64, d: [f64; 3], flip: bool) -> TriMesh {
        let pos = m.positions.iter().map(|p| [p[0] * s + d[0], p[1] * s + d[1], p[2] * s + d[2]]).collect();
        let tris = m.triangles.iter().map(|t| if flip { [t[0], t[2], t[1]] } else { *t }).collect();
        TriMesh::new(pos, tris)
    }
    fn join(a: &TriMesh, b: &TriMesh) -> TriMesh {
        let off = a.positions.len() as u32;
        let mut pos = a.positions.clone();
        pos.extend_from_slice(&b.positions);
        let mut tris = a.triangles.clone();
        tris.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        TriMesh::new(pos, tris)
    }

    #[test]
    fn same_orientation_passes_and_cavity_is_inherited() {
        let s = icosphere(1.0, 2);
        let cav = join(&s, &shifted(&s, 0.4, [0.0; 3], true));
        let r = orientation_check(&cav, &cav);
        assert!(!r.failed(), "{r:?}");
        assert_eq!((r.closed_shells, r.inherited_inside_out, r.new_inside_out), (2, 1, 0), "{r:?}");
        assert!(r.shells[0].enclosed);
    }

    #[test]
    fn whole_inversion_is_new() {
        let s = icosphere(1.0, 2);
        let r = orientation_check(&s, &shifted(&s, 1.0, [0.0; 3], true));
        assert!(r.failed());
        assert_eq!(r.new_inside_out, 1, "{r:?}");
    }

    #[test]
    fn nested_inversion_is_not_masked_by_the_cavity_rule() {
        // a solid inner part (positive) inside an outer shell; the output inverts the inner part: watertight's cavity
        // rule would accept it (enclosed negative shell), the per-shell check does not
        let s = icosphere(1.0, 2);
        let src = join(&s, &shifted(&s, 0.4, [0.0; 3], false));
        let out = join(&s, &shifted(&s, 0.4, [0.0; 3], true));
        assert!(crate::watertight::topo_summary(&out).watertight, "the cavity rule accepts it (the masked case)");
        let r = orientation_check(&src, &out);
        assert_eq!(r.new_inside_out, 1, "{r:?}");
        assert!(r.shells[0].enclosed);
    }

    #[test]
    fn flipped_cavity_fails() {
        let s = icosphere(1.0, 2);
        let src = join(&s, &shifted(&s, 0.4, [0.0; 3], true));
        let out = join(&s, &shifted(&s, 0.4, [0.0; 3], false));
        let r = orientation_check(&src, &out);
        assert_eq!(r.flipped_negative_source, 1, "{r:?}");
        assert!(r.failed());
    }

    #[test]
    fn repaired_exposed_inside_out_is_reoriented_cavity_and_untouched_are_kept() {
        let s = icosphere(1.0, 2);
        // a component the repair re-wound into inside-out: reversed back
        let mut orig = s.clone();
        for t in orig.triangles.iter_mut().skip(40) {
            t.swap(1, 2);
        }
        let mut rep = shifted(&s, 1.0, [0.0; 3], true); // as if the area majority chose inward
        assert_eq!(orient_repaired_shells_outward(&orig, &mut rep), RepairOrientation { reversed: 1, ambiguous: 0 });
        assert!(crate::watertight::topo_summary(&rep).volume > 0.0);
        // an enclosed cavity the repair re-wound is kept negative
        let mut orig2 = join(&s, &shifted(&s, 0.4, [0.0; 3], false));
        let n = s.triangles.len();
        for t in orig2.triangles.iter_mut().skip(n + 5) {
            t.swap(1, 2);
        }
        let mut rep2 = join(&s, &shifted(&s, 0.4, [0.0; 3], true));
        assert_eq!(orient_repaired_shells_outward(&orig2, &mut rep2), RepairOrientation::default());
        // a consistently wound inside-out input (not re-wound by the repair) is kept as it is
        let inv = shifted(&s, 1.0, [0.0; 3], true);
        let mut rep3 = inv.clone();
        assert_eq!(orient_repaired_shells_outward(&inv, &mut rep3), RepairOrientation::default());
        assert_eq!(rep3.triangles, inv.triangles);
    }

    // ---- FYM-RM1g: nested shells whose parent is itself being repaired (review GPT-RM1fr finding 1) ----
    // `rep` is what the repair wrote; `orig` = `rep` with a few faces of the listed components reversed (so those
    // components count as re-wound). Spheres: `icosphere(r, 2)` = 320 faces, outward.

    const NF: usize = 320;

    /// `m` with faces [k*NF, k*NF + 5) reversed for every component index k in `comps` (components joined in order).
    fn rewound(m: &TriMesh, comps: &[usize]) -> TriMesh {
        let mut o = m.clone();
        for &k in comps {
            for t in o.triangles[k * NF..k * NF + 5].iter_mut() {
                t.swap(1, 2);
            }
        }
        o
    }

    fn sphere(r: f64, c: [f64; 3], inward: bool) -> TriMesh {
        shifted(&icosphere(1.0, 2), r, c, inward)
    }

    fn joined(parts: &[TriMesh]) -> TriMesh {
        let mut m = parts[0].clone();
        for p in &parts[1..] {
            m = join(&m, p);
        }
        m
    }

    /// own-volume sign of component k (faces [k*NF, (k+1)*NF))
    fn part_sign(m: &TriMesh, k: usize) -> f64 {
        let part = TriMesh::new(m.positions.clone(), m.triangles[k * NF..(k + 1) * NF].to_vec());
        crate::watertight::topo_summary(&part).volume.signum()
    }

    #[test]
    fn rm1g_parent_repaired_inward_and_valid_cavity_only_parent_is_reversed() {
        // GPT-RM1fr finding 1: outer outward sphere whose area majority was reversed (the repair wound it INWARD) and
        // a genuine cavity (inward) that also needed repair. 56783a85 reversed BOTH (the cavity saw the parent's
        // pre-flip winding -1 < 0.5 and counted as exposed): 2 reversed, the cavity became a nested solid, and the
        // orientation check then took that as the input. Expected: only the parent is reversed.
        assert_eq!(NF, icosphere(1.0, 2).n_faces());
        let rep0 = joined(&[sphere(1.0, [0.0; 3], true), sphere(0.4, [0.0; 3], true)]);
        let orig = rewound(&rep0, &[0, 1]);
        let mut rep = rep0.clone();
        assert_eq!(orient_repaired_shells_outward(&orig, &mut rep), RepairOrientation { reversed: 1, ambiguous: 0 });
        assert_eq!((part_sign(&rep, 0), part_sign(&rep, 1)), (1.0, -1.0), "outer outward, cavity still a cavity");
        let t = crate::watertight::topo_summary(&rep);
        assert!(t.volume > 0.0 && t.volume < 4.2, "outer minus cavity: {}", t.volume);
    }

    #[test]
    fn rm1g_nested_positive_inside_repaired_parent_is_kept_positive() {
        // an inner SOLID (positive, also re-wound by the repair) inside a parent the repair wound inward: the parent
        // is reversed, the positive inner part is never touched (positives are never flipped)
        let rep0 = joined(&[sphere(1.0, [0.0; 3], true), sphere(0.4, [0.0; 3], false)]);
        let orig = rewound(&rep0, &[0, 1]);
        let mut rep = rep0.clone();
        assert_eq!(orient_repaired_shells_outward(&orig, &mut rep), RepairOrientation { reversed: 1, ambiguous: 0 });
        assert_eq!((part_sign(&rep, 0), part_sign(&rep, 1)), (1.0, 1.0));
    }

    #[test]
    fn rm1g_disconnected_repaired_spheres_are_each_reversed() {
        let rep0 = joined(&[sphere(1.0, [0.0; 3], true), sphere(0.8, [3.0, 0.0, 0.0], true)]);
        let orig = rewound(&rep0, &[0, 1]);
        let mut rep = rep0.clone();
        assert_eq!(orient_repaired_shells_outward(&orig, &mut rep), RepairOrientation { reversed: 2, ambiguous: 0 });
        assert_eq!((part_sign(&rep, 0), part_sign(&rep, 1)), (1.0, 1.0));
    }

    #[test]
    fn rm1g_island_in_cavity_is_reversed_cavity_kept() {
        // outer (+, untouched), cavity (-, untouched), island inside the cavity that the repair wound inward: the
        // enclosing chain + - alternates and ends inward, so the island is an exposed solid and is reversed
        let rep0 = joined(&[sphere(1.0, [0.0; 3], false), sphere(0.6, [0.0; 3], true), sphere(0.3, [0.0; 3], true)]);
        let orig = rewound(&rep0, &[2]);
        let mut rep = rep0.clone();
        assert_eq!(orient_repaired_shells_outward(&orig, &mut rep), RepairOrientation { reversed: 1, ambiguous: 0 });
        assert_eq!((part_sign(&rep, 0), part_sign(&rep, 1), part_sign(&rep, 2)), (1.0, -1.0, 1.0));
    }

    #[test]
    fn rm1g_intersecting_shells_are_ambiguous_and_nothing_is_reversed() {
        // a re-wound inside-out sphere that half overlaps an outward one: part of it is inside, part outside; the
        // nesting is unresolved, nothing is reversed and the guarded driver refuses the input
        let rep0 = joined(&[sphere(1.0, [0.0; 3], false), sphere(1.0, [0.5, 0.0, 0.0], true)]);
        let orig = rewound(&rep0, &[1]);
        let mut rep = rep0.clone();
        let r = orient_repaired_shells_outward(&orig, &mut rep);
        assert_eq!(r, RepairOrientation { reversed: 0, ambiguous: 1 });
        assert_eq!(rep.triangles, rep0.triangles, "the mesh is left as the repair wrote it");
    }

    #[test]
    fn rm1g_non_alternating_inward_chain_is_ambiguous() {
        // two consistently inward (inherited, untouched) concentric shells around a re-wound inward one: the chain
        // - - does not alternate, so the inner shell's frame is unknown: ambiguous, nothing reversed
        let rep0 = joined(&[sphere(1.0, [0.0; 3], true), sphere(0.6, [0.0; 3], true), sphere(0.3, [0.0; 3], true)]);
        let orig = rewound(&rep0, &[2]);
        let mut rep = rep0.clone();
        assert_eq!(orient_repaired_shells_outward(&orig, &mut rep), RepairOrientation { reversed: 0, ambiguous: 1 });
        assert_eq!(rep.triangles, rep0.triangles);
    }

    #[test]
    fn rm1g_inside_out_input_frame_alternates_inner_is_reversed() {
        // a consistently inside-out outer shell (inherited, untouched) around a re-wound inward one: the chain (-)
        // alternates trivially, the inner shell sits in the outer's inverted frame and is reversed (as on 56783a85)
        let rep0 = joined(&[sphere(1.0, [0.0; 3], true), sphere(0.4, [0.0; 3], true)]);
        let orig = rewound(&rep0, &[1]);
        let mut rep = rep0.clone();
        assert_eq!(orient_repaired_shells_outward(&orig, &mut rep), RepairOrientation { reversed: 1, ambiguous: 0 });
        assert_eq!((part_sign(&rep, 0), part_sign(&rep, 1)), (-1.0, 1.0));
    }

    // ---- FYM-RM1h (review GPT-RM1runv / GPT-RM1fr finding 2): containment evidence of negative shells ----

    #[test]
    fn rm1h_cavity_that_lost_its_enclosing_parent_is_exposed_not_inherited() {
        // source: outward sphere around a genuine cavity; output: only the cavity, unchanged (its parent was lost).
        // Before RM1h the unchanged negative shell matched the negative source shell and passed as inherited
        // (failed = false): a solid became an exposed inside-out shell silently.
        let src = joined(&[sphere(1.0, [0.0; 3], false), sphere(0.4, [0.0; 3], true)]);
        let out = sphere(0.4, [0.0; 3], true);
        let r = orientation_check(&src, &out);
        assert!(r.failed(), "a formerly enclosed negative shell that survives exposed must fail: {r:?}");
        assert_eq!((r.exposed_negative_source, r.inherited_inside_out), (1, 0), "{r:?}");
        assert_eq!(r.shells[0].verdict, "exposed_negative_source");
        assert_eq!((r.shells[0].enclosed, r.shells[0].source_enclosed), (false, Some(true)), "{r:?}");
        // GPT-RM1fr finding 3 example: an inverted shrunken outer that lands on the retired cavity matches the cavity
        // exactly (no lineage beyond geometry); it now fails as exposed instead of passing as inherited
        let src2 = joined(&[sphere(1.0, [0.0; 3], false), sphere(0.9, [0.0; 3], true)]);
        let r2 = orientation_check(&src2, &sphere(0.9, [0.0; 3], true));
        assert_eq!(r2.exposed_negative_source, 1, "{r2:?}");
    }

    #[test]
    fn rm1h_inside_out_chain_inner_that_lost_its_parent_is_exposed() {
        // consistently inside-out input (inherited -,-): the inner shell was geometrically inside the outer one; the
        // output keeps only the inner one: its containment changed, it is not an inherited exposed shell
        let src = joined(&[sphere(1.0, [0.0; 3], true), sphere(0.4, [0.0; 3], true)]);
        let r = orientation_check(&src, &sphere(0.4, [0.0; 3], true));
        assert!(r.failed(), "{r:?}");
        assert_eq!(r.exposed_negative_source, 1, "{r:?}");
        // unchanged, the chain passes (the outer is exposed in both, the inner enclosed in both)
        let r2 = orientation_check(&src, &src);
        assert!(!r2.failed(), "{r2:?}");
        assert_eq!(r2.inherited_inside_out, 2, "{r2:?}");
    }

    #[test]
    fn rm1h_exposed_inherited_inside_out_shell_stays_inherited() {
        // the true inherited case: an inside-out shell that was exposed in the source and is exposed in the output
        let src = joined(&[sphere(1.0, [0.0; 3], false), sphere(0.8, [3.0, 0.0, 0.0], true)]);
        let r = orientation_check(&src, &src);
        assert!(!r.failed(), "{r:?}");
        assert_eq!((r.inherited_inside_out, r.new_inside_out), (1, 0), "{r:?}");
        assert!(!r.shells[0].enclosed, "{r:?}");
        let lone = sphere(1.0, [0.0; 3], true);
        let r2 = orientation_check(&lone, &lone);
        assert!(!r2.failed(), "{r2:?}");
        assert_eq!(r2.inherited_inside_out, 1, "{r2:?}");
    }

    #[test]
    fn rm1h_valid_nested_chain_passes() {
        // outer +, cavity -, island +, island's cavity -: unchanged output; both cavities stay enclosed (the island
        // at depth 2 has raw winding 0 from the others, containment is judged per enclosing shell)
        let src = joined(&[
            sphere(1.0, [0.0; 3], false),
            sphere(0.7, [0.0; 3], true),
            sphere(0.45, [0.0; 3], false),
            sphere(0.2, [0.0; 3], true),
        ]);
        let r = orientation_check(&src, &src);
        assert!(!r.failed(), "{r:?}");
        assert_eq!((r.closed_shells, r.inherited_inside_out), (4, 2), "{r:?}");
        assert!(r.shells.iter().all(|s| s.enclosed), "{r:?}");
        // the island and its cavity lost the OUTER parent only (outer + cavity of the source gone): the inner
        // cavity is still enclosed by the island, so it is inherited
        let out = joined(&[sphere(0.45, [0.0; 3], false), sphere(0.2, [0.0; 3], true)]);
        let r2 = orientation_check(&src, &out);
        assert!(!r2.failed(), "{r2:?}");
        assert_eq!(r2.inherited_inside_out, 1, "{r2:?}");
    }

    #[test]
    fn rm1h_split_lineage_between_a_positive_and_a_negative_source_is_not_decided_by_plurality() {
        // two coincident-radius source spheres 0.02 apart, the negative one (B, exposed inside-out, inherited) first
        // so it has the lower label, the positive one (A) second; the output is an inside-out sphere between them:
        // its samples on the +x side match A (-> new inside-out), on the -x side B (-> inherited). The plurality
        // (ties to the lowest label) picks one lineage; whichever it picks, a lineage that fails exists. Both
        // mirror images must fail (one of them passed silently before RM1h).
        for sx in [1.0, -1.0] {
            let b = sphere(1.0, [-0.01 * sx, 0.0, 0.0], true);
            let a = sphere(1.0, [0.01 * sx, 0.0, 0.0], false);
            let src = joined(&[b, a]);
            let out = sphere(1.0, [0.0; 3], true);
            let r = orientation_check(&src, &out);
            assert!(r.failed(), "mirror {sx}: {r:?}");
            assert_eq!((r.ambiguous_lineage, r.new_inside_out, r.inherited_inside_out), (1, 0, 0), "mirror {sx}: {r:?}");
            let rec = &r.shells[0];
            assert_eq!((rec.verdict, rec.source_volume), ("ambiguous_lineage", None), "{r:?}");
            assert!(rec.candidates.len() >= 2 && rec.candidates.iter().any(|c| c.0 == "new_inside_out"), "{r:?}");
        }
        // a split between two source shells of the SAME verdict is not ambiguous (two touching outward spheres
        // remeshed into one outward shell: no failing lineage exists)
        let src = joined(&[sphere(1.0, [-0.01, 0.0, 0.0], false), sphere(1.0, [0.01, 0.0, 0.0], false)]);
        let r = orientation_check(&src, &sphere(1.0, [0.0; 3], false));
        assert!(!r.failed() && r.ambiguous_lineage == 0, "{r:?}");
    }

    #[test]
    fn rm1h_split_lineage_with_an_outward_output_fails_on_ambiguity_alone() {
        // the cross-case of the test above: the same two mirrored sources (negative B first = lower label, positive A
        // second) but an OUTWARD output. A-samples give verdict None (positive -> positive), B-samples give
        // `flipped_negative_source`. No output shell is negative, so only the ambiguity can fail the check; the
        // `None` candidate must still take part in the split (it is reported as "none"). The CLI arms exit 3 on
        // `failed()` alone (--guarded, written output, no flag accepts it), so `negative_shells == 0` must not
        // be what decides.
        for sx in [1.0, -1.0] {
            let b = sphere(1.0, [-0.01 * sx, 0.0, 0.0], true);
            let a = sphere(1.0, [0.01 * sx, 0.0, 0.0], false);
            let src = joined(&[b, a]);
            // radius 0.98, not 1.0: at 1.0 the translated facets are equidistant from the output centroids (exact ties, winner set
            // by roundoff); at 0.98 the nearest-source gap is d2 = +-0.000444 on faces 0 and 80 (~1e15 x roundoff), see margin.py
            let out = sphere(0.98, [0.0; 3], false);
            let r = orientation_check(&src, &out);
            assert_eq!((r.closed_shells, r.negative_shells, r.ambiguous_lineage), (1, 0, 1), "mirror {sx}: {r:?}");
            assert_eq!((r.new_inside_out, r.flipped_negative_source, r.exposed_negative_source), (0, 0, 0), "{r:?}");
            assert_eq!((r.inherited_inside_out, r.undetermined), (0, 0), "{r:?}");
            assert!(r.failed(), "mirror {sx}: {r:?}");
            let rec = &r.shells[0];
            assert_eq!((rec.verdict, rec.source_volume, rec.source_enclosed), ("ambiguous_lineage", None, None), "{r:?}");
            assert_eq!(rec.candidates.len(), 2, "{r:?}");
            for name in ["none", "flipped_negative_source"] {
                assert!(rec.candidates.iter().any(|&(v, n)| v == name && n > 0), "{name}: {r:?}");
            }
        }
        // positive control: the same layout with the negative source made positive (both candidates None) is no
        // split, and the outward output passes
        let src = joined(&[sphere(1.0, [-0.01, 0.0, 0.0], false), sphere(1.0, [0.01, 0.0, 0.0], false)]);
        let r = orientation_check(&src, &sphere(0.98, [0.0; 3], false));
        assert!(!r.failed() && r.ambiguous_lineage == 0 && r.shells.iter().all(|s| s.candidates.is_empty()), "{r:?}");
    }
}

/// FYM-FIX332: orientation of an input before it is remeshed (`quad`). Does nothing to a mesh that is consistently
/// wound and has no exposed inside-out closed part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputOrientation {
    /// faces whose winding was reversed
    pub flipped: usize,
    /// faces dropped because no consistent winding exists for them (the smaller face of an inconsistent edge)
    pub dropped: usize,
}

/// Make `m` consistently wound and every closed part that is not a cavity face outward, on the position-welded copy
/// (so seams of split vertices count as edges). Positions and face order are kept.
///
/// * Faces joined by edges with exactly two faces are made consistent (breadth first; per component the winding of the
///   larger area wins). Where that is impossible (a Moebius strip), [`crate::clean::fix_orientation`] drops the
///   smaller face.
/// * A closed component whose outermost closed shell (itself when there is none) has negative volume is read with its
///   sign reversed: a wholly inward model comes out outward, with its cavities. Read that way, a positive shell is never
///   reversed, and a negative one stays only as a cavity, i.e. directly inside a shell that ends up outward. Directly
///   inside a cavity it is reversed when the chain around it alternates (the alternating-chain rule of
///   [`orient_repaired_shells_outward`]: nested (+, -, -) comes out (+, -, +)); otherwise it is left as it is.
///
/// Open parts keep the area-majority winding (their volume has no sign of their own). Only a shell cleanly inside
/// another counts as nested; one that crosses or touches its neighbour is judged by its own volume.
///
/// None: nothing to do, and nothing was copied.
pub fn orient_input_outward(m: &TriMesh) -> Option<(TriMesh, InputOrientation)> {
    let mut st = InputOrientation::default();
    let mut s = Shells::build(m);
    let area: Vec<f64> = s.tris.iter().map(|t| area2(s.pos[t[0] as usize], s.pos[t[1] as usize], s.pos[t[2] as usize]).sqrt()).collect();
    let et = EdgeTable::build(&s.tris);
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); s.tris.len()];
    let mut inconsistent = false;
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() == 2 {
            let (f0, f1) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            let same = EdgeTable::forward(&s.tris, inc[0]) == EdgeTable::forward(&s.tris, inc[1]);
            inconsistent |= same;
            adj[f0].push((f1, same));
            adj[f1].push((f0, same));
        }
    }
    drop(et);
    if !inconsistent && !s.shells_to_turn().contains(&true) {
        return None;
    }
    let input = &m.triangles;
    let mut out = m.clone();
    let m = &mut out;
    let before = s.tris.clone();
    let mut alive = vec![true; s.tris.len()];
    if inconsistent {
        let mut flip: Vec<Option<bool>> = vec![None; s.tris.len()];
        for seed in 0..s.tris.len() {
            if flip[seed].is_some() {
                continue;
            }
            flip[seed] = Some(false);
            let mut comp = vec![seed];
            let mut head = 0;
            while head < comp.len() {
                let u = comp[head];
                head += 1;
                for &(v, same) in &adj[u] {
                    if flip[v].is_none() {
                        flip[v] = Some((flip[u] == Some(true)) ^ same);
                        comp.push(v);
                    }
                }
            }
            let (mut keep, mut turn) = (0.0, 0.0);
            for &f in &comp {
                if flip[f] == Some(true) { turn += area[f] } else { keep += area[f] }
            }
            for &f in &comp {
                if (flip[f] == Some(true)) != (turn > keep) {
                    s.tris[f].swap(1, 2);
                }
            }
        }
        let strong = vec![false; s.tris.len()];
        st.dropped = crate::clean::fix_orientation(&s.pos, &mut s.tris, &mut alive, &strong, None, true).1;
    }
    // the welded faces as they are now, back on `m`; then the outward test on the consistently wound result
    for f in 0..s.tris.len() {
        if s.tris[f] != before[f] {
            m.triangles[s.face_of[f]].swap(1, 2);
        }
    }
    // the input index of every face kept, so each one is compared with itself (opposite-wound duplicates cannot hide)
    let mut kept: Vec<usize> = (0..m.n_faces()).collect();
    if st.dropped > 0 {
        let mut gone = vec![false; m.n_faces()];
        for f in 0..s.tris.len() {
            gone[s.face_of[f]] = !alive[f];
        }
        kept.retain(|&i| !gone[i]);
        m.triangles = kept.iter().map(|&i| m.triangles[i]).collect();
    }
    let s2 = Shells::build(m);
    let turn = s2.shells_to_turn();
    for (f, &c) in s2.lab.iter().enumerate() {
        if turn[c as usize] {
            m.triangles[s2.face_of[f]].swap(1, 2);
        }
    }
    st.flipped = m.triangles.iter().zip(&kept).filter(|(t, &i)| **t != input[i]).count();
    (st != InputOrientation::default()).then_some((out, st))
}

impl Shells {
    /// Per component: whether [`orient_input_outward`] reverses it (the rule there).
    fn shells_to_turn(&self) -> Vec<bool> {
        let mut turn = vec![false; self.nc];
        if !(0..self.nc).any(|c| self.sign(c) < 0) {
            return turn;
        }
        let members = self.members();
        let mut by_volume: Vec<usize> = (0..self.nc).filter(|&c| self.sign(c) != 0).collect();
        by_volume.sort_by(|&a, &b| self.vol[b].abs().total_cmp(&self.vol[a].abs()).then(a.cmp(&b)));
        // the sign each component ends up with, decided outermost first
        let mut fin = vec![0i8; self.nc];
        for (rank, &c) in by_volume.iter().enumerate() {
            // a shell that encloses `c` has a larger volume and a bounding box around its box
            let around: Vec<usize> = by_volume[..rank]
                .iter()
                .copied()
                .filter(|&j| (0..3).all(|d| self.lo[j][d] <= self.lo[c][d] && self.hi[j][d] >= self.hi[c][d]))
                .collect();
            let own = self.sign(c);
            // the winding numbers are only asked for when a shell of the other sign could change the answer
            if around.iter().all(|&j| self.sign(j) == own && fin[j] > 0) {
                turn[c] = own < 0;
                fin[c] = 1;
                continue;
            }
            // only a shell cleanly inside another is nested in it: one that crosses or touches is no cavity
            let pts = self.probe_points(&members, c, 32);
            let chain: Vec<usize> = around.into_iter().filter(|&j| self.contained_in(&members, &pts, j) == Contain::Inside).collect();
            let inside_out_model = chain.first().is_some_and(|&j| self.sign(j) < 0);
            let read = if inside_out_model { -own } else { own };
            let nest: Vec<i8> = chain.iter().map(|&j| fin[j]).collect();
            let cavity_of_cavity = read < 0 && nest.last() == Some(&-1) && nest.windows(2).all(|w| w[0] != w[1]);
            fin[c] = if cavity_of_cavity || (read < 0 && nest.is_empty()) { 1 } else { read };
            turn[c] = fin[c] != own;
        }
        turn
    }
}

#[cfg(test)]
mod input_orientation_tests {
    use super::*;

    /// unit-edge cube scaled by `r` about `c`, wound outward
    fn cube(r: f64, c: [f64; 3]) -> TriMesh {
        let pos = (0..8).map(|i| [c[0] + r * (i & 1) as f64, c[1] + r * ((i >> 1) & 1) as f64, c[2] + r * (i >> 2) as f64]).collect();
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        TriMesh::new(pos, quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect())
    }

    fn both(a: &TriMesh, b: &TriMesh) -> TriMesh {
        let n = a.n_verts() as u32;
        let mut m = a.clone();
        m.positions.extend_from_slice(&b.positions);
        m.triangles.extend(b.triangles.iter().map(|t| t.map(|v| v + n)));
        m
    }

    fn flip(m: &TriMesh, which: impl Fn(usize) -> bool) -> TriMesh {
        let mut o = m.clone();
        for (f, t) in o.triangles.iter_mut().enumerate() {
            if which(f) {
                t.swap(1, 2);
            }
        }
        o
    }

    #[test]
    fn fix332_the_outer_shell_faces_out_and_a_cavity_stays() {
        // an outward solid with a cavity is correct as it is
        let good = both(&cube(3.0, [0.0; 3]), &flip(&cube(1.0, [1.0; 3]), |_| true));
        assert!(orient_input_outward(&good).is_none());
        // the same wholly inward, and with every third face backwards: back to the correct one
        for (bad, flipped) in [(flip(&good, |_| true), 24), (flip(&good, |f| f % 3 == 0), 8)] {
            let (m, st) = orient_input_outward(&bad).unwrap();
            assert_eq!(st, InputOrientation { flipped, dropped: 0 });
            assert_eq!(m.triangles, good.triangles);
        }
        // a second, separate part that is inside out is turned; the good one is not touched
        let two = both(&cube(1.0, [0.0; 3]), &cube(1.0, [5.0, 0.0, 0.0]));
        let (m, st) = orient_input_outward(&flip(&two, |f| f >= 12)).unwrap();
        assert_eq!(st, InputOrientation { flipped: 12, dropped: 0 });
        assert_eq!(m.triangles, two.triangles);
    }

    /// outward solid, its cavity, and inside the cavity a second shell wound inward: that island is turned
    #[test]
    fn fix332_an_island_inside_a_cavity_faces_out() {
        let inward = |m: TriMesh| flip(&m, |_| true);
        let good = both(&both(&cube(5.0, [0.0; 3]), &inward(cube(3.0, [1.0; 3]))), &cube(1.0, [2.0; 3]));
        assert!(orient_input_outward(&good).is_none());
        for bad in [flip(&good, |f| f >= 24), flip(&good, |f| f < 24)] {
            let (m, st) = orient_input_outward(&bad).unwrap();
            assert_eq!(st.dropped, 0);
            assert_eq!(m.triangles, good.triangles);
        }
    }

    /// an inward cube beside a pillow (two faces on the same corners, opposite windings): the count is per face, the
    /// pillow is left alone
    #[test]
    fn fix332_opposite_wound_duplicates_are_counted() {
        let pillow = TriMesh::new(vec![[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]], vec![[0, 1, 2], [0, 2, 1]]);
        let m = both(&flip(&cube(1.0, [0.0; 3]), |_| true), &pillow);
        let (out, st) = orient_input_outward(&m).unwrap();
        assert_eq!(st, InputOrientation { flipped: 12, dropped: 0 });
        assert_eq!(out.triangles[12..], m.triangles[12..]);
    }
}
