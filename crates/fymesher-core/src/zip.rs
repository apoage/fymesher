//! FYM-GM1 step 2: weld components "the right way": zip the open borders of patches that belong to one surface
//! (generated meshes split one surface into colour / material patches with coincident or near-coincident borders).
//!
//! Method: border zippering after Turk and Levoy 1994 ("Zippered polygon meshes from range images", SIGGRAPH 94), the
//! clip-free variant: only BOUNDARY vertices move, (1) boundary vertex <-> boundary vertex snapping of mutual nearest
//! pairs within a tolerance derived from the local boundary edge length, (2) T-junction removal: a boundary vertex
//! that lies on another boundary edge splits that edge (the face is split, Turk-Levoy's "remove T-junctions" step) and
//! then welds to the split point, (3) degenerate and duplicate faces made by the merge are dropped. Interior vertices
//! never move; the colour border becomes an interior seam: per-corner (wedge) attributes are carried per output face as
//! barycentric weights over its source face's corners ([`ZipFace`]), so both sides keep their own colours / UVs.
//!
//! Tolerance: `tol(v) = edge_ratio * (shortest boundary edge at v)`, capped by `max_gap_rel * bbox diagonal`; a pair
//! (u, v) is welded when `|u - v| <= min(tol(u), tol(v))`. Vertices that share an edge are never welded (no collapse
//! of the patch's own edges).

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::attrs::WedgeAttrs;
use crate::edges::{key, Dsu};
use crate::math::{dist, V3};
use crate::mesh::TriMesh;
use crate::{Error, Result};

/// Parameters of [`zip_components`] (module `weld.components`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ZipParams {
    /// Weld tolerance as a share of the shortest boundary edge at the vertex (0..=2).
    pub edge_ratio: f64,
    /// Hard cap of a snap distance as a share of the bounding-box diagonal (0..=0.1).
    pub max_gap_rel: f64,
    /// Zip rounds (each: snap, T-split, merge; stops early when a round changes nothing) (1..=64).
    pub rounds: usize,
    /// Split boundary edges at T-junctions (Turk-Levoy step) before welding.
    pub t_split: bool,
    /// FYM-GM1b: Turk-Levoy clip step first: peel the overlapping border band of a patch that lies just behind
    /// another patch's interior (overlapping split patches), so the borders meet and zip.
    pub clip: bool,
}

impl Default for ZipParams {
    fn default() -> Self {
        ZipParams { edge_ratio: 0.5, max_gap_rel: 0.01, rounds: 4, t_split: true, clip: true }
    }
}

impl ZipParams {
    /// Range checks (error names the caller `who`).
    pub fn validate(&self, who: &str) -> Result<()> {
        let bad = |m: String| Err(Error::Invalid(format!("{who}: params: {m}")));
        if !(self.edge_ratio.is_finite() && (0.0..=2.0).contains(&self.edge_ratio)) {
            return bad(format!("edge_ratio {} must be finite and in 0..=2", self.edge_ratio));
        }
        if !(self.max_gap_rel.is_finite() && (0.0..=0.1).contains(&self.max_gap_rel)) {
            return bad(format!("max_gap_rel {} must be finite and in 0..=0.1", self.max_gap_rel));
        }
        if !(1..=64).contains(&self.rounds) {
            return bad(format!("rounds {} must be in 1..=64", self.rounds));
        }
        Ok(())
    }
}

/// Topology numbers of a mesh (exact-weld view of the vertex ids it has).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct ZipTopo {
    /// faces
    pub faces: usize,
    /// edges with one face
    pub boundary_edges: usize,
    /// closed boundary loops (boundary edges grouped by shared vertices)
    pub boundary_loops: usize,
    /// edges with three or more faces
    pub nonmanifold_edges: usize,
    /// vertex-connected face components
    pub components: usize,
}

/// What [`zip_components`] did.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct ZipReport {
    /// before (after the exact position weld the module starts with)
    pub before: ZipTopo,
    /// after
    pub after: ZipTopo,
    /// exact-duplicate positions welded first (glTF splits vertices at UV / colour seams)
    pub exact_welded: usize,
    /// boundary vertex pairs welded (vertex-vertex)
    pub vertex_pairs: usize,
    /// boundary edges split at a T-junction
    pub t_splits: usize,
    /// welds over a non-zero distance (gaps bridged)
    pub gaps_bridged: usize,
    /// largest distance a vertex moved, mesh units
    pub max_snap: f64,
    /// `max_snap` / bbox diagonal
    pub max_snap_rel: f64,
    /// faces dropped as degenerate after a weld
    pub dropped_degenerate: usize,
    /// faces dropped as duplicates (same three vertices) after a weld
    pub dropped_duplicate: usize,
    /// rounds run
    pub rounds: usize,
    /// FYM-GM1b: faces removed by the clip step (hidden overlap bands of split patches)
    pub clipped_faces: usize,
}

/// One output face: its source face and, per corner, barycentric weights over the source face's three corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZipFace {
    /// source face index in the input mesh
    pub src: u32,
    /// per output corner: weights of the source corners 0, 1, 2
    pub bary: [[f64; 3]; 3],
}

const IDENT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Topology numbers of `tris` (vertex ids as given).
pub fn topo(tris: &[[u32; 3]], n_verts: usize) -> ZipTopo {
    let mut ec: HashMap<u64, u32> = HashMap::with_capacity(tris.len() * 2);
    for t in tris {
        for i in 0..3 {
            *ec.entry(key(t[i], t[(i + 1) % 3])).or_insert(0) += 1;
        }
    }
    let mut dsu_b = Dsu::new(n_verts);
    let mut bnd = 0usize;
    let mut nm = 0usize;
    let mut bverts: HashSet<u32> = HashSet::new();
    for (&k, &c) in &ec {
        if c == 1 {
            bnd += 1;
            let (a, b) = crate::edges::unkey(k);
            dsu_b.union(a, b);
            bverts.insert(a);
            bverts.insert(b);
        } else if c > 2 {
            nm += 1;
        }
    }
    let loops: HashSet<u32> = bverts.iter().map(|&v| dsu_b.find(v)).collect();
    let mut dsu = Dsu::new(n_verts);
    for t in tris {
        dsu.union(t[0], t[1]);
        dsu.union(t[1], t[2]);
    }
    let comps: HashSet<u32> = tris.iter().map(|t| dsu.find(t[0])).collect();
    ZipTopo { faces: tris.len(), boundary_edges: bnd, boundary_loops: loops.len(), nonmanifold_edges: nm, components: comps.len() }
}

fn seg_project(p: V3, a: V3, b: V3) -> (f64, f64) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if l2 <= 0.0 {
        return (0.0, dist(p, a));
    }
    let t = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / l2;
    let t = t.clamp(0.0, 1.0);
    let q = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
    (t, dist(p, q))
}

type Cell = [i64; 3];
fn cell_of(p: V3, h: f64) -> Cell {
    [(p[0] / h).floor() as i64, (p[1] / h).floor() as i64, (p[2] / h).floor() as i64]
}

/// Zip the open borders of `m` (see the module docs). Returns the zipped mesh, per output face its source face +
/// corner weights, and the report. Deterministic (all maps iterated in sorted order).
pub fn zip_components(m: &TriMesh, p: &ZipParams) -> Result<(TriMesh, Vec<ZipFace>, ZipReport)> {
    crate::progress::stage("weld.components");
    p.validate("weld.components")?;
    let n_in = m.positions.len();
    if let Some((f, t)) = m.triangles.iter().enumerate().find(|(_, t)| t.iter().any(|&i| i as usize >= n_in)) {
        return Err(Error::Invalid(format!(
            "weld.components: face {f} references vertex {} but the mesh has {n_in} vertices",
            t.iter().copied().find(|&i| i as usize >= n_in).unwrap_or(0)
        )));
    }
    let mut rep = ZipReport::default();
    let diag = m.bbox_diag();
    let cap = if diag.is_finite() { p.max_gap_rel * diag } else { 0.0 };
    // exact weld of duplicate positions (keeps faces + order; degenerate faces dropped and recorded)
    let n0 = m.n_verts();
    let (mut pos, remap) = {
        let mut t = TriMesh::new(m.positions.clone(), Vec::new());
        let r = t.weld(0.0);
        (t.positions, r)
    };
    rep.exact_welded = n0 - pos.len();
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(m.n_faces());
    let mut faces: Vec<ZipFace> = Vec::with_capacity(m.n_faces());
    for (f, t) in m.triangles.iter().enumerate() {
        let r = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
        if r[0] == r[1] || r[1] == r[2] || r[0] == r[2] {
            rep.dropped_degenerate += 1;
            continue;
        }
        tris.push(r);
        faces.push(ZipFace { src: f as u32, bary: IDENT });
    }
    rep.before = topo(&tris, pos.len());
    if p.clip {
        rep.clipped_faces = clip_overlap(&pos, &mut tris, &mut faces, cap, diag);
    }
    let mut moved = vec![0.0f64; pos.len()];
    let orig: Vec<V3> = pos.clone();
    for _round in 0..p.rounds {
        rep.rounds += 1;
        // boundary edges -> owning face + corner
        let mut ec: BTreeMap<u64, (u32, u32, u8)> = BTreeMap::new(); // key -> (count, face, corner)
        for (f, t) in tris.iter().enumerate() {
            for i in 0..3 {
                let e = ec.entry(key(t[i], t[(i + 1) % 3])).or_insert((0, f as u32, i as u8));
                e.0 += 1;
            }
        }
        let bedges: Vec<(u64, u32, u8)> = ec.iter().filter(|(_, v)| v.0 == 1).map(|(&k, v)| (k, v.1, v.2)).collect();
        if bedges.is_empty() {
            break;
        }
        let mut tol: BTreeMap<u32, f64> = BTreeMap::new();
        for &(k, _, _) in &bedges {
            let (a, b) = crate::edges::unkey(k);
            let l = dist(pos[a as usize], pos[b as usize]);
            for v in [a, b] {
                let e = tol.entry(v).or_insert(f64::INFINITY);
                *e = e.min(l);
            }
        }
        for t in tol.values_mut() {
            *t = (*t * p.edge_ratio).min(cap);
        }
        let hmax = tol.values().cloned().fold(0.0f64, f64::max);
        if hmax <= 0.0 {
            break;
        }
        let h = hmax.max(diag * 1e-12);
        let edge_exists = |a: u32, b: u32| ec.contains_key(&key(a, b));
        // Per-face unit normals and area-weighted boundary-vertex unit normals: refuse non-zero-distance snaps / T-splits
        // between opposite-facing sheets of a thin two-sided card (`dot < -0.7`, FYM-GM1v).
        let mut fnorm = vec![[0.0f64; 3]; tris.len()];
        let mut vnorm = vec![[0.0f64; 3]; pos.len()];
        for (f, t) in tris.iter().enumerate() {
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let cr = crate::math::cross(crate::math::sub(b, a), crate::math::sub(c, a));
            let l = crate::math::norm(cr);
            if l > 0.0 {
                fnorm[f] = [cr[0] / l, cr[1] / l, cr[2] / l];
            }
            for &v in t {
                let vn = &mut vnorm[v as usize];
                vn[0] += cr[0];
                vn[1] += cr[1];
                vn[2] += cr[2];
            }
        }
        for &v in tol.keys() {
            let vn = &mut vnorm[v as usize];
            let l = crate::math::norm(*vn);
            if l > 0.0 {
                *vn = [vn[0] / l, vn[1] / l, vn[2] / l];
            }
        }
        // (1) vertex-vertex: mutual nearest boundary vertices within min(tol)
        let mut grid: HashMap<Cell, Vec<u32>> = HashMap::new();
        for &v in tol.keys() {
            grid.entry(cell_of(pos[v as usize], h)).or_default().push(v);
        }
        let near = |v: u32| -> Option<(u32, f64)> {
            let pv = pos[v as usize];
            let c = cell_of(pv, h);
            let mut best: Option<(u32, f64)> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(l) = grid.get(&[c[0].saturating_add(dx), c[1].saturating_add(dy), c[2].saturating_add(dz)]) {
                            for &u in l {
                                if u == v || edge_exists(u, v) {
                                    continue;
                                }
                                let d = dist(pv, pos[u as usize]);
                                if d > 0.0 && crate::math::dot(vnorm[v as usize], vnorm[u as usize]) < -0.7 {
                                    continue;
                                }
                                if d <= tol[&v].min(tol[&u]) && best.is_none_or(|(bu, bd)| d < bd || (d == bd && u < bu)) {
                                    best = Some((u, d));
                                }
                            }
                        }
                    }
                }
            }
            best
        };
        let nearest: BTreeMap<u32, (u32, f64)> = tol.keys().filter_map(|&v| near(v).map(|b| (v, b))).collect();
        let mut dsu = Dsu::new(pos.len());
        let mut matched: HashSet<u32> = HashSet::new();
        let mut changed = false;
        for (&v, &(u, d)) in &nearest {
            if v < u && nearest.get(&u).is_some_and(|&(w, _)| w == v) {
                dsu.union(v, u);
                matched.insert(v);
                matched.insert(u);
                rep.vertex_pairs += 1;
                if d > 0.0 {
                    rep.gaps_bridged += 1;
                }
                changed = true;
            }
        }
        // (2) T-junctions: an unmatched boundary vertex on another boundary edge splits it
        let mut splits: BTreeMap<u32, Vec<(f64, u32)>> = BTreeMap::new(); // face -> [(t on its boundary edge, vertex)]
        let mut split_edge_of_face: BTreeMap<u32, u8> = BTreeMap::new();
        if p.t_split {
            let mut egrid: HashMap<Cell, Vec<usize>> = HashMap::new();
            let mut long_edges: Vec<usize> = Vec::new();
            for (ei, &(k, _, _)) in bedges.iter().enumerate() {
                let (a, b) = crate::edges::unkey(k);
                let (pa, pb) = (pos[a as usize], pos[b as usize]);
                let len = dist(pa, pb);
                let steps = ((len / (0.5 * h)).ceil() as usize).max(1);
                if steps > 4096 {
                    long_edges.push(ei);
                    continue;
                }
                let mut prev: Option<Cell> = None;
                for s in 0..=steps {
                    let alpha = s as f64 / steps as f64;
                    let q = [
                        pa[0] + alpha * (pb[0] - pa[0]),
                        pa[1] + alpha * (pb[1] - pa[1]),
                        pa[2] + alpha * (pb[2] - pa[2]),
                    ];
                    let c = cell_of(q, h);
                    if prev != Some(c) {
                        let list = egrid.entry(c).or_default();
                        if list.last() != Some(&ei) {
                            list.push(ei);
                        }
                        prev = Some(c);
                    }
                }
            }
            for (&v, &tv) in &tol {
                if matched.contains(&v) {
                    continue;
                }
                let pv = pos[v as usize];
                let c = cell_of(pv, h);
                let mut best: Option<(usize, f64, f64)> = None;
                let mut consider = |ei: usize| {
                    let (a, b) = crate::edges::unkey(bedges[ei].0);
                    // the split would make a degenerate face only when v is a corner of that face
                    if a == v || b == v || tris[bedges[ei].1 as usize].contains(&v) {
                        return;
                    }
                    let (pa, pb) = (pos[a as usize], pos[b as usize]);
                    let len = dist(pa, pb);
                    let margin = (0.1 * tv / len.max(1e-30)).min(0.02);
                    let (t, d) = seg_project(pv, pa, pb);
                    if t <= margin || t >= 1.0 - margin || d > tv {
                        return;
                    }
                    if d > 0.0 && crate::math::dot(vnorm[v as usize], fnorm[bedges[ei].1 as usize]) < -0.7 {
                        return;
                    }
                    if best.is_none_or(|(bi, _, bd)| d < bd || (d == bd && ei < bi)) {
                        best = Some((ei, t, d));
                    }
                };
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(l) = egrid.get(&[c[0].saturating_add(dx), c[1].saturating_add(dy), c[2].saturating_add(dz)]) {
                                for &ei in l {
                                    consider(ei);
                                }
                            }
                        }
                    }
                }
                for &ei in &long_edges {
                    consider(ei);
                }
                if let Some((ei, _, d)) = best {
                    let (_, f, corner) = bedges[ei];
                    let tri = tris[f as usize];
                    let (a, b) = (tri[corner as usize], tri[(corner as usize + 1) % 3]);
                    let (t, _) = seg_project(pv, pos[a as usize], pos[b as usize]);
                    if split_edge_of_face.get(&f).is_some_and(|&c| c != corner) {
                        continue; // one split edge per face and round
                    }
                    split_edge_of_face.insert(f, corner);
                    splits.entry(f).or_default().push((t, v));
                    rep.gaps_bridged += usize::from(d > 0.0);
                }
            }
        }
        // apply the splits: fan from the opposite corner; the split point is welded to the T vertex
        if !splits.is_empty() {
            changed = true;
            let mut new_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len() + splits.len() * 2);
            let mut new_faces: Vec<ZipFace> = Vec::with_capacity(new_tris.capacity());
            for (f, t) in tris.iter().enumerate() {
                let Some(list) = splits.get_mut(&(f as u32)) else {
                    new_tris.push(*t);
                    new_faces.push(faces[f]);
                    continue;
                };
                list.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
                list.dedup_by(|x, y| x.1 == y.1);
                let c = split_edge_of_face[&(f as u32)] as usize;
                let (ia, ib, ic) = (c, (c + 1) % 3, (c + 2) % 3);
                let zf = faces[f];
                let lerp = |s: f64| -> [f64; 3] {
                    let (wa, wb) = (zf.bary[ia], zf.bary[ib]);
                    [wa[0] * (1.0 - s) + wb[0] * s, wa[1] * (1.0 - s) + wb[1] * s, wa[2] * (1.0 - s) + wb[2] * s]
                };
                // chain a -> v1 -> ... -> vk -> b; each piece with c keeps the winding a, b, c
                let mut chain: Vec<(u32, [f64; 3])> = vec![(t[ia], zf.bary[ia])];
                for &(s, v) in list.iter() {
                    chain.push((v, lerp(s)));
                    rep.t_splits += 1;
                }
                chain.push((t[ib], zf.bary[ib]));
                for w in chain.windows(2) {
                    let mut nt = [0u32; 3];
                    let mut nb = [[0.0; 3]; 3];
                    nt[ia] = w[0].0;
                    nb[ia] = w[0].1;
                    nt[ib] = w[1].0;
                    nb[ib] = w[1].1;
                    nt[ic] = t[ic];
                    nb[ic] = zf.bary[ic];
                    new_tris.push(nt);
                    new_faces.push(ZipFace { src: zf.src, bary: nb });
                }
            }
            tris = new_tris;
            faces = new_faces;
        }
        if !changed {
            break;
        }
        // merge DSU groups: position = mean of the group
        let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &v in &matched {
            groups.entry(dsu.find(v)).or_default().push(v);
        }
        let mut rmap: Vec<u32> = (0..pos.len() as u32).collect();
        for (_, g) in groups {
            let n = g.len() as f64;
            let mut c = [0.0; 3];
            for &v in &g {
                for k in 0..3 {
                    c[k] += pos[v as usize][k] / n;
                }
            }
            let r = *g.iter().min().unwrap_or(&0);
            for &v in &g {
                rmap[v as usize] = r;
            }
            pos[r as usize] = c;
        }
        // record movement against the original positions
        for v in 0..pos.len() {
            let r = rmap[v] as usize;
            let d = dist(orig[v], pos[r]);
            if d > moved[v] {
                moved[v] = d;
            }
        }
        let mut seen: HashSet<[u32; 3]> = HashSet::with_capacity(tris.len());
        let mut nt = Vec::with_capacity(tris.len());
        let mut nf = Vec::with_capacity(tris.len());
        for (f, t) in tris.iter().enumerate() {
            let r = [rmap[t[0] as usize], rmap[t[1] as usize], rmap[t[2] as usize]];
            if r[0] == r[1] || r[1] == r[2] || r[0] == r[2] {
                rep.dropped_degenerate += 1;
                continue;
            }
            let mut s = r;
            s.sort_unstable();
            if !seen.insert(s) {
                rep.dropped_duplicate += 1;
                continue;
            }
            nt.push(r);
            nf.push(faces[f]);
        }
        tris = nt;
        faces = nf;
    }
    rep.max_snap = moved.iter().cloned().fold(0.0, f64::max);
    rep.max_snap_rel = if diag > 0.0 { rep.max_snap / diag } else { 0.0 };
    let mut out = TriMesh::new(pos, tris);
    out.remove_unreferenced();
    rep.after = topo(&out.triangles, out.n_verts());
    Ok((out, faces, rep))
}

/// Carry per-corner attributes through [`zip_components`]: every output corner = the source face's corners mixed by
/// its weights (a weight of exactly 1 copies the value bit for bit); materials per source face.
pub fn carry_attrs(w: &WedgeAttrs, faces: &[ZipFace]) -> WedgeAttrs {
    fn mix<const N: usize>(t: &[[f32; N]], z: &ZipFace) -> [[f32; N]; 3] {
        let mut o = [[0.0f32; N]; 3];
        for (c, oc) in o.iter_mut().enumerate() {
            let b = z.bary[c];
            if let Some(k) = (0..3).find(|&k| b[k] == 1.0) {
                *oc = t[3 * z.src as usize + k];
                continue;
            }
            for (j, x) in oc.iter_mut().enumerate() {
                *x = (0..3).map(|k| b[k] * t[3 * z.src as usize + k][j] as f64).sum::<f64>() as f32;
            }
        }
        o
    }
    let tab = |t: &Vec<[f32; 2]>| -> Vec<[f32; 2]> {
        if t.is_empty() {
            return Vec::new();
        }
        faces.iter().flat_map(|z| mix(t, z)).collect()
    };
    let mut o = w.meta_only();
    o.uv0 = tab(&w.uv0);
    o.uv_extra = w.uv_extra.iter().map(tab).collect();
    if !w.normal.is_empty() {
        o.normal = faces
            .iter()
            .flat_map(|z| {
                let mut o = mix(&w.normal, z);
                for (c, n) in o.iter_mut().enumerate() {
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if !z.bary[c].contains(&1.0) && l > 0.0 {
                        *n = [n[0] / l, n[1] / l, n[2] / l];
                    }
                }
                o
            })
            .collect();
    }
    if !w.color0.is_empty() {
        o.color0 = faces.iter().flat_map(|z| mix(&w.color0, z)).collect();
    }
    if !w.material.is_empty() {
        o.material = faces.iter().map(|z| w.material[z.src as usize]).collect();
    }
    if !w.skin.is_empty() {
        o.skin = faces
            .iter()
            .flat_map(|z| {
                std::array::from_fn::<_, 3, _>(|c| {
                    let b = z.bary[c];
                    let k = (0..3).max_by(|&a, &b2| b[a].total_cmp(&b[b2])).unwrap_or(0);
                    w.skin[3 * z.src as usize + k]
                })
            })
            .collect();
    }
    o
}

/// `q` (a point on triangle `t`) is off its edges: every barycentric weight above 1e-3
fn strictly_inside(pos: &[V3], t: &[u32; 3], q: V3) -> bool {
    use crate::math::{cross, dot, sub};
    let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
    let n = cross(sub(b, a), sub(c, a));
    let nn = dot(n, n);
    if nn <= 0.0 {
        return false;
    }
    let wa = dot(cross(sub(c, b), sub(q, b)), n) / nn;
    let wb = dot(cross(sub(a, c), sub(q, c)), n) / nn;
    let wc = 1.0 - wa - wb;
    wa > 1e-3 && wb > 1e-3 && wc > 1e-3
}

/// Most components the clip step looks at (beyond this the input is a soup, not split patches; clip skipped).
const MAX_CLIP_COMPONENTS: usize = 4096;
/// Most peel rounds of the clip step (each removes one face ring of a lower patch's band).
const MAX_CLIP_ROUNDS: usize = 256;

/// FYM-GM1b step 2: the clip step of Turk and Levoy 1994 (section 5.2 "removing redundant triangles"), restricted to
/// what generated split patches need: a border face of an open component X is redundant when each of its three
/// vertices lies within `tol(f)` of the interior of another open component Y (closest point on a live face of Y that
/// or a border face whose closest point is strictly inside it) and BEHIND it (on the inner side of Y's face normal; exactly coincident layers: the
/// higher component id is peeled). Redundant border faces are removed in rounds from the border inward until none is
/// left, so only the overlapping band of the hidden layer goes; then the zipper welds the borders that now meet.
/// `tol(f)` = min(longest edge of f, `cap`). Returns the number of removed faces; `tris` / `faces` are compacted.
fn clip_overlap(pos: &[V3], tris: &mut Vec<[u32; 3]>, faces: &mut Vec<ZipFace>, cap: f64, diag: f64) -> usize {
    if tris.len() < 2 || cap <= 0.0 {
        return 0;
    }
    let (lab, sizes) = crate::edges::face_components_by_vertex(tris, pos.len(), |_| true);
    let nc = sizes.len();
    if !(2..=MAX_CLIP_COMPONENTS).contains(&nc) {
        return 0;
    }
    let edge_counts = |alive: &[bool]| {
        let mut ec: HashMap<u64, u32> = HashMap::with_capacity(tris.len() * 2);
        for (f, t) in tris.iter().enumerate() {
            if alive[f] {
                for i in 0..3 {
                    *ec.entry(key(t[i], t[(i + 1) % 3])).or_insert(0) += 1;
                }
            }
        }
        ec
    };
    let mut alive = vec![true; tris.len()];
    let ec0 = edge_counts(&alive);
    let border = |ec: &HashMap<u64, u32>, t: &[u32; 3]| (0..3).any(|i| ec.get(&key(t[i], t[(i + 1) % 3])).copied() == Some(1));
    let mut open = vec![false; nc];
    for (f, t) in tris.iter().enumerate() {
        if border(&ec0, t) {
            open[lab[f] as usize] = true;
        }
    }
    let open_ids: Vec<usize> = (0..nc).filter(|&c| open[c]).collect();
    if open_ids.len() < 2 {
        return 0;
    }
    // per open component: global face ids, a BVH over them, its bounding box
    let mut members: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (f, &l) in lab.iter().enumerate() {
        if open[l as usize] {
            members.entry(l as usize).or_default().push(f as u32);
        }
    }
    struct Part {
        faces: Vec<u32>,
        bvh: crate::bvh::Bvh,
        lo: V3,
        hi: V3,
    }
    let mut parts: BTreeMap<usize, Part> = BTreeMap::new();
    for (c, fs) in members {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        // part-local vertex copies (no full-mesh copy per part)
        let mut vmap: HashMap<u32, u32> = HashMap::new();
        let mut lp: Vec<V3> = Vec::new();
        let mut ft: Vec<[u32; 3]> = Vec::with_capacity(fs.len());
        for &f in &fs {
            let t = tris[f as usize];
            let mut nt = [0u32; 3];
            for (i, &v) in t.iter().enumerate() {
                nt[i] = *vmap.entry(v).or_insert_with(|| {
                    lp.push(pos[v as usize]);
                    (lp.len() - 1) as u32
                });
                for k in 0..3 {
                    lo[k] = lo[k].min(pos[v as usize][k]);
                    hi[k] = hi[k].max(pos[v as usize][k]);
                }
            }
            ft.push(nt);
        }
        let bvh = crate::bvh::Bvh::from_parts(lp, ft);
        parts.insert(c, Part { faces: fs, bvh, lo, hi });
    }
    let unit_normal = |t: &[u32; 3]| {
        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        let n = crate::math::cross(crate::math::sub(b, a), crate::math::sub(c, a));
        let l = crate::math::norm(n);
        if l > 0.0 {
            [n[0] / l, n[1] / l, n[2] / l]
        } else {
            [0.0; 3]
        }
    };
    let tie = 1e-9 * diag.max(f64::MIN_POSITIVE);
    let mut removed = 0usize;
    for _round in 0..MAX_CLIP_ROUNDS {
        let ec = edge_counts(&alive);
        let mut kill: Vec<usize> = Vec::new();
        for (f, t) in tris.iter().enumerate() {
            let x = lab[f] as usize;
            if !alive[f] || !open[x] || !border(&ec, t) {
                continue;
            }
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let tol = dist(a, b).max(dist(b, c)).max(dist(c, a)).min(cap);
            let mut flo = [0.0; 3];
            let mut fhi = [0.0; 3];
            for k in 0..3 {
                flo[k] = a[k].min(b[k]).min(c[k]) - tol;
                fhi[k] = a[k].max(b[k]).max(c[k]) + tol;
            }
            for &y in &open_ids {
                if y == x {
                    continue;
                }
                let py = &parts[&y];
                if (0..3).any(|k| py.hi[k] < flo[k] || py.lo[k] > fhi[k]) {
                    continue;
                }
                let nt = unit_normal(t);
                let redundant = t.iter().all(|&v| {
                    let p = pos[v as usize];
                    let Some(h) = py.bvh.closest(p) else { return false };
                    if h.dist2 > tol * tol {
                        return false;
                    }
                    let g = py.faces[h.prim as usize] as usize;
                    // a border face of Y counts only where the closest point is strictly inside it (not on its edges)
                    if !alive[g] || (border(&ec, &tris[g]) && !strictly_inside(pos, &tris[g], h.point)) {
                        return false;
                    }
                    let ng = unit_normal(&tris[g]);
                    if crate::math::dot(nt, ng) <= 0.0 {
                        return false;
                    }
                    let side = crate::math::dot(crate::math::sub(p, h.point), ng);
                    side < -tie || (side.abs() <= tie && x > y)
                });
                if redundant {
                    kill.push(f);
                    break;
                }
            }
        }
        if kill.is_empty() {
            break;
        }
        removed += kill.len();
        for f in kill {
            alive[f] = false;
        }
    }
    if removed > 0 {
        let mut k = 0usize;
        tris.retain(|_| {
            k += 1;
            alive[k - 1]
        });
        let mut k = 0usize;
        faces.retain(|_| {
            k += 1;
            alive[k - 1]
        });
    }
    removed
}

#[cfg(test)]
mod burn1_tests {
    use super::*;

    #[test]
    fn zip_components_rejects_out_of_range_triangle_index() {
        let m = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 3]]);
        let r = zip_components(&m, &ZipParams::default());
        assert!(matches!(r, Err(Error::Invalid(_))), "expected Invalid error, not a panic");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A far-from-origin mesh with tiny extent makes `cell_of` saturate at i64::MAX; the neighbour scan must not
    /// overflow `cell + 1` (panic in debug builds).
    #[test]
    fn zip_far_offset_mesh_does_not_overflow_grid_cells() {
        let b = 1e25;
        let s = 1e10;
        let m = TriMesh::new(vec![[b, b, b], [b + s, b, b], [b, b + s, b]], vec![[0, 1, 2]]);
        let (out, faces, _rep) = zip_components(&m, &ZipParams::default()).expect("zip must not fail");
        assert_eq!(out.triangles.len(), 1);
        assert_eq!(faces.len(), 1);
    }
}
