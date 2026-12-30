//! AGY-FIX289 / FYM-FIX291: closest-point attribute transfer for geometry-rebuilding modules
//! (`docs/ATTRS_REBUILD.md`). Reuses [`crate::bvh::Bvh`], [`super::decimate::closest_bary`], [`crate::zip::carry_attrs`]
//! and [`super::outer::interpolate_skin`] — no second interpolation implementation.
//!
//! Single-threaded and deterministic: equal-distance ties break by lowest primitive id in [`Bvh`], and output faces are
//! visited in index order.

use std::borrow::Cow;

use serde::Serialize;

use super::decimate::closest_bary;
use super::multipart::filter_faces;
use super::outer::interpolate_skin;
use super::WedgeAttrs;
use crate::bvh::Bvh;
use crate::math::{closest_on_triangle, dist2, dot, norm2, normalize, tri_normal_raw, V3};
use crate::mesh::TriMesh;
use crate::voxel::{visible_faces, VoxelParams};
use crate::zip::{carry_attrs, ZipFace};
use crate::{Error, Result};

/// Counts reported by [`transfer_attrs`].
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct TransferReport {
    /// Number of output faces transferred.
    pub faces_out: usize,
    /// Non-finite/zero-area input faces omitted from the transfer BVH.
    pub degenerate_input_faces_skipped: usize,
    /// Output faces with no front-facing triangle within their own size, which fell back to `bvh.closest`.
    pub unoriented_fallbacks: usize,
    /// Output corners where `closest_bary` returned a non-finite weight and snapped to the nearest vertex of `src`.
    pub non_finite_bary_fallbacks: usize,
    /// Carried normal corners replaced by the output face's geometric normal (zero-length, non-finite, or opposing).
    pub normals_replaced: usize,
}

/// Corner queries are moved this fraction of the way to the centroid, so a corner on a hard crease samples the side
/// its own face lies on.
const CORNER_INSET: f64 = 1e-3;
/// Search radius around an output face's centroid, as a multiple of its farthest corner distance.
const PATCH_RADIUS: f64 = 1.25;

/// Which source faces continue each other: faces share a group when they share an edge and their corner `uv0`,
/// `uv_extra` and material agree on both of its ends.
struct SeamAdjacency {
    /// Group of each face's three edges.
    group_of: Vec<[u32; 3]>,
    /// Faces of group `g`: `faces[start[g]..start[g + 1]]`.
    start: Vec<u32>,
    faces: Vec<u32>,
}

impl SeamAdjacency {
    fn build(tris: &[[u32; 3]], w: &WedgeAttrs) -> Self {
        // (edge vertex lo, hi, face, edge slot)
        let mut half: Vec<(u32, u32, u32, u8)> = Vec::with_capacity(3 * tris.len());
        for (f, t) in tris.iter().enumerate() {
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                half.push((a.min(b), a.max(b), f as u32, e as u8));
            }
        }
        half.sort_unstable();
        let corner = |f: u32, v: u32| 3 * f as usize + tris[f as usize].iter().position(|&x| x == v).unwrap_or(0);
        let same = |f: u32, g: u32, lo: u32, hi: u32| {
            w.material.get(f as usize) == w.material.get(g as usize)
                && [lo, hi].iter().all(|&v| {
                    let (i, j) = (corner(f, v), corner(g, v));
                    w.uv0.get(i) == w.uv0.get(j) && w.uv_extra.iter().all(|s| s.get(i) == s.get(j))
                })
        };
        let mut group_of = vec![[0u32; 3]; tris.len()];
        let mut start = vec![0u32];
        let mut faces = Vec::with_capacity(half.len());
        let mut done: Vec<bool> = Vec::new();
        for run in half.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            done.clear();
            done.resize(run.len(), false);
            for i in 0..run.len() {
                if done[i] {
                    continue;
                }
                let (lo, hi, f, _) = run[i];
                let g = start.len() as u32 - 1;
                for j in i..run.len() {
                    if !done[j] && (j == i || same(f, run[j].2, lo, hi)) {
                        done[j] = true;
                        group_of[run[j].2 as usize][run[j].3 as usize] = g;
                        faces.push(run[j].2);
                    }
                }
                start.push(faces.len() as u32);
            }
        }
        Self { group_of, start, faces }
    }

    /// Collect into `patch` the faces reachable from `seed` without crossing a seam, through faces within `radius` of
    /// `c` (`seed` first). `mark[f] == stamp` records a visit.
    #[allow(clippy::too_many_arguments)]
    fn patch(
        &self,
        pos: &[V3],
        tris: &[[u32; 3]],
        seed: u32,
        c: V3,
        radius: f64,
        mark: &mut [u32],
        stamp: u32,
        patch: &mut Vec<u32>,
    ) {
        patch.clear();
        patch.push(seed);
        mark[seed as usize] = stamp;
        let mut head = 0;
        while head < patch.len() {
            let f = patch[head] as usize;
            head += 1;
            for g in self.group_of[f] {
                for &n in &self.faces[self.start[g as usize] as usize..self.start[g as usize + 1] as usize] {
                    if mark[n as usize] == stamp {
                        continue;
                    }
                    mark[n as usize] = stamp;
                    let [a, b, d] = tris[n as usize].map(|v| pos[v as usize]);
                    let mut d2 = dist2(c, closest_on_triangle(c, a, b, d));
                    if !d2.is_finite() {
                        d2 = dist2(c, a).min(dist2(c, b)).min(dist2(c, d));
                    }
                    if d2 <= radius * radius {
                        patch.push(n);
                    }
                }
            }
        }
    }
}

/// Transfer `w_in` (aligned to `m_in`) onto a rebuilt surface `m_out` (`docs/ATTRS_REBUILD.md` section 2). The oriented
/// closest-point face of an output face's centroid selects the material and a seam-free patch of source faces around
/// it; each corner then takes its own closest face of that patch, with clamped barycentric weights.
pub fn transfer_attrs(m_in: TriMesh, w_in: &WedgeAttrs, m_out: &TriMesh) -> Result<(WedgeAttrs, TransferReport)> {
    w_in.validate(m_in.n_faces())?;
    let mut rep = TransferReport { faces_out: m_out.n_faces(), ..Default::default() };
    if w_in.is_empty() || m_out.n_faces() == 0 {
        return Ok((w_in.meta_only(), rep));
    }

    let (pos_in, tris_in) = (m_in.positions, m_in.triangles);
    let mut face_ids: Vec<u32> = Vec::with_capacity(tris_in.len());
    let mut bvh_tris: Vec<[u32; 3]> = Vec::with_capacity(tris_in.len());
    let mut usable = vec![false; tris_in.len()];
    for (f, &t) in tris_in.iter().enumerate() {
        let [a, b, c] = t.map(|v| pos_in[v as usize]);
        let n2 = norm2(tri_normal_raw(a, b, c));
        if n2.is_finite() && n2 > 0.0 {
            face_ids.push(f as u32);
            bvh_tris.push(t);
            usable[f] = true;
        } else {
            rep.degenerate_input_faces_skipped += 1;
        }
    }
    if bvh_tris.is_empty() {
        return Err(Error::Invalid("attributes: transfer input has no non-degenerate triangles".into()));
    }
    let adj = SeamAdjacency::build(&tris_in, w_in);
    let bvh = Bvh::from_parts(pos_in, bvh_tris);
    let pos_ref = bvh.positions();

    // one entry per output CORNER: its source face and, repeated for `carry_attrs`, its weights
    let mut corners: [Vec<ZipFace>; 3] = std::array::from_fn(|_| Vec::with_capacity(m_out.n_faces()));
    let mut out_normals: Vec<V3> = Vec::with_capacity(if w_in.normal.is_empty() { 0 } else { m_out.n_faces() });
    let mut mark = vec![0u32; tris_in.len()];
    let mut patch: Vec<u32> = Vec::new();
    for (f_out, t_out) in m_out.triangles.iter().enumerate() {
        let pts = t_out.map(|v| m_out.positions[v as usize]);
        let centroid = [
            (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0,
            (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0,
            (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0,
        ];
        let n_out = normalize(tri_normal_raw(pts[0], pts[1], pts[2]));
        if !w_in.normal.is_empty() {
            out_normals.push(n_out);
        }
        let reach = pts.iter().map(|&p| dist2(p, centroid)).fold(0.0, f64::max).sqrt();
        // a front-facing face farther than the output face's own size means its normal is no guide (a sliver)
        let near = bvh.closest_oriented(centroid, n_out, 0.0, reach * reach);
        let oriented = near.is_some();
        let hit = near
            .or_else(|| {
                rep.unoriented_fallbacks += 1;
                bvh.closest(centroid)
            })
            .ok_or_else(|| Error::Invalid("attributes: transfer closest-point query returned no hit".into()))?;
        let seed = face_ids[hit.prim as usize];
        let radius = PATCH_RADIUS * reach + hit.dist2.sqrt();
        adj.patch(pos_ref, &tris_in, seed, centroid, radius, &mut mark, f_out as u32 + 1, &mut patch);
        patch.retain(|&f| {
            let [a, b, c] = tris_in[f as usize].map(|v| pos_ref[v as usize]);
            f == seed || (usable[f as usize] && (!oriented || dot(tri_normal_raw(a, b, c), n_out) >= 0.0))
        });
        for c in 0..3 {
            let q: V3 = std::array::from_fn(|k| pts[c][k] + CORNER_INSET * (centroid[k] - pts[c][k]));
            let mut best = (f64::INFINITY, seed);
            for &f in &patch {
                let [a, b, d] = tris_in[f as usize].map(|v| pos_ref[v as usize]);
                let d2 = dist2(q, closest_on_triangle(q, a, b, d));
                if d2 < best.0 || (d2 == best.0 && f < best.1) {
                    best = (d2, f);
                }
            }
            let sp = tris_in[best.1 as usize].map(|v| pos_ref[v as usize]);
            let (mut bw, _) = closest_bary(pts[c], sp[0], sp[1], sp[2]);
            if !bw.iter().all(|x| x.is_finite()) {
                rep.non_finite_bary_fallbacks += 1;
                let k = (0..3)
                    .min_by(|&i, &j| dist2(pts[c], sp[i]).total_cmp(&dist2(pts[c], sp[j])).then(i.cmp(&j)))
                    .unwrap_or(0);
                bw = [0.0; 3];
                bw[k] = 1.0;
            }
            corners[c].push(ZipFace { src: best.1, bary: [bw; 3] });
        }
    }

    // every face of a patch has the seed's material, so any of the three tables gives the face's material
    let tables: [WedgeAttrs; 3] = std::array::from_fn(|c| carry_attrs(w_in, &corners[c]));
    fn pick<T: Copy>(t: [&Vec<T>; 3]) -> Vec<T> {
        (0..t[0].len()).map(|i| t[i % 3][i]).collect()
    }
    let mut attrs = w_in.meta_only();
    attrs.uv0 = pick([&tables[0].uv0, &tables[1].uv0, &tables[2].uv0]);
    attrs.uv_extra = (0..w_in.uv_extra.len())
        .map(|s| pick([&tables[0].uv_extra[s], &tables[1].uv_extra[s], &tables[2].uv_extra[s]]))
        .collect();
    attrs.normal = pick([&tables[0].normal, &tables[1].normal, &tables[2].normal]);
    attrs.color0 = pick([&tables[0].color0, &tables[1].color0, &tables[2].color0]);
    attrs.material = tables[0].material.clone();
    if !w_in.skin.is_empty() {
        attrs.skin = (0..3 * m_out.n_faces())
            .map(|i| {
                let z = &corners[i % 3][i / 3];
                let k = 3 * z.src as usize;
                interpolate_skin([&w_in.skin[k], &w_in.skin[k + 1], &w_in.skin[k + 2]], z.bary[0])
            })
            .collect();
    }
    if !attrs.normal.is_empty() {
        for (f, &n_out) in out_normals.iter().enumerate() {
            let has_n_out = norm2(n_out) > 0.0;
            for c in 0..3 {
                let n = &mut attrs.normal[3 * f + c];
                let n64 = [n[0] as f64, n[1] as f64, n[2] as f64];
                let l2 = norm2(n64);
                let bad = !l2.is_finite() || l2 <= 1e-24 || (has_n_out && dot(n64, n_out) <= 0.0);
                if bad && has_n_out {
                    *n = [n_out[0] as f32, n_out[1] as f32, n_out[2] as f32];
                    rep.normals_replaced += 1;
                }
            }
        }
    }
    push_transfer_notes(&mut attrs, &rep);
    attrs.validate(m_out.n_faces())?;
    Ok((attrs, rep))
}

fn push_transfer_notes(attrs: &mut WedgeAttrs, rep: &TransferReport) {
    if rep.unoriented_fallbacks > 0 {
        attrs.notes.push(format!(
            "attrs transfer: {} output face(s) fell back to unoriented closest-point lookup",
            rep.unoriented_fallbacks
        ));
    }
    if rep.normals_replaced > 0 {
        attrs.notes.push(format!(
            "attrs transfer: {} carried normal corner(s) replaced by the output face normal",
            rep.normals_replaced
        ));
    }
}

/// Per output face: the centroid or a corner lies farther than `width` from every triangle of `m_src`.
fn far_faces(m_src: &TriMesh, m_out: &TriMesh, width: f64) -> Vec<bool> {
    let bvh = Bvh::from_parts(m_src.positions.clone(), m_src.triangles.clone());
    m_out
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| m_out.positions[v as usize]);
            let centroid = std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0);
            [centroid, a, b, c].iter().any(|&q| bvh.closest(q).is_none_or(|h| h.dist2 > width * width))
        })
        .collect()
}

fn mean_edge(m: &TriMesh) -> f64 {
    let edge_sum: f64 = m
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| m.positions[v as usize]);
            dist2(a, b).sqrt() + dist2(b, c).sqrt() + dist2(c, a).sqrt()
        })
        .sum();
    edge_sum / (3 * m.n_faces().max(1)) as f64
}

/// Output faces with no direct source: the centroid or a corner lies farther than one mean output edge from every
/// triangle of `m_src` (capped open rims, filled holes).
pub fn faces_without_source(m_src: &TriMesh, m_out: &TriMesh) -> usize {
    if m_out.n_faces() == 0 {
        return 0;
    }
    far_faces(m_src, m_out, mean_edge(m_out)).iter().filter(|&&far| far).count()
}

/// The per-face and per-corner tables of `a` (the faces where `from_b` is false, in order) and `b` (the rest),
/// back in output face order.
fn merge_faces(a: &WedgeAttrs, b: &WedgeAttrs, from_b: &[bool]) -> WedgeAttrs {
    fn merge<T: Copy>(a: &[T], b: &[T], from_b: &[bool], stride: usize) -> Vec<T> {
        if a.is_empty() && b.is_empty() {
            return Vec::new();
        }
        let (mut a, mut b) = (a.chunks(stride), b.chunks(stride));
        from_b.iter().flat_map(|&x| if x { b.next() } else { a.next() }.unwrap_or(&[]).iter().copied()).collect()
    }
    let mut out = a.meta_only();
    out.uv0 = merge(&a.uv0, &b.uv0, from_b, 3);
    // a side with no faces is `meta_only` and has no extra sets at all
    fn set(w: &WedgeAttrs, s: usize) -> &[[f32; 2]] {
        w.uv_extra.get(s).map_or(&[], Vec::as_slice)
    }
    out.uv_extra = (0..a.uv_extra.len().max(b.uv_extra.len())).map(|s| merge(set(a, s), set(b, s), from_b, 3)).collect();
    out.normal = merge(&a.normal, &b.normal, from_b, 3);
    out.color0 = merge(&a.color0, &b.color0, from_b, 3);
    out.skin = merge(&a.skin, &b.skin, from_b, 3);
    out.material = merge(&a.material, &b.material, from_b, 1);
    out
}

/// What [`transfer_voxel`] did.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct VoxelTransferReport {
    /// Input faces the attributes were taken from (visible faces only, or all of them).
    pub source_faces: usize,
    /// Output faces with no direct source ([`faces_without_source`]); their attributes are stretched from the nearest.
    pub faces_synthesized: usize,
    /// `faces_synthesized` over the output face count.
    pub synthesized_share: f64,
    /// The closest-point transfer's own counts.
    pub transfer: TransferReport,
}

/// [`transfer_attrs`] for a `voxel.remesh` output. With `visibility` and `fill_cavities` on, the output is the outer
/// shell only, so the source set is the visible input faces (a hidden inner skin must not win the closest query).
/// Otherwise hidden faces can be real output surface (cavity walls) and the whole input is the source.
/// FYM-FIX312: the visibility pass also misses deep recess walls: an output face farther than one mean edge from the
/// visible set but within it of the full input takes its attributes from the full input, and only faces far from the
/// full input count as synthesized.
pub fn transfer_voxel(
    mut m_in: TriMesh,
    w_in: &WedgeAttrs,
    m_out: &TriMesh,
    p: &VoxelParams,
) -> Result<(WedgeAttrs, VoxelTransferReport)> {
    w_in.validate(m_in.n_faces())?;
    let width = mean_edge(m_out);
    let mut full: Option<TriMesh> = None;
    let mut w_src = Cow::Borrowed(w_in);
    if p.visibility && p.fill_cavities {
        let visible = visible_faces(&m_in, p)?;
        if visible.contains(&false) {
            w_src = Cow::Owned(filter_faces(w_in, &visible)?);
            full = Some(m_in.clone());
            let mut keep = visible.iter();
            m_in.triangles.retain(|_| keep.next() == Some(&true));
        }
    }
    let source_faces = m_in.n_faces();
    let mut far = far_faces(&m_in, m_out, width);
    // output faces the visible set does not explain but the full input does
    let mut from_full = vec![false; m_out.n_faces()];
    if let Some(full) = full.as_ref().filter(|_| far.contains(&true)) {
        for ((far, from_full), far_full) in far.iter_mut().zip(&mut from_full).zip(far_faces(full, m_out, width)) {
            *from_full = *far && !far_full;
            *far = far_full;
        }
    }
    let faces_synthesized = far.iter().filter(|&&x| x).count();
    let (mut attrs, transfer) = match full.filter(|_| from_full.contains(&true)) {
        None => transfer_attrs(m_in, &w_src, m_out)?,
        Some(full) => {
            let subset = |want: bool| {
                let tris = m_out.triangles.iter().zip(&from_full).filter(|(_, &x)| x == want).map(|(t, _)| *t);
                TriMesh::new(m_out.positions.clone(), tris.collect())
            };
            let (a, ra) = transfer_attrs(m_in, &w_src, &subset(false))?;
            let (b, rb) = transfer_attrs(full, w_in, &subset(true))?;
            let rep = TransferReport {
                faces_out: m_out.n_faces(),
                degenerate_input_faces_skipped: rb.degenerate_input_faces_skipped,
                unoriented_fallbacks: ra.unoriented_fallbacks + rb.unoriented_fallbacks,
                non_finite_bary_fallbacks: ra.non_finite_bary_fallbacks + rb.non_finite_bary_fallbacks,
                normals_replaced: ra.normals_replaced + rb.normals_replaced,
            };
            let mut attrs = merge_faces(&a, &b, &from_full);
            attrs.notes = w_src.meta_only().notes;
            push_transfer_notes(&mut attrs, &rep);
            attrs.validate(m_out.n_faces())?;
            (attrs, rep)
        }
    };
    let synthesized_share = faces_synthesized as f64 / m_out.n_faces().max(1) as f64;
    if faces_synthesized > 0 {
        attrs.notes.push(format!(
            "voxel.remesh: {faces_synthesized} of {} output face(s) ({:.1} %) are synthesized (no source surface within one mean edge: capped rims, filled holes); their attributes are stretched from the nearest source faces",
            m_out.n_faces(),
            100.0 * synthesized_share
        ));
    }
    Ok((attrs, VoxelTransferReport { source_faces, faces_synthesized, synthesized_share, transfer }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attrs::{skin::canonical, MatRef};

    fn two_island_quad() -> (TriMesh, WedgeAttrs) {
        // Two coplanar squares sharing x = 0.5 with disjoint UV islands and distinct materials.
        let m = TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]],
        );
        let mut uv0 = Vec::new();
        let mut uv1 = Vec::new();
        let mut color0 = Vec::new();
        let mut normal = Vec::new();
        let mut skin = Vec::new();
        let s0 = canonical(&[(0, 1.0)], 2).unwrap().0;
        let s1 = canonical(&[(1, 1.0)], 2).unwrap().0;
        for f in 0..4 {
            let right = f >= 2;
            for &v in &m.triangles[f] {
                let p = m.positions[v as usize];
                uv0.push([if right { 0.8 + 0.1 * (p[0] - 0.5) as f32 } else { 0.1 + 0.2 * p[0] as f32 }, p[1] as f32]);
                uv1.push([p[0] as f32, p[1] as f32]);
                color0.push(if right { [0.0, 1.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0, 1.0] });
                normal.push([0.0, 0.0, 1.0]);
                skin.push(if right { s1 } else { s0 });
            }
        }
        let w = WedgeAttrs {
            uv0,
            uv_extra: vec![uv1],
            color0,
            normal,
            material: vec![0, 0, 1, 1],
            materials: vec![
                MatRef { name: Some("left".into()), base_color: None },
                MatRef { name: Some("right".into()), base_color: None },
            ],
            skin,
            skin_src: Some(std::sync::Arc::new(crate::attrs::skin::GltfSkinSource {
                sets: 1,
                skin: serde_json::json!({"joints": [0, 1]}),
                n_joints: 2,
                ibm: vec![[1.0; 16]; 2],
                nodes: vec![],
                roots: vec![],
                animations: vec![],
                accessors: vec![],
            })),
            ..Default::default()
        };
        (m, w)
    }

    #[test]
    fn identity_copies_all_tables_bit_for_bit() {
        let (m, w) = two_island_quad();
        let (out, rep) = transfer_attrs(m.clone(), &w, &m).unwrap();
        assert_eq!(rep.unoriented_fallbacks, 0);
        assert_eq!(rep.normals_replaced, 0);
        assert_eq!(out.uv0, w.uv0);
        assert_eq!(out.uv_extra, w.uv_extra);
        assert_eq!(out.normal, w.normal);
        assert_eq!(out.color0, w.color0);
        assert_eq!(out.material, w.material);
        assert_eq!(out.skin, w.skin);
    }

    #[test]
    fn seam_straddling_triangle_stays_inside_one_island_and_material() {
        let (m, w) = two_island_quad();
        // Single output triangle crossing x = 0.5 with centroid at x = 0.4 -> left island (mat 0, u <= 0.2).
        let m_out = TriMesh::new(vec![[0.2, 0.1, 0.0], [0.8, 0.1, 0.0], [0.2, 0.8, 0.0]], vec![[0, 1, 2]]);
        let (out, rep) = transfer_attrs(m, &w, &m_out).unwrap();
        assert_eq!(rep.faces_out, 1);
        assert_eq!(out.material, vec![0]);
        assert!(out.uv0.iter().all(|u| u[0] <= 0.200_001), "must not smear into right island [0.8..0.85]: {:?}", out.uv0);
        assert!(out.color0.iter().all(|c| c == &[1.0, 0.0, 0.0, 1.0]), "{:?}", out.color0);
        assert_eq!(out.uv_extra.len(), 1);
        assert_eq!(out.uv_extra[0].len(), 3);
        assert!((out.uv_extra[0][1][0] - 0.5).abs() < 1e-6, "x=0.8 clamped to seam x=0.5: {:?}", out.uv_extra[0]);
    }

    #[test]
    fn thin_wall_prefers_same_orientation_and_skips_degenerate_input() {
        // Front face at z=0 (+z), closer back face at z=0.05 (-z), plus a degenerate face.
        let m_in = TriMesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.05],
                [1.0, 0.0, 0.05],
                [0.0, 1.0, 0.05],
            ],
            vec![[0, 1, 2], [3, 5, 4], [0, 0, 1]],
        );
        let w = WedgeAttrs {
            material: vec![0, 1, 1],
            materials: vec![
                MatRef { name: Some("front".into()), base_color: None },
                MatRef { name: Some("back".into()), base_color: None },
            ],
            normal: vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            ..Default::default()
        };
        // Output face at z=0.04 facing +z is closer to the back wall, but oriented query picks front (mat 0).
        let m_out = TriMesh::new(vec![[0.1, 0.1, 0.04], [0.5, 0.1, 0.04], [0.1, 0.5, 0.04]], vec![[0, 1, 2]]);
        let (out, rep) = transfer_attrs(m_in, &w, &m_out).unwrap();
        assert_eq!(rep.degenerate_input_faces_skipped, 1);
        assert_eq!(rep.unoriented_fallbacks, 0);
        assert_eq!(out.material, vec![0]);
        assert_eq!(out.normal[0], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn hard_normals_on_a_cube_stay_on_their_own_side() {
        let m = crate::primitives::cube();
        let normal = m
            .triangles
            .iter()
            .flat_map(|t| {
                let [a, b, c] = t.map(|v| m.positions[v as usize]);
                let n = normalize(tri_normal_raw(a, b, c));
                [[n[0] as f32, n[1] as f32, n[2] as f32]; 3]
            })
            .collect();
        let w = WedgeAttrs { normal, ..Default::default() };
        let (out, rep) = transfer_attrs(m.clone(), &w, &m).unwrap();
        assert_eq!(out.normal, w.normal);
        assert_eq!(rep.normals_replaced, 0);
    }

    #[test]
    fn voxel_source_set_is_visible_only_unless_cavities_stay() {
        // a cube with an inward cube inside it: the 12 inner faces are hidden
        let outer = crate::primitives::icosphere(1.0, 1);
        let inner = crate::primitives::icosphere(0.5, 1);
        let mut m = outer.clone();
        let off = m.positions.len() as u32;
        m.positions.extend(&inner.positions);
        m.triangles.extend(inner.triangles.iter().map(|t| t.map(|v| v + off)));
        let w = WedgeAttrs { uv0: vec![[0.0, 0.0]; 3 * m.n_faces()], ..Default::default() };
        let p = VoxelParams::default();
        let (_, rep) = transfer_voxel(m.clone(), &w, &outer, &p).unwrap();
        assert_eq!((rep.source_faces, rep.faces_synthesized), (outer.n_faces(), 0));
        let kept = VoxelParams { fill_cavities: false, ..Default::default() };
        let (_, rep) = transfer_voxel(m.clone(), &w, &inner, &kept).unwrap();
        assert_eq!((rep.source_faces, rep.faces_synthesized), (m.n_faces(), 0));
        // FYM-FIX312: faces on a hidden input surface have a source (the full input): none is synthesized
        let (_, rep) = transfer_voxel(m.clone(), &w, &inner, &p).unwrap();
        assert_eq!(rep.faces_synthesized, 0);
        let away = crate::primitives::icosphere(0.2, 1);
        let (_, rep) = transfer_voxel(m, &w, &away, &p).unwrap();
        assert_eq!(rep.faces_synthesized, away.n_faces());
    }

    /// FYM-FIX312b: when no output face takes the visible set (all take the full input), the extra UV sets survive.
    #[test]
    fn voxel_keeps_extra_uv_sets_when_every_face_takes_the_full_input() {
        let mut m = crate::primitives::icosphere(1.0, 1);
        let inner = crate::primitives::icosphere(0.5, 1);
        let off = m.positions.len() as u32;
        m.positions.extend(&inner.positions);
        m.triangles.extend(inner.triangles.iter().map(|t| t.map(|v| v + off)));
        let corners = 3 * m.n_faces();
        let w = WedgeAttrs {
            uv0: vec![[0.25, 0.5]; corners],
            uv_extra: vec![vec![[0.125, 0.75]; corners], Vec::new(), vec![[0.625, 0.375]; corners]],
            ..Default::default()
        };
        let (out, rep) = transfer_voxel(m, &w, &inner, &VoxelParams::default()).unwrap();
        assert_eq!(rep.faces_synthesized, 0);
        let n = 3 * inner.n_faces();
        assert_eq!(out.uv0, vec![[0.25, 0.5]; n]);
        assert_eq!(out.uv_extra, vec![vec![[0.125, 0.75]; n], Vec::new(), vec![[0.625, 0.375]; n]]);
    }

    #[test]
    fn empty_attrs_returns_meta_only() {
        let m = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
        let mut w = WedgeAttrs::default();
        w.notes.push("kept".into());
        let (out, rep) = transfer_attrs(m.clone(), &w, &m).unwrap();
        assert!(out.is_empty());
        assert_eq!(out.notes, vec!["kept".to_string()]);
        assert_eq!(rep.faces_out, 1);
    }
}
