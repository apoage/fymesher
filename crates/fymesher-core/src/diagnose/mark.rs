//! `diagnose --mark`: a small mesh of ONLY the defect neighbourhoods: the seed faces of every class plus `rings`
//! vertex rings around them, one material and one vertex colour per defect class (grey = context ring), so a viewer
//! opens it at any input size. Faces keep their input orientation; vertices are compacted.
//!
//! FYM-DG2: the file has a total face cap (`--mark-max-faces`, default [`MARK_FACES_MAX`]): half of it (all of it
//! with `rings = 0`) goes to seed faces, shared between the classes by water-filling (a class that needs less gives
//! the rest to the others); inside a class the shown faces are spread over its clusters (faces joined by a shared
//! vertex): every cluster gets a share (water-filling again) and inside a cluster the faces are taken by an even
//! stride, never the first N. The rings fill the rest of the cap. `truncated` names shown / total per class.

use super::{Marks, MARK_CLASSES, MARK_CONTEXT_COLOR};
use crate::attrs::{MatRef, WedgeAttrs};
use crate::edges::Dsu;
use crate::mesh::TriMesh;
use serde_json::{json, Value};

/// Default total face cap of the mark file (FYM-DG2; DG1 wrote up to 2 M faces = 116 MB on a 17 M input).
pub const MARK_FACES_MAX: usize = 300_000;

/// Water-filling: split `budget` over `needs` (each gets at most its need; leftovers go to the others). Ties by index.
pub fn water_fill(needs: &[usize], budget: usize) -> Vec<usize> {
    let mut give = vec![0usize; needs.len()];
    let mut left = budget;
    let mut open: Vec<usize> = (0..needs.len()).filter(|&i| needs[i] > 0).collect();
    while left > 0 && !open.is_empty() {
        let share = (left / open.len()).max(1);
        let mut next = Vec::new();
        for &i in &open {
            if left == 0 {
                break;
            }
            let g = share.min(needs[i] - give[i]).min(left);
            give[i] += g;
            left -= g;
            if give[i] < needs[i] {
                next.push(i);
            }
        }
        open = next;
    }
    give
}

/// Pick `k` of `faces` spread over their clusters (shared-vertex components among `faces`).
fn spread_pick(m: &TriMesh, faces: &[u32], k: usize) -> Vec<u32> {
    if k >= faces.len() {
        return faces.to_vec();
    }
    // clusters: union faces sharing a vertex (via the first face seen at each vertex)
    let mut d = Dsu::new(faces.len());
    let mut first: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for (i, &f) in faces.iter().enumerate() {
        for &v in &m.triangles[f as usize] {
            match first.get(&v) {
                Some(&j) => {
                    d.union(i as u32, j);
                }
                None => {
                    first.insert(v, i as u32);
                }
            }
        }
    }
    drop(first);
    let mut by_root: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    for (i, &f) in faces.iter().enumerate() {
        by_root.entry(d.find(i as u32)).or_default().push(f);
    }
    let clusters: Vec<Vec<u32>> = by_root.into_values().collect();
    let pick_clusters: Vec<&Vec<u32>> = if clusters.len() > k {
        // more clusters than faces to show: an even stride over the clusters, one face each
        (0..k).map(|i| &clusters[i * clusters.len() / k]).collect()
    } else {
        clusters.iter().collect()
    };
    let needs: Vec<usize> = pick_clusters.iter().map(|c| c.len()).collect();
    let give = water_fill(&needs, k);
    let mut out = Vec::with_capacity(k);
    for (c, &g) in pick_clusters.iter().zip(&give) {
        let n = c.len();
        out.extend((0..g).map(|i| c[i * n / g.max(1)]));
    }
    out.sort_unstable();
    out
}

/// The mark mesh, its tables and a summary (faces per class, ring faces, truncation), at most `max_faces` faces.
pub fn mark_mesh(m: &TriMesh, marks: &Marks, rings: usize, max_faces: usize) -> (TriMesh, WedgeAttrs, Value) {
    let nf = m.n_faces();
    // class per face (priority order: a face in several classes takes the first)
    let mut cls = vec![u8::MAX; nf];
    let mut per_class: Vec<Vec<u32>> = vec![Vec::new(); MARK_CLASSES.len()];
    for (ci, (name, _)) in MARK_CLASSES.iter().enumerate() {
        let Some((_, list)) = marks.classes.iter().find(|(c, _)| c == name) else { continue };
        for &f in list {
            let fu = f as usize;
            if fu < nf && cls[fu] == u8::MAX {
                cls[fu] = ci as u8;
                per_class[ci].push(f);
            }
        }
    }
    let seed_budget = if rings == 0 { max_faces } else { max_faces.div_ceil(2) };
    let needs: Vec<usize> = per_class.iter().map(|v| v.len()).collect();
    let caps = water_fill(&needs, seed_budget);
    let mut inset = vec![false; nf];
    let mut shown = vec![0usize; MARK_CLASSES.len()];
    let mut truncated: Vec<&str> = Vec::new();
    for (ci, list) in per_class.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let pick = spread_pick(m, list, caps[ci]);
        if pick.len() < list.len() {
            truncated.push(MARK_CLASSES[ci].0);
        }
        shown[ci] = pick.len();
        for f in pick {
            inset[f as usize] = true;
        }
    }
    // faces that are a class's but not shown are plain context if a ring reaches them
    for f in 0..nf {
        if !inset[f] {
            cls[f] = u8::MAX;
        }
    }
    let seeds: usize = shown.iter().sum();
    // rings: faces touching a vertex of the current set, up to the total cap
    let mut ring_faces = 0usize;
    for _ in 0..rings {
        let mut vmark = vec![false; m.n_verts()];
        for (f, t) in m.triangles.iter().enumerate() {
            if inset[f] {
                for &v in t {
                    vmark[v as usize] = true;
                }
            }
        }
        for (f, t) in m.triangles.iter().enumerate() {
            if !inset[f] && seeds + ring_faces < max_faces && t.iter().any(|&v| vmark[v as usize]) {
                inset[f] = true;
                ring_faces += 1;
            }
        }
    }
    // compact
    let mut vmap = vec![u32::MAX; m.n_verts()];
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut mat = Vec::new();
    let mut col = Vec::new();
    let ctx = MARK_CLASSES.len() as u32;
    for (f, t) in m.triangles.iter().enumerate() {
        if !inset[f] {
            continue;
        }
        let nt = t.map(|v| {
            if vmap[v as usize] == u32::MAX {
                vmap[v as usize] = pos.len() as u32;
                pos.push(m.positions[v as usize]);
            }
            vmap[v as usize]
        });
        tris.push(nt);
        let k = if cls[f] == u8::MAX { ctx } else { cls[f] as u32 };
        mat.push(k);
        let c = if k == ctx { MARK_CONTEXT_COLOR } else { MARK_CLASSES[k as usize].1 };
        for _ in 0..3 {
            col.push([c[0], c[1], c[2], 1.0]);
        }
    }
    let mut materials: Vec<MatRef> = MARK_CLASSES
        .iter()
        .map(|(n, c)| MatRef { name: Some(format!("defect_{n}")), base_color: Some([c[0], c[1], c[2], 1.0]) })
        .collect();
    let c = MARK_CONTEXT_COLOR;
    materials.push(MatRef { name: Some("context_ring".into()), base_color: Some([c[0], c[1], c[2], 1.0]) });
    let mut per: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut trunc: serde_json::Map<String, Value> = serde_json::Map::new();
    for (ci, (name, _)) in MARK_CLASSES.iter().enumerate() {
        if shown[ci] > 0 {
            per.insert((*name).to_string(), json!(shown[ci]));
        }
        let total = marks.totals.iter().find(|(c, _)| c == name).map(|x| x.1).unwrap_or(0).max(needs[ci]);
        if total > 0 {
            trunc.insert((*name).to_string(), json!({"shown": shown[ci], "total": total}));
        }
    }
    let w = WedgeAttrs { color0: col, material: mat, materials, ..Default::default() };
    let summary = json!({"faces": tris.len(), "vertices": pos.len(), "seed_faces": seeds, "ring_faces": ring_faces,
        "rings": rings, "faces_per_class": per, "truncated_classes": truncated, "max_faces": max_faces,
        "truncated": trunc});
    (TriMesh::new(pos, tris), w, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_fill_gives_leftovers_to_the_others() {
        assert_eq!(water_fill(&[10, 1000, 0, 5], 100), vec![10, 85, 0, 5]);
        assert_eq!(water_fill(&[3, 3], 100), vec![3, 3]);
        assert_eq!(water_fill(&[50, 50, 50], 3), vec![1, 1, 1]);
    }
}
