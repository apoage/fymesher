//! FYM-A14: `skin.outer` under `--attributes` (docs/design/ATTRIBUTES_v01.md, step "outer skin").
//!
//! A boolean union only CUTS input triangles and DROPS the pieces inside other solids (Zhou, Grinspun, Zorin, Jacobson
//! 2016 "Mesh arrangements for solid geometry": cut, classify by winding number, keep; [`crate::skin`] follows its
//! edge-face formulation). Every output triangle is therefore a piece of ONE input triangle, and [`crate::skin`]
//! records that triangle and the barycentric weights of the piece's corners over it ([`ZipFace`]). This module
//! rebuilds the wedge tables from those records:
//! - UV sets, normals (renormalised), colours: barycentric mix of the source face's three corners (a corner that IS a
//!   source corner copies the value bit for bit) — [`crate::zip::carry_attrs`];
//! - materials: per source face;
//! - skin influences: interpolated per joint, sorted (largest first), truncated to 8 and renormalised (gltfpack's
//!   `filterBones` rule for the truncation); a source corner is copied bit for bit;
//! - tangents are never carried (the loaders drop them with a note: glTF 2.0 3.7.2.1, readers recompute).
//!
//! New seams appear only along the intersection curves: two input faces of different solids meet there and each
//! keeps its own corners (the wedge tables are per corner, so nothing is merged across the curve).
//!
//! Open sheets (open or non-manifold components) take no part in the union and are kept as they are (the rule of
//! [`crate::skin`], FYM-GM1b); they are reported, with the number that lie mostly inside the union
//! (generalized winding number, Jacobson et al. 2013, on up to 16 sampled faces) — never dropped.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use super::skin::{SkinW, MAX_INFLUENCES};
use super::WedgeAttrs;
use crate::mesh::TriMesh;
use crate::skin::{outer_skin, SkinParams, SkinReport};
use crate::zip::{carry_attrs, ZipFace};
use crate::Result;

/// What the attribute carry through `skin.outer` did (report block `skin_outer[].attributes`).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct OuterSkinAttrReport {
    pub faces_in: usize,
    pub faces_out: usize,
    /// input faces that reach the output unchanged (identity weights)
    pub input_faces_kept_whole: usize,
    /// input faces that reach the output as cut pieces
    pub input_faces_cut: usize,
    /// input faces of which nothing reaches the output (inside another solid, or a buried solid)
    pub input_faces_dropped: usize,
    /// surface area of the input / dropped as interior, and the dropped share
    pub area_in: f64,
    pub area_dropped: f64,
    pub area_dropped_share: f64,
    /// UV area (set 0) of the input / output / freed (input - output): texture space no longer referenced
    pub uv_area_in: f64,
    pub uv_area_out: f64,
    pub uv_area_freed: f64,
    /// output edges along an intersection curve (both ends made by the cut)
    pub curve_edges: usize,
    /// curve edges whose two sides differ in UV (any set), normal, colour or material: the new seams
    pub new_seam_edges: usize,
    /// open / non-manifold components kept as they are, their faces, and how many lie inside the union (of up to 16
    /// faces spread over the component, more than half the area has its centre at winding number > 1/2 against the
    /// closed output part)
    pub open_components_kept: usize,
    pub open_component_faces: usize,
    pub open_components_inside_union: usize,
    /// corners whose skin influences were interpolated (not a source corner)
    pub skin_corners_interpolated: usize,
}

/// Output of [`outer_skin_attrs`].
pub struct OuterSkinAttrs {
    pub mesh: TriMesh,
    pub attrs: WedgeAttrs,
    /// one record per output face: source face + barycentric corners
    pub faces: Vec<ZipFace>,
    pub report: SkinReport,
    pub attrs_report: OuterSkinAttrReport,
}

fn tri_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

fn uv_area(uv: &[[f32; 2]], f: usize) -> f64 {
    let (a, b, c) = (uv[3 * f], uv[3 * f + 1], uv[3 * f + 2]);
    0.5 * (((b[0] - a[0]) as f64) * ((c[1] - a[1]) as f64) - ((c[0] - a[0]) as f64) * ((b[1] - a[1]) as f64)).abs()
}

fn mesh_area(m: &TriMesh) -> f64 {
    m.triangles.iter().map(|t| tri_area(m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize])).sum()
}

/// Skin influences at barycentric weights `b` over the source corners `s`: per joint sum of `b_k * w_k`, sorted by
/// weight (largest first, then joint), at most [`MAX_INFLUENCES`], renormalised to 1.
pub fn interpolate_skin(s: [&SkinW; 3], b: [f64; 3]) -> SkinW {
    if let Some(k) = (0..3).find(|&k| b[k] == 1.0) {
        return *s[k];
    }
    let mut acc: Vec<(u16, f64)> = Vec::with_capacity(3 * MAX_INFLUENCES);
    for k in 0..3 {
        if b[k] <= 0.0 {
            continue;
        }
        for i in 0..MAX_INFLUENCES {
            let w = s[k].weights[i];
            if w <= 0.0 {
                continue;
            }
            let j = s[k].joints[i];
            match acc.iter_mut().find(|x| x.0 == j) {
                Some(x) => x.1 += b[k] * w as f64,
                None => acc.push((j, b[k] * w as f64)),
            }
        }
    }
    acc.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    acc.truncate(MAX_INFLUENCES);
    let sum: f64 = acc.iter().map(|x| x.1).sum();
    let mut o = SkinW::default();
    if sum <= 0.0 {
        // every weight of the mix is 0 (a corner with weight 0 on every non-zero source corner): nearest corner
        let k = (0..3).max_by(|&x, &y| b[x].total_cmp(&b[y])).unwrap_or(0);
        return *s[k];
    }
    for (i, (j, w)) in acc.into_iter().enumerate() {
        o.joints[i] = j;
        o.weights[i] = (w / sum) as f32;
    }
    o
}

/// `skin.outer` with the wedge tables carried: see the module documentation.
pub fn outer_skin_attrs(m: &TriMesh, w: &WedgeAttrs, p: &SkinParams) -> Result<OuterSkinAttrs> {
    w.validate(m.n_faces())?;
    crate::io::validate(m)?;
    let (mesh, faces, report) = outer_skin(m, p)?;
    let mut attrs = carry_attrs(w, &faces);
    let mut skin_corners_interpolated = 0usize;
    if !w.skin.is_empty() {
        attrs.skin = faces
            .iter()
            .flat_map(|z| {
                let s = [&w.skin[3 * z.src as usize], &w.skin[3 * z.src as usize + 1], &w.skin[3 * z.src as usize + 2]];
                std::array::from_fn::<_, 3, _>(|c| {
                    if !z.bary[c].contains(&1.0) {
                        skin_corners_interpolated += 1;
                    }
                    interpolate_skin(s, z.bary[c])
                })
            })
            .collect();
    }
    let mut r = OuterSkinAttrReport { faces_in: m.n_faces(), faces_out: mesh.n_faces(), skin_corners_interpolated, ..Default::default() };
    // per input face: kept whole / cut / dropped
    let mut seen = vec![0u8; m.n_faces()]; // 1 = whole, 2 = piece
    for z in &faces {
        let ident = (0..3).all(|c| z.bary[c][c] == 1.0);
        let s = &mut seen[z.src as usize];
        *s |= if ident { 1 } else { 2 };
    }
    for &s in &seen {
        match s {
            0 => r.input_faces_dropped += 1,
            1 => r.input_faces_kept_whole += 1,
            _ => r.input_faces_cut += 1,
        }
    }
    r.area_in = mesh_area(m);
    r.area_dropped = (r.area_in - mesh_area(&mesh)).max(0.0);
    r.area_dropped_share = if r.area_in > 0.0 { r.area_dropped / r.area_in } else { 0.0 };
    if !w.uv0.is_empty() {
        r.uv_area_in = (0..m.n_faces()).map(|f| uv_area(&w.uv0, f)).sum();
        r.uv_area_out = (0..mesh.n_faces()).map(|f| uv_area(&attrs.uv0, f)).sum();
        r.uv_area_freed = (r.uv_area_in - r.uv_area_out).max(0.0);
    }
    // curve vertices: some corner on them is not a source corner (only cut points are)
    let mut curve_v = vec![false; mesh.n_verts()];
    for (f, z) in faces.iter().enumerate() {
        for c in 0..3 {
            if !z.bary[c].contains(&1.0) {
                curve_v[mesh.triangles[f][c] as usize] = true;
            }
        }
    }
    // edges with both ends on the curve; their two sides compared corner by corner
    // edge -> (face, corner at the smaller vertex, corner at the larger vertex) per side
    type Sides = HashMap<(u32, u32), Vec<(usize, usize, usize)>>;
    let mut sides: Sides = HashMap::new();
    for (f, t) in mesh.triangles.iter().enumerate() {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            if curve_v[a as usize] && curve_v[b as usize] {
                let (ca, cb) = (3 * f + i, 3 * f + (i + 1) % 3);
                let (k, c) = if a < b { ((a, b), (f, ca, cb)) } else { ((b, a), (f, cb, ca)) };
                sides.entry(k).or_default().push(c);
            }
        }
    }
    let differ = |x: usize, y: usize| -> bool {
        (!attrs.uv0.is_empty() && attrs.uv0[x] != attrs.uv0[y])
            || attrs.uv_extra.iter().any(|t| !t.is_empty() && t[x] != t[y])
            || (!attrs.normal.is_empty() && attrs.normal[x] != attrs.normal[y])
            || (!attrs.color0.is_empty() && attrs.color0[x] != attrs.color0[y])
    };
    let mut keys: Vec<&(u32, u32)> = sides.keys().collect();
    keys.sort_unstable();
    for k in keys {
        let s = &sides[k];
        if s.len() != 2 {
            continue;
        }
        r.curve_edges += 1;
        let ((f0, a0, b0), (f1, a1, b1)) = (s[0], s[1]);
        let mat = !attrs.material.is_empty() && attrs.material[f0] != attrs.material[f1];
        if mat || differ(a0, a1) || differ(b0, b1) {
            r.new_seam_edges += 1;
        }
    }
    // open components kept: match `skin::outer_skin`'s component view (exact position weld unless `keep_vertex_ids`,
    // consistent orientation for closed solids, positive signed volume for the union solids; when `outer_skin` makes
    // no merge it returns `m.clone()` unwelded, so raw seam-split UV charts must be position-welded here too).
    let (wpos, wtris): (Vec<[f64; 3]>, Vec<[u32; 3]>) = if p.keep_vertex_ids {
        (mesh.positions.clone(), mesh.triangles.clone())
    } else {
        let mut ids: HashMap<[u64; 3], u32> = HashMap::with_capacity(mesh.n_verts());
        let mut pos = Vec::with_capacity(mesh.n_verts());
        let remap: Vec<u32> = mesh
            .positions
            .iter()
            .map(|q| {
                let key = [q[0].to_bits(), q[1].to_bits(), q[2].to_bits()];
                *ids.entry(key).or_insert_with(|| {
                    pos.push(*q);
                    (pos.len() - 1) as u32
                })
            })
            .collect();
        let tris = mesh.triangles.iter().map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]]).collect();
        (pos, tris)
    };
    let (lab, sizes) = crate::edges::face_components_by_vertex(&wtris, wpos.len(), |_| true);
    let mut comp_faces: Vec<Vec<u32>> = vec![Vec::new(); sizes.len()];
    for (f, &l) in lab.iter().enumerate() {
        comp_faces[l as usize].push(f as u32);
    }
    let mut closed_tris: Vec<[u32; 3]> = Vec::new();
    let mut open: Vec<&Vec<u32>> = Vec::new();
    for fs in &comp_faces {
        if fs.is_empty() {
            continue;
        }
        let mut directed: HashSet<(u32, u32)> = HashSet::with_capacity(fs.len() * 3);
        let mut undirected: HashMap<(u32, u32), u32> = HashMap::with_capacity(fs.len() * 2);
        let mut ok = true;
        for &f in fs {
            let t = wtris[f as usize];
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                ok = false;
                break;
            }
            for i in 0..3 {
                let (a, b) = (t[i], t[(i + 1) % 3]);
                if !directed.insert((a, b)) {
                    ok = false;
                }
                let e = if a < b { (a, b) } else { (b, a) };
                let c = undirected.entry(e).or_insert(0);
                *c += 1;
                if *c > 2 {
                    ok = false;
                }
            }
        }
        let closed_oriented = ok
            && undirected.values().all(|&c| c == 2)
            && directed.iter().all(|&(a, b)| directed.contains(&(b, a)));
        if closed_oriented {
            let org = wpos[wtris[fs[0] as usize][0] as usize];
            let vol: f64 = fs
                .iter()
                .map(|&f| {
                    let t = wtris[f as usize];
                    let [a, b, c] = t.map(|v| {
                        let q = wpos[v as usize];
                        [q[0] - org[0], q[1] - org[1], q[2] - org[2]]
                    });
                    (a[0] * (b[1] * c[2] - b[2] * c[1])
                        - a[1] * (b[0] * c[2] - b[2] * c[0])
                        + a[2] * (b[0] * c[1] - b[1] * c[0]))
                        / 6.0
                })
                .sum();
            if vol > 0.0 {
                closed_tris.extend(fs.iter().map(|&f| wtris[f as usize]));
            }
        } else {
            open.push(fs);
        }
    }
    r.open_components_kept = open.len();
    r.open_component_faces = open.iter().map(|v| v.len()).sum();
    if !closed_tris.is_empty() {
        let ar = |f: u32| {
            let t = wtris[f as usize];
            tri_area(wpos[t[0] as usize], wpos[t[1] as usize], wpos[t[2] as usize])
        };
        for fs in &open {
            // up to 16 faces evenly spread over the component; inside when more than half their area is inside
            let step = fs.len().div_ceil(16).max(1);
            let (mut a_in, mut a_all) = (0.0, 0.0);
            for &f in fs.iter().step_by(step) {
                let t = wtris[f as usize];
                let c = [0, 1, 2].map(|k| t.iter().map(|&v| wpos[v as usize][k]).sum::<f64>() / 3.0);
                let a = ar(f);
                a_all += a;
                if crate::skin::winding_tris(&wpos, &closed_tris, c) > 0.5 {
                    a_in += a;
                }
            }
            if a_all > 0.0 && a_in > 0.5 * a_all {
                r.open_components_inside_union += 1;
            }
        }
    }
    attrs.validate(mesh.n_faces())?;
    Ok(OuterSkinAttrs { mesh, attrs, faces, report, attrs_report: r })
}
