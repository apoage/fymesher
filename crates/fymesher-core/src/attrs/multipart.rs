//! FYM-A12: the multi-part chain (`cull.hidden_components`, `cull.crumbs`, `decimate.qem_multipart`; FYM-D1 / FYM-MP1)
//! under `run --attributes`. The per-corner tables follow every face drop (a dropped component takes its corners and
//! texels with it), the per-component QEM is the single-mesh attribute engine ([`super::decimate::decimate_attrs`]) run
//! on each component with its budget share, and a small part replaced by a box / hull proxy gets tables by a planar
//! projection INTO the UV bounding box of the part's own largest chart (`proxy_uv: approximate`, no re-bake).

use std::collections::HashMap;

use serde::Serialize;

use super::WedgeAttrs;
use crate::mesh::TriMesh;

/// The tables of the faces `faces` of `w` (in that order); per-corner tables keep their corners, `material` its ids.
pub fn subset_faces(w: &WedgeAttrs, faces: &[usize]) -> WedgeAttrs {
    fn g3<T: Copy>(t: &[T], faces: &[usize]) -> Vec<T> {
        if t.is_empty() {
            return Vec::new();
        }
        faces.iter().flat_map(|&f| [t[3 * f], t[3 * f + 1], t[3 * f + 2]]).collect()
    }
    let mut o = w.meta_only();
    o.uv0 = g3(&w.uv0, faces);
    o.normal = g3(&w.normal, faces);
    o.color0 = g3(&w.color0, faces);
    o.uv_extra = w.uv_extra.iter().map(|t| g3(t, faces)).collect();
    o.skin = g3(&w.skin, faces);
    if !w.material.is_empty() {
        o.material = faces.iter().map(|&f| w.material[f]).collect();
    }
    o
}

/// [`subset_faces`] for a keep mask over the faces; the mask must cover exactly the faces `w` belongs to (a mask of
/// another mesh would silently move corners onto the wrong faces).
pub fn filter_faces(w: &WedgeAttrs, keep_face: &[bool]) -> crate::Result<WedgeAttrs> {
    w.validate(keep_face.len())?;
    let faces: Vec<usize> = (0..keep_face.len()).filter(|&f| keep_face[f]).collect();
    Ok(subset_faces(w, &faces))
}

/// Concatenate the tables of `parts` (face order = part order) under the material table / sources / notes of `base`.
/// A table present on the base is present on every part (I2: never partial).
pub fn concat(base: &WedgeAttrs, parts: &[&WedgeAttrs]) -> WedgeAttrs {
    let mut o = base.meta_only();
    if !base.uv0.is_empty() {
        o.uv0 = parts.iter().flat_map(|p| p.uv0.iter().copied()).collect();
    }
    if !base.normal.is_empty() {
        o.normal = parts.iter().flat_map(|p| p.normal.iter().copied()).collect();
    }
    if !base.color0.is_empty() {
        o.color0 = parts.iter().flat_map(|p| p.color0.iter().copied()).collect();
    }
    if !base.material.is_empty() {
        o.material = parts.iter().flat_map(|p| p.material.iter().copied()).collect();
    }
    if !base.skin.is_empty() {
        o.skin = parts.iter().flat_map(|p| p.skin.iter().copied()).collect();
    }
    o.uv_extra = (0..base.uv_extra.len())
        .map(|i| {
            if base.uv_extra[i].is_empty() {
                Vec::new()
            } else {
                parts.iter().flat_map(|p| p.uv_extra[i].iter().copied()).collect()
            }
        })
        .collect();
    o
}

fn uv_tri_area(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f64 {
    let (a, b, c) = (a.map(f64::from), b.map(f64::from), c.map(f64::from));
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs()
}

/// Absolute `uv0` area of the faces where `sel[f]` is true (`0` without `uv0`).
pub fn uv0_area(w: &WedgeAttrs, sel: impl Fn(usize) -> bool, n_faces: usize) -> f64 {
    if w.uv0.is_empty() {
        return 0.0;
    }
    (0..n_faces).filter(|&f| sel(f)).map(|f| uv_tri_area(w.uv0[3 * f], w.uv0[3 * f + 1], w.uv0[3 * f + 2])).sum()
}

/// What a face drop under `--attributes` took with it (one record per drop stage).
#[derive(Clone, Debug, Default, Serialize)]
pub struct AttrDropReport {
    /// Components dropped.
    pub components_dropped: usize,
    /// Faces dropped.
    pub faces_dropped: usize,
    /// Share of the input surface area dropped.
    pub area_share: f64,
    /// `uv0` area (UV units, absolute) of the dropped faces: the texels freed.
    pub uv_area_freed: f64,
    /// `uv0` area freed as a share of the input's `uv0` area (`0` without `uv0`).
    pub uv_area_freed_share: f64,
    /// Faces after the stage.
    pub faces_after: usize,
    /// Edge-connected components after the stage.
    pub components_after: usize,
}

/// The [`AttrDropReport`] of a keep mask over `m` (whose tables are `w`).
pub fn drop_report(m: &TriMesh, w: &WedgeAttrs, keep_face: &[bool], components_dropped: usize, components_after: usize) -> AttrDropReport {
    let nf = m.n_faces();
    let total_area: f64 = (0..nf).map(|f| m.face_area(f)).sum();
    let dropped_area: f64 = (0..nf).filter(|&f| !keep_face[f]).map(|f| m.face_area(f)).sum();
    let uv_total = uv0_area(w, |_| true, nf);
    let uv_freed = uv0_area(w, |f| !keep_face[f], nf);
    AttrDropReport {
        components_dropped,
        faces_dropped: keep_face.iter().filter(|&&k| !k).count(),
        area_share: if total_area > 0.0 { dropped_area / total_area } else { 0.0 },
        uv_area_freed: uv_freed,
        uv_area_freed_share: if uv_total > 0.0 { uv_freed / uv_total } else { 0.0 },
        faces_after: nf - keep_face.iter().filter(|&&k| !k).count(),
        components_after,
    }
}

/// The first face seen on an edge and its two end UVs (edge-key order).
type EdgeUv = (usize, [f32; 2], [f32; 2]);

/// UV charts of the faces `faces` of `m` (two faces are in one chart when they share an edge whose two end corners
/// carry the same `uv0` on both faces). Returns the face lists, in first-face order.
fn uv_charts(m: &TriMesh, w: &WedgeAttrs, faces: &[usize]) -> Vec<Vec<usize>> {
    let n = faces.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut first: HashMap<(u32, u32), EdgeUv> = HashMap::new();
    for (i, &f) in faces.iter().enumerate() {
        let t = m.triangles[f];
        for c in 0..3 {
            let (a, b) = (t[c], t[(c + 1) % 3]);
            let (ua, ub) = (w.uv0[3 * f + c], w.uv0[3 * f + (c + 1) % 3]);
            let (k, uk) = if a < b { ((a, b), (ua, ub)) } else { ((b, a), (ub, ua)) };
            match first.get(&k) {
                Some(&(j, u0, u1)) => {
                    if u0 == uk.0 && u1 == uk.1 {
                        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                        if ri != rj {
                            parent[ri.max(rj)] = ri.min(rj);
                        }
                    }
                }
                None => {
                    first.insert(k, (i, uk.0, uk.1));
                }
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut slot: HashMap<usize, usize> = HashMap::new();
    for (i, &f) in faces.iter().enumerate() {
        let r = find(&mut parent, i);
        let g = *slot.entry(r).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(f);
    }
    groups
}

fn bbox2(t: &[[f32; 2]], faces: &[usize]) -> ([f64; 2], [f64; 2]) {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for u in faces.iter().flat_map(|&f| &t[3 * f..3 * f + 3]) {
        lo = [lo[0].min(u[0] as f64), lo[1].min(u[1] as f64)];
        hi = [hi[0].max(u[0] as f64), hi[1].max(u[1] as f64)];
    }
    (lo, hi)
}

/// FYM-A12 (step 2c): the tables of a proxy `px` that replaces the part made of faces `faces` of `m` (tables `w`).
/// UVs: the proxy's vertices projected onto the plane of the part's two principal axes, normalised to `[0, 1]^2` and
/// mapped into the middle 80 % of the UV bounding box of the part's largest chart (by 3D area); the same chart's box in
/// every extra UV set. Material: that chart's. Normals: flat face normals. Colour: the area-weighted mean of the part's.
/// Skin: the influences of the part's corner nearest to each proxy vertex. Approximate by design (no re-bake).
pub fn proxy_attrs(m: &TriMesh, w: &WedgeAttrs, faces: &[usize], px: &TriMesh) -> WedgeAttrs {
    let mut o = w.meta_only();
    let nf = px.n_faces();
    let chart: Vec<usize> = if w.uv0.is_empty() {
        faces.to_vec()
    } else {
        let charts = uv_charts(m, w, faces);
        let area = |c: &[usize]| c.iter().map(|&f| m.face_area(f)).sum::<f64>();
        // the largest chart by 3D area; ties: the first
        let mut best: Option<(f64, Vec<usize>)> = None;
        for c in charts {
            let a = area(&c);
            if best.as_ref().is_none_or(|(ba, _)| a > *ba) {
                best = Some((a, c));
            }
        }
        best.map(|b| b.1).unwrap_or_default()
    };
    // principal plane of the part's points
    let mut vs: Vec<u32> = faces.iter().flat_map(|&f| m.triangles[f]).collect();
    vs.sort_unstable();
    vs.dedup();
    let pts: Vec<[f64; 3]> = vs.iter().map(|&v| m.positions[v as usize]).collect();
    let (ax, ay) = principal_axes(&pts);
    let proj: Vec<[f64; 2]> = px.positions.iter().map(|p| [dot3(*p, ax), dot3(*p, ay)]).collect();
    let mut plo = [f64::INFINITY; 2];
    let mut phi = [f64::NEG_INFINITY; 2];
    for q in &proj {
        plo = [plo[0].min(q[0]), plo[1].min(q[1])];
        phi = [phi[0].max(q[0]), phi[1].max(q[1])];
    }
    let unit = |q: [f64; 2]| -> [f64; 2] {
        std::array::from_fn(|k| if phi[k] > plo[k] { (q[k] - plo[k]) / (phi[k] - plo[k]) } else { 0.5 })
    };
    let map_into = |t: &[[f32; 2]]| -> Vec<[f32; 2]> {
        let (lo, hi) = bbox2(t, &chart);
        let mut out = Vec::with_capacity(3 * nf);
        for tri in &px.triangles {
            for &v in tri {
                let u = unit(proj[v as usize]);
                out.push(std::array::from_fn(|k| (lo[k] + (0.1 + 0.8 * u[k]) * (hi[k] - lo[k])) as f32));
            }
        }
        out
    };
    if !w.uv0.is_empty() {
        o.uv0 = map_into(&w.uv0);
    }
    o.uv_extra = w.uv_extra.iter().map(|t| if t.is_empty() { Vec::new() } else { map_into(t) }).collect();
    if !w.material.is_empty() {
        let mut by: HashMap<u32, f64> = HashMap::new();
        for &f in &chart {
            *by.entry(w.material[f]).or_default() += m.face_area(f);
        }
        let mat = by.into_iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))).map(|x| x.0).unwrap_or(0);
        o.material = vec![mat; nf];
    }
    if !w.normal.is_empty() {
        o.normal = (0..nf)
            .flat_map(|f| {
                let n = px.face_normal(f);
                let n = [n[0] as f32, n[1] as f32, n[2] as f32];
                [n, n, n]
            })
            .collect();
    }
    if !w.color0.is_empty() {
        let mut acc = [0.0f64; 4];
        let mut wsum = 0.0;
        for &f in faces {
            let a = m.face_area(f).max(1e-30);
            for col in &w.color0[3 * f..3 * f + 3] {
                for (x, &y) in acc.iter_mut().zip(col) {
                    *x += a * y as f64;
                }
            }
            wsum += 3.0 * a;
        }
        let col: [f32; 4] = std::array::from_fn(|k| (acc[k] / wsum) as f32);
        o.color0 = vec![col; 3 * nf];
    }
    if !w.skin.is_empty() {
        let corners: Vec<(usize, [f64; 3])> =
            faces.iter().flat_map(|&f| (0..3).map(move |c| (3 * f + c, m.positions[m.triangles[f][c] as usize]))).collect();
        let nearest = |p: [f64; 3]| -> usize {
            let mut best = (f64::INFINITY, corners[0].0);
            for &(k, q) in &corners {
                let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                if d < best.0 {
                    best = (d, k);
                }
            }
            best.1
        };
        o.skin = px.triangles.iter().flat_map(|t| t.map(|v| w.skin[nearest(px.positions[v as usize])])).collect();
    }
    o
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Two leading principal axes of `pts` (power iteration on the covariance; deterministic).
fn principal_axes(pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let n = pts.len().max(1) as f64;
    let c: [f64; 3] = std::array::from_fn(|k| pts.iter().map(|p| p[k] / n).sum());
    let mut cov = [[0.0f64; 3]; 3];
    for p in pts {
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        for (row, di) in cov.iter_mut().zip(d) {
            for (x, dj) in row.iter_mut().zip(d) {
                *x += di * dj;
            }
        }
    }
    let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] { std::array::from_fn(|i| dot3(m[i], v)) };
    let norm = |v: [f64; 3]| -> Option<[f64; 3]> {
        let l = dot3(v, v).sqrt();
        (l > 1e-300).then(|| v.map(|x| x / l))
    };
    let power = |m: &[[f64; 3]; 3], start: [f64; 3]| -> Option<[f64; 3]> {
        let mut v = norm(start)?;
        for _ in 0..64 {
            v = norm(mul(m, v))?;
        }
        Some(v)
    };
    let e1 = power(&cov, [1.0, 0.7, 0.3]).unwrap_or([1.0, 0.0, 0.0]);
    let lam = dot3(e1, mul(&cov, e1));
    let mut cov2 = cov;
    for (row, ei) in cov2.iter_mut().zip(e1) {
        for (x, ej) in row.iter_mut().zip(e1) {
            *x -= lam * ei * ej;
        }
    }
    let pick = if e1[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let ortho = |v: [f64; 3]| -> [f64; 3] {
        let d = dot3(v, e1);
        [v[0] - d * e1[0], v[1] - d * e1[1], v[2] - d * e1[2]]
    };
    let e2 = power(&cov2, ortho([0.3, 1.0, 0.7])).map(ortho).and_then(norm).or_else(|| norm(ortho(pick))).unwrap_or([0.0, 1.0, 0.0]);
    (e1, e2)
}

/// FYM-A12: the attribute side of `decimate.qem_multipart` under `--attributes` (sums over the decimated components).
#[derive(Clone, Debug, Default, Serialize)]
pub struct AttrMultipartReport {
    /// The step's budget.
    pub target_faces: usize,
    /// Faces in.
    pub faces_in: usize,
    /// Faces out.
    pub faces_out: usize,
    /// `faces_out <= target_faces`.
    pub budget_reached: bool,
    /// Components the attribute engine ran on.
    pub components_decimated: usize,
    /// Of those, components that stopped above their own budget share.
    pub components_budget_missed: usize,
    /// Faces those components kept above their share.
    pub faces_over_share: usize,
    /// Of those, components the error bound stopped.
    pub components_stopped_error_bound: usize,
    /// UV flips in the output (sum).
    pub uv_flips_out: usize,
    /// Opened seams (sum).
    pub opened_seams: usize,
    /// Largest per-component `stretch_p95`.
    pub stretch_p95_max: f64,
    /// Refused collapses: UV flip / UV stretch / normal flip (sums).
    pub refused_uv_flip: usize,
    /// See `refused_uv_flip`.
    pub refused_uv_stretch: usize,
    /// See `refused_uv_flip`.
    pub refused_normal_flip: usize,
    /// Seam edges in / out (sums over the decimated components).
    pub seam_edges_in: usize,
    /// See `seam_edges_in`.
    pub seam_edges_out: usize,
    /// Parts dropped inside the step (hidden / sub-pixel / over the proxy budget / retired at the floor) and what they
    /// took with them.
    pub parts_dropped: AttrDropReport,
    /// Parts replaced by a hull / box stand-in.
    pub proxies: usize,
    /// Faces those parts had.
    pub proxy_faces_in: usize,
    /// `"approximate"` when a stand-in got tables (planar projection into its part's own chart box, no re-bake).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proxy_uv: Option<&'static str>,
}

impl AttrMultipartReport {
    /// Fold one component's attribute report (`faces` out of a share of `target`).
    pub fn add_component(&mut self, r: &super::decimate::AttrDecimateReport, faces: usize, target: usize) {
        self.components_decimated += 1;
        if faces > target {
            self.components_budget_missed += 1;
            self.faces_over_share += faces - target;
        }
        if r.stopped == "error_bound" {
            self.components_stopped_error_bound += 1;
        }
        self.uv_flips_out += r.uv_flips_out;
        self.opened_seams += r.opened_seams;
        self.stretch_p95_max = self.stretch_p95_max.max(r.stretch_p95);
        self.refused_uv_flip += r.refused_uv_flip;
        self.refused_uv_stretch += r.refused_uv_stretch;
        self.refused_normal_flip += r.refused_normal_flip;
        self.seam_edges_in += r.seam_edges_in;
        self.seam_edges_out += r.seam_edges_out;
    }

    /// Close the report at `faces_out` output faces.
    pub fn finish(&mut self, faces_out: usize, _w_in: &WedgeAttrs) {
        self.faces_out = faces_out;
        self.budget_reached = faces_out <= self.target_faces;
    }
}
