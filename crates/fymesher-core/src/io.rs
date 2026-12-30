//! Mesh IO: OBJ (tobj), glTF/GLB (gltf) and PLY (`crate::io_ply`, FYM-IO1) in; OBJ and GLB out. Default loaders/writers handle positions +
//! triangles only (byte-identical legacy path); opt-in per-corner attributes live in `crate::attrs`.

use crate::mesh::TriMesh;
use std::io::Write;
use std::path::Path;

pub fn load(path: &Path) -> crate::Result<TriMesh> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "obj" => load_obj(path),
        "glb" | "gltf" => load_gltf(path),
        "ply" => crate::io_ply::load_ply(path),
        _ => Err(crate::Error::Format(ext)),
    }
}

/// FYM-FIX329: what the loads since the last [`take_load_notes`] dropped or changed, one line each.
static LOAD_NOTES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
/// A caller that never takes them (a long-lived library process) keeps at most this many.
const MAX_LOAD_NOTES: usize = 64;

pub(crate) fn load_note(path: &Path, what: std::fmt::Arguments<'_>) {
    let line = format!("'{}': {what}", path.display());
    let mut notes = LOAD_NOTES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if notes.len() < MAX_LOAD_NOTES && !notes.contains(&line) {
        notes.push(line);
    }
}

pub(crate) fn note_polygons(path: &Path, polygons: usize) {
    if polygons > 0 {
        load_note(path, format_args!("triangulated {polygons} polygon face(s) of more than 3 corners"));
    }
}

/// FYM-FIX329: the loader's lines (polygons triangulated, primitives skipped, faces the weld of a recipe / vertex-map
/// load dropped) since the last call; a file loaded twice gives its line once.
pub fn take_load_notes() -> Vec<String> {
    std::mem::take(&mut *LOAD_NOTES.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
}

/// Maximum vertex count for ear-clipping an OBJ polygon (`O(n^2)` worst case; FYM-D3).
/// Polygons with more vertices fall back to fan triangulation from their first vertex in `O(n)`.
pub const OBJ_EAR_CLIP_MAX_VERTS: usize = 4096;

/// Internal per-load polygon triangulation counts for [`load_obj`] (no report/stderr output exists on `load_obj`).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ObjTriangulateStats {
    pub(crate) ear_clipped: usize,
    pub(crate) fallbacks: usize,
}

pub fn load_obj(path: &Path) -> crate::Result<TriMesh> {
    load_obj_impl(path).map(|(m, _)| m)
}

fn load_obj_impl(path: &Path) -> crate::Result<(TriMesh, ObjTriangulateStats)> {
    let opts = tobj::LoadOptions { triangulate: false, single_index: false, ..Default::default() };
    let (models, _mats) = tobj::load_obj(path, &opts)?;
    let mut m = TriMesh::default();
    let mut stats = ObjTriangulateStats::default();
    let mut polygons = 0usize;
    for model in models {
        let mesh = model.mesh;
        let off = m.positions.len() as u32;
        m.positions.extend(mesh.positions.as_chunks::<3>().0.iter().map(|p| [p[0], p[1], p[2]]));
        let n = (mesh.positions.len() / 3) as u32;
        if mesh.face_arities.is_empty() {
            // Triangle-only mesh (tobj leaves face_arities empty): byte-identical fast path.
            // backstop only: tobj 4.0.5 already rejects out-of-range face indices (FaceVertexOutOfBounds) before this runs
            check_indices("obj", mesh.indices.as_chunks::<3>().0.iter().flatten().copied(), n)?;
            m.triangles.extend(mesh.indices.as_chunks::<3>().0.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
            continue;
        }
        check_indices("obj", mesh.indices.iter().copied(), n)?;
        let expected_idx = mesh.face_arities.iter().try_fold(0usize, |acc, &a| acc.checked_add(a as usize));
        if expected_idx != Some(mesh.indices.len()) {
            return Err(crate::Error::Invalid(format!(
                "obj: face arities sum ({expected_idx:?}) != index count ({})",
                mesh.indices.len()
            )));
        }
        let verts = &m.positions[off as usize..];
        let mut cur = 0usize;
        for &arity in &mesh.face_arities {
            let k = arity as usize;
            let poly = &mesh.indices[cur..cur + k];
            cur += k;
            polygons += usize::from(k > 3);
            match k {
                0 => return Err(tobj::LoadError::InvalidPolygon.into()),
                1 => m.triangles.push([poly[0] + off, poly[0] + off, poly[0] + off]),
                2 => m.triangles.push([poly[0] + off, poly[1] + off, poly[1] + off]),
                3 => m.triangles.push([poly[0] + off, poly[1] + off, poly[2] + off]),
                _ => triangulate_obj_polygon(verts, poly, off, &mut m.triangles, &mut stats),
            }
        }
    }
    note_polygons(path, polygons);
    Ok((m, stats))
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn dist_sq2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    dx * dx + dy * dy
}

#[inline]
fn emit_fan(poly: &[u32], off: u32, out: &mut Vec<[u32; 3]>) {
    let a = poly[0] + off;
    for w in poly[1..].windows(2) {
        out.push([a, w[0] + off, w[1] + off]);
    }
}

/// True when point `p` lies strictly in the interior of segment `u..v` (excluding endpoints).
#[inline]
fn point_strictly_on_seg(p: [f64; 2], u: [f64; 2], v: [f64; 2], luv: f64, tol: f64) -> bool {
    if orient2d(u, v, p).abs() > tol {
        return false;
    }
    let dx = v[0] - u[0];
    let dy = v[1] - u[1];
    let t = ((p[0] - u[0]) * dx + (p[1] - u[1]) * dy) / (luv * luv);
    t > 1e-12 && t < 1.0 - 1e-12
}

/// True if a 2D closed polygon (normalized to ~unit scale) has any non-adjacent edge crossings,
/// T-junctions, collinear edge overlaps, or 180-degree backtracking spikes.
fn poly_self_intersects(p2: &[[f64; 2]], non_zero_edges: &[(f64, f64, f64)]) -> bool {
    let m = non_zero_edges.len();
    for i in 0..m {
        let e1 = non_zero_edges[i];
        let e2 = non_zero_edges[(i + 1) % m];
        let cr = e1.0 * e2.1 - e1.1 * e2.0;
        let dt = e1.0 * e2.0 + e1.1 * e2.1;
        if cr.abs() <= 1e-12 * e1.2 * e2.2 && dt < 0.0 {
            return true;
        }
    }
    let n = p2.len();
    for i in 0..n {
        let a = p2[i];
        let b = p2[(i + 1) % n];
        let lab2 = dist_sq2(a, b);
        if lab2 <= 1e-28 {
            continue;
        }
        let lab = lab2.sqrt();
        let tol_ab = 1e-12 * lab;
        let (ax0, ax1) = if a[0] <= b[0] { (a[0], b[0]) } else { (b[0], a[0]) };
        let (ay0, ay1) = if a[1] <= b[1] { (a[1], b[1]) } else { (b[1], a[1]) };
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = p2[j];
            let d = p2[(j + 1) % n];
            let lcd2 = dist_sq2(c, d);
            if lcd2 <= 1e-28 {
                continue;
            }
            let (cx0, cx1) = if c[0] <= d[0] { (c[0], d[0]) } else { (d[0], c[0]) };
            if ax1 + 1e-12 < cx0 || cx1 + 1e-12 < ax0 {
                continue;
            }
            let (cy0, cy1) = if c[1] <= d[1] { (c[1], d[1]) } else { (d[1], c[1]) };
            if ay1 + 1e-12 < cy0 || cy1 + 1e-12 < ay0 {
                continue;
            }
            let lcd = lcd2.sqrt();
            let tol_cd = 1e-12 * lcd;
            let o1 = orient2d(a, b, c);
            let o2 = orient2d(a, b, d);
            let o3 = orient2d(c, d, a);
            let o4 = orient2d(c, d, b);
            let straddles_ab = (o1 > tol_ab && o2 < -tol_ab) || (o1 < -tol_ab && o2 > tol_ab);
            let straddles_cd = (o3 > tol_cd && o4 < -tol_cd) || (o3 < -tol_cd && o4 > tol_cd);
            if straddles_ab && straddles_cd {
                return true;
            }
            if o1.abs() <= tol_ab && o2.abs() <= tol_ab {
                // Collinear non-adjacent edges: check for positive-length overlap.
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let tc = ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / lab2;
                let td = ((d[0] - a[0]) * dx + (d[1] - a[1]) * dy) / lab2;
                let lo = tc.min(td);
                let hi = tc.max(td);
                if hi > 1e-12 && lo < 1.0 - 1e-12 {
                    return true;
                }
                continue;
            }
            if point_strictly_on_seg(c, a, b, lab, tol_ab)
                || point_strictly_on_seg(d, a, b, lab, tol_ab)
                || point_strictly_on_seg(a, c, d, lcd, tol_cd)
                || point_strictly_on_seg(b, c, d, lcd, tol_cd)
            {
                return true;
            }
        }
    }
    false
}

/// Triangulate an OBJ polygon (`poly.len() >= 4`) in its Newell best-fit plane:
/// - convex polygons emit the exact same fan as `tobj` (`[v0, v_i, v_{i+1}]`), byte-identical;
/// - concave simple polygons up to [`OBJ_EAR_CLIP_MAX_VERTS`] are ear-clipped (`O(n^2)` worst case);
/// - degenerate, self-intersecting, or `> OBJ_EAR_CLIP_MAX_VERTS` polygons fall back to the fan (counted).
pub(crate) fn triangulate_obj_polygon(
    verts: &[[f64; 3]],
    poly: &[u32],
    off: u32,
    out: &mut Vec<[u32; 3]>,
    stats: &mut ObjTriangulateStats,
) {
    let n = poly.len();
    if n > OBJ_EAR_CLIP_MAX_VERTS {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    }

    // Translate to poly[0] and normalize to [-1, 1]^3 for scale- and translation-invariant predicates.
    let origin = verts[poly[0] as usize];
    if !origin.iter().all(|x| x.is_finite()) {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    }
    let mut q = Vec::with_capacity(n);
    let mut scale = 0.0f64;
    for &vi in poly {
        let p = verts[vi as usize];
        if !p.iter().all(|x| x.is_finite()) {
            emit_fan(poly, off, out);
            stats.fallbacks += 1;
            return;
        }
        let d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
        let m = d[0].abs().max(d[1].abs()).max(d[2].abs());
        if !m.is_finite() {
            emit_fan(poly, off, out);
            stats.fallbacks += 1;
            return;
        }
        scale = scale.max(m);
        q.push(d);
    }
    if !scale.is_finite() || scale == 0.0 {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    }
    let inv_scale = 1.0 / scale;
    for d in &mut q {
        d[0] *= inv_scale;
        d[1] *= inv_scale;
        d[2] *= inv_scale;
    }

    // Newell best-fit normal (2 * vector area, matching the polygon's own right-hand winding).
    let (mut nx, mut ny, mut nz) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let a = q[i];
        let b = q[(i + 1) % n];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    if !nlen.is_finite() || nlen <= 1e-14 {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    }
    let nh = [nx / nlen, ny / nlen, nz / nlen];
    let (ax, ay, az) = (nh[0].abs(), nh[1].abs(), nh[2].abs());
    let ref_axis = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u0 = cross3(nh, ref_axis);
    let ul = dot3(u0, u0).sqrt();
    let u = [u0[0] / ul, u0[1] / ul, u0[2] / ul];
    let v = cross3(nh, u);
    // Right-handed basis (u x v = nh): projected 2D polygon always has positive signed area == nlen (CCW).
    let p2: Vec<[f64; 2]> = q.iter().map(|&pt| [dot3(pt, u), dot3(pt, v)]).collect();

    // Non-zero edges for exact O(n) convexity + winding-number check (distinguishes simple convex from pentagrams).
    let mut non_zero_edges = Vec::with_capacity(n);
    for i in 0..n {
        let dx = p2[(i + 1) % n][0] - p2[i][0];
        let dy = p2[(i + 1) % n][1] - p2[i][1];
        let len = dx.hypot(dy);
        if len > 1e-14 {
            non_zero_edges.push((dx, dy, len));
        }
    }
    if non_zero_edges.len() < 3 {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    }
    let m = non_zero_edges.len();
    let mut is_convex = true;
    let mut turn_sum = 0.0;
    for i in 0..m {
        let e1 = non_zero_edges[i];
        let e2 = non_zero_edges[(i + 1) % m];
        let cr = e1.0 * e2.1 - e1.1 * e2.0;
        let dt = e1.0 * e2.0 + e1.1 * e2.1;
        let prod = e1.2 * e2.2;
        if cr < -1e-12 * prod || (cr.abs() <= 1e-12 * prod && dt < 0.0) {
            is_convex = false;
            break;
        }
        turn_sum += cr.max(0.0).atan2(dt);
    }
    if is_convex && (turn_sum - std::f64::consts::TAU).abs() < 1e-4 {
        emit_fan(poly, off, out);
        return;
    }

    if poly_self_intersects(&p2, &non_zero_edges) {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    }

    // Linked-list ear clipping (O(n^2) worst case: cached ear scores updated only at prev/next of clipped ear).
    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut alive = vec![true; n];
    let mut rem = n;
    let mut tentative: Vec<[u32; 3]> = Vec::with_capacity(n - 2);

    // Peel consecutive zero-length edges first so every remaining edge has positive length.
    let mut cur = 0usize;
    for _ in 0..n {
        if rem <= 3 {
            break;
        }
        let nxt = next[cur];
        if dist_sq2(p2[cur], p2[nxt]) <= 1e-28 {
            let prv = prev[cur];
            tentative.push([poly[prv] + off, poly[cur] + off, poly[nxt] + off]);
            alive[cur] = false;
            next[prv] = nxt;
            prev[nxt] = prv;
            rem -= 1;
        }
        cur = nxt;
    }
    let Some(mut head) = alive.iter().position(|&a| a) else {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    };

    let is_reflex_or_collinear = |k: usize, prev: &[usize], next: &[usize]| -> bool {
        let a = p2[prev[k]];
        let b = p2[k];
        let c = p2[next[k]];
        let l1 = dist_sq2(a, b).sqrt();
        let l2 = dist_sq2(b, c).sqrt();
        orient2d(a, b, c) <= 1e-12 * (l1 * l2).max(1e-24)
    };
    let mut reflex = vec![false; n];
    {
        let mut c = head;
        for _ in 0..rem {
            reflex[c] = is_reflex_or_collinear(c, &prev, &next);
            c = next[c];
        }
    }

    let mut eval_budget = 8 * n;
    let eval_ear = |k: usize, strict: bool, prev: &[usize], next: &[usize], reflex: &[bool], budget: &mut usize| -> f64 {
        if *budget == 0 {
            return -1.0;
        }
        *budget -= 1;
        let pk = prev[k];
        let nk = next[k];
        let (a, b, c) = (p2[pk], p2[k], p2[nk]);
        let ar = orient2d(a, b, c);
        if strict {
            if ar <= 1e-14 * nlen {
                return -1.0;
            }
        } else if ar < -1e-12 * nlen {
            return -1.0;
        }
        let tol = 1e-12 * ar.max(1e-14 * nlen);
        let x0 = a[0].min(b[0]).min(c[0]) - 1e-12;
        let x1 = a[0].max(b[0]).max(c[0]) + 1e-12;
        let y0 = a[1].min(b[1]).min(c[1]) - 1e-12;
        let y1 = a[1].max(b[1]).max(c[1]) + 1e-12;
        let mut j = next[nk];
        while j != pk {
            if !strict || reflex[j] {
                let pt = p2[j];
                if (x0..=x1).contains(&pt[0])
                    && (y0..=y1).contains(&pt[1])
                    && orient2d(a, b, pt) >= -tol
                    && orient2d(b, c, pt) >= -tol
                    && orient2d(c, a, pt) >= -tol
                {
                    return -1.0;
                }
            }
            j = next[j];
        }
        let denom = dist_sq2(a, b) + dist_sq2(b, c) + dist_sq2(c, a);
        if denom > 0.0 {
            ar.max(0.0) / denom
        } else {
            0.0
        }
    };

    let mut ear_score = vec![-1.0f64; n];
    if rem > 3 {
        let mut c = head;
        for _ in 0..rem {
            ear_score[c] = eval_ear(c, true, &prev, &next, &reflex, &mut eval_budget);
            c = next[c];
        }
    }

    let mut area_sum = 0.0;
    while rem > 3 {
        let mut best_k: Option<usize> = None;
        let mut best_q = -1.0f64;
        let mut c = head;
        for _ in 0..rem {
            if ear_score[c] > best_q {
                best_q = ear_score[c];
                best_k = Some(c);
            }
            c = next[c];
        }
        if best_k.is_none() {
            // Rare stall recovery: refresh strict ears once, then allow collinear/zero-area ears.
            let mut c = head;
            for _ in 0..rem {
                let q = eval_ear(c, true, &prev, &next, &reflex, &mut eval_budget);
                ear_score[c] = q;
                if q > best_q {
                    best_q = q;
                    best_k = Some(c);
                }
                c = next[c];
            }
        }
        if best_k.is_none() {
            let mut c = head;
            for _ in 0..rem {
                let q = eval_ear(c, false, &prev, &next, &reflex, &mut eval_budget);
                if q > best_q {
                    best_q = q;
                    best_k = Some(c);
                }
                c = next[c];
            }
        }
        let Some(k) = best_k else {
            emit_fan(poly, off, out);
            stats.fallbacks += 1;
            return;
        };
        let pk = prev[k];
        let nk = next[k];
        area_sum += orient2d(p2[pk], p2[k], p2[nk]);
        tentative.push([poly[pk] + off, poly[k] + off, poly[nk] + off]);
        alive[k] = false;
        next[pk] = nk;
        prev[nk] = pk;
        rem -= 1;
        if head == k {
            head = nk;
        }
        reflex[pk] = is_reflex_or_collinear(pk, &prev, &next);
        reflex[nk] = is_reflex_or_collinear(nk, &prev, &next);
        if rem > 3 {
            ear_score[pk] = eval_ear(pk, true, &prev, &next, &reflex, &mut eval_budget);
            ear_score[nk] = eval_ear(nk, true, &prev, &next, &reflex, &mut eval_budget);
        }
    }

    if rem == 3 {
        let a = head;
        let b = next[a];
        let c = next[b];
        let ar = orient2d(p2[a], p2[b], p2[c]);
        if ar < -1e-12 * nlen {
            emit_fan(poly, off, out);
            stats.fallbacks += 1;
            return;
        }
        area_sum += ar;
        tentative.push([poly[a] + off, poly[b] + off, poly[c] + off]);
    }
    if tentative.len() != n - 2 || (area_sum - nlen).abs() > 1e-6 * nlen {
        emit_fan(poly, off, out);
        stats.fallbacks += 1;
        return;
    }
    out.extend_from_slice(&tentative);
    stats.ear_clipped += 1;
}

/// Every triangle index must address an existing vertex of its own primitive/model: Err naming the format.
fn check_indices(fmt: &str, idx: impl Iterator<Item = u32>, n_verts: u32) -> crate::Result<()> {
    for i in idx {
        if i >= n_verts {
            return Err(crate::Error::Invalid(format!("{fmt}: triangle index {i} >= vertex count {n_verts}")));
        }
    }
    Ok(())
}

/// Most vertices one glTF/GLB file may load, summed over every primitive instance (2^31 = 2,147,483,648). Vertex
/// indices are `u32` with `u32::MAX` as the "none" sentinel in the topology code, and Blender meshes index vertices with int32,
/// so every index must stay <= i32::MAX: 2^31 vertices is the largest count that keeps both
/// exact. The total triangle count has no fixed cap: the output is reserved with `try_reserve`, so a scene too big
/// for memory is an Err ("cannot allocate"), never an abort.
pub const GLTF_MAX_VERTICES: usize = 1 << 31;
/// Most elements of an accessor without a bufferView (sparse, zero-filled base): nothing on disk bounds its count,
/// so it is capped (2^28 = 268,435,456 elements; the gltf reader would otherwise size it from the JSON alone).
pub const GLTF_MAX_ELEMENTS: usize = 1 << 28;
/// Floor of the zero-fill budget: elements of accessors without a bufferView (zero-filled, nothing in the file backs
/// them), summed over every primitive that reads them (each mesh once), may not exceed
/// max(GLTF_VIEWLESS_FLOOR, bytes of the glTF/GLB file + its external buffers). 2^16 = 65,536.
pub const GLTF_VIEWLESS_FLOOR: usize = 1 << 16;
/// Most node visits while walking the scene graph (several scenes may list the same root node).
pub const GLTF_MAX_NODE_VISITS: usize = 1 << 24;

/// Caps [`load_gltf_with`] applies. [`Default`] = [`GLTF_MAX_VERTICES`] and [`GLTF_MAX_NODE_VISITS`], which is what
/// [`load_gltf`] uses; lower values let tests reach the cap paths with small files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GltfLimits {
    pub max_vertices: usize,
    pub max_node_visits: usize,
}

impl Default for GltfLimits {
    fn default() -> Self {
        GltfLimits { max_vertices: GLTF_MAX_VERTICES, max_node_visits: GLTF_MAX_NODE_VISITS }
    }
}

/// Zero-fill budget (see [`GLTF_VIEWLESS_FLOOR`]): elements of view-less accessors read so far, and the limit.
pub(crate) struct ViewlessBudget {
    pub(crate) used: usize,
    pub(crate) limit: usize,
}

/// Running output size while the scene graph is walked: vertices against the cap, indices only overflow-checked.
#[derive(Default)]
struct Totals {
    verts: usize,
    idx: usize,
}

impl Totals {
    /// Add one mesh instance of `nv` vertices and `ni` triangle indices; Err text when the vertex cap is passed.
    fn add(&mut self, nv: usize, ni: usize, lim: &GltfLimits) -> Result<(), String> {
        let verts = self.verts.checked_add(nv).filter(|&n| n <= lim.max_vertices);
        let Some(verts) = verts else {
            return Err(format!("scene has more than {} vertices (limit; vertex indices must fit in 31 bits)", lim.max_vertices));
        };
        let Some(idx) = self.idx.checked_add(ni) else {
            return Err(format!("scene has more than {} triangle indices", usize::MAX));
        };
        (self.verts, self.idx) = (verts, idx);
        Ok(())
    }
}

pub(crate) fn inv(fmt: &str, msg: impl std::fmt::Display) -> crate::Error {
    crate::Error::Invalid(format!("{fmt}: {msg}"))
}

fn u32_le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// One GLB chunk at `at`: (data, type, end). Lengths are checked against the file, never trusted.
fn glb_chunk<'a>(b: &'a [u8], at: usize, what: &str, fmt: &str) -> crate::Result<(&'a [u8], [u8; 4], usize)> {
    if b.len() - at < 8 {
        return Err(inv(fmt, format!("GLB {what} chunk header truncated ({} of 8 bytes)", b.len() - at)));
    }
    let len = u32_le(b, at) as usize;
    let ty = [b[at + 4], b[at + 5], b[at + 6], b[at + 7]];
    let body = at + 8;
    if len > b.len() - body {
        return Err(inv(fmt, format!("GLB {what} chunk length {len} runs past the end of the file ({} bytes left)", b.len() - body)));
    }
    Ok((&b[body..body + len], ty, body + len))
}

/// GLB container: 12-byte header (magic, version 2, total length == file size), a JSON chunk, an optional BIN chunk
/// (anything after the BIN chunk is ignored, as before).
fn split_glb<'a>(b: &'a [u8], fmt: &str) -> crate::Result<(&'a [u8], Option<&'a [u8]>)> {
    if b.len() < 12 {
        return Err(inv(fmt, format!("GLB header truncated ({} of 12 bytes)", b.len())));
    }
    let version = u32_le(b, 4);
    if version != 2 {
        return Err(inv(fmt, format!("GLB version {version} unsupported (only 2)")));
    }
    let length = u32_le(b, 8);
    if length as u64 != b.len() as u64 {
        return Err(inv(fmt, format!("GLB header length {length} != file size {}", b.len())));
    }
    let tyname = |t: [u8; 4]| String::from_utf8_lossy(&t).escape_debug().to_string();
    let (json, ty, next) = glb_chunk(b, 12, "JSON", fmt)?;
    if &ty != b"JSON" {
        return Err(inv(fmt, format!("first GLB chunk is '{}', expected 'JSON'", tyname(ty))));
    }
    if next == b.len() {
        return Ok((json, None));
    }
    let (bin, ty, _) = glb_chunk(b, next, "BIN", fmt)?;
    if &ty != b"BIN\0" {
        return Err(inv(fmt, format!("second GLB chunk is '{}', expected 'BIN'", tyname(ty))));
    }
    Ok((json, Some(bin)))
}

/// Percent-decoding of a relative buffer URI with the gltf crate's (urlencoding 2.1) rules: `%XX` with two hex digits
/// is decoded, anything else is kept literally; None when the result is not UTF-8 (the gltf crate panics there).
pub(crate) fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let hex = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h << 4 | l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).ok()
}

/// A buffer URI as shown in an error: escaped (one line), at most 200 characters.
fn shown_uri(uri: &str) -> String {
    let e: String = uri.escape_debug().collect();
    match e.char_indices().nth(200) {
        Some((at, _)) => format!("{}...", &e[..at]),
        None => e,
    }
}

/// Read a buffer's bytes. data: URIs go to the gltf crate's base64 decoder. Any other URI must be a relative path to a
/// file inside the glTF file's own directory `base` (FYM-T25): no scheme (`file:` included), no NUL, not absolute, no
/// `..` component (checked after percent-decoding, so `%2e%2e` is `..`), and after symlink resolution still inside the
/// resolved `base`. The file must be regular and is read up to `byteLength` bytes only (a FIFO or a directory is an
/// Err, not a hang).
fn read_buffer(fmt: &str, i: usize, uri: &str, base: &Path, self_real: Option<&Path>, want: usize) -> crate::Result<Vec<u8>> {
    use std::io::Read;
    use std::path::Component;
    if uri.starts_with("data:") {
        return gltf::buffer::Data::from_source(gltf::buffer::Source::Uri(uri), None)
            .map(|d| d.0)
            .map_err(|e| inv(fmt, format!("buffer {i} data: URI is not valid base64 ({e})")));
    }
    let label = format!("buffer {i} uri");
    let shown = shown_uri(uri);
    let rule = "buffer URIs must stay inside the glTF file's directory";
    let refuse = |why: &str| inv(fmt, format!("{label} '{shown}' refused: {why} ({rule})"));
    if uri.starts_with("//") || uri.starts_with("\\\\") {
        return Err(refuse("absolute path"));
    }
    if uri.contains('\\') {
        return Err(refuse("backslash in URI"));
    }
    if uri.contains(':') {
        return Err(refuse("scheme not supported (only data: URIs and relative paths)"));
    }
    let rel = percent_decode(uri).ok_or_else(|| inv(fmt, format!("buffer {i} uri is not valid percent-encoded UTF-8")))?;
    if rel.contains('\0') {
        return Err(refuse("contains a NUL"));
    }
    if rel.contains('\\') {
        return Err(refuse("backslash in URI"));
    }
    let relp = Path::new(&rel);
    if relp.is_absolute() || relp.components().any(|c| matches!(c, Component::RootDir | Component::Prefix(_))) {
        return Err(refuse("absolute path"));
    }
    if relp.components().any(|c| c == Component::ParentDir) {
        return Err(refuse("'..' component"));
    }
    let (real, exists) = crate::attrs::passthrough::resolve_inside(fmt, &label, &shown, &rel, base, rule, false)?;
    let base = if base.as_os_str().is_empty() { Path::new(".") } else { base };
    let file = base.join(relp);
    let file_shown = file.display();
    if !exists {
        return match std::fs::File::open(&real) {
            Err(e) => Err(inv(fmt, format!("buffer {i} file '{file_shown}': {e}"))),
            Ok(_) => Err(inv(fmt, format!("buffer {i} file '{file_shown}': not found"))),
        };
    }
    if self_real.is_some_and(|s| s == real) {
        return Err(refuse("names the glTF/GLB container file itself"));
    }
    let f = std::fs::File::open(&real).map_err(|e| inv(fmt, format!("buffer {i} file '{file_shown}': {e}")))?;
    let mut data = Vec::new();
    f.take(want as u64).read_to_end(&mut data).map_err(|e| inv(fmt, format!("buffer {i} file '{file_shown}': {e}")))?;
    Ok(data)
}

/// gltf 1.4.1 slices accessors with unchecked `start + stride * (count - 1) + size` and `offset + length`, which
/// panics in debug/test builds (and wraps in release) on crafted byteOffset/count values. Validate with checked
/// arithmetic before `prim.reader`: Err naming the accessor, never a panic. `comp` = component size: the start of
/// the data and the stride must be multiples of it (glTF 2.0 §3.6.2.4 data alignment).
#[allow(clippy::too_many_arguments)]
fn check_span(
    fmt: &str,
    what: &str,
    view: &gltf::buffer::View,
    buffers: &[gltf::buffer::Data],
    start: usize,
    count: usize,
    elem: usize,
    comp: usize,
) -> crate::Result<()> {
    let bad = || inv(fmt, format!("{what} accessor reads outside its buffer"));
    let buf = buffers.get(view.buffer().index()).ok_or_else(bad)?;
    let view_end = view.offset().checked_add(view.length()).ok_or_else(bad)?;
    if view_end > buf.0.len() {
        return Err(bad());
    }
    if count == 0 {
        return Ok(());
    }
    let stride = view.stride().unwrap_or(elem);
    if stride < elem {
        return Err(inv(fmt, format!("{what} accessor byteStride {stride} < element size {elem}")));
    }
    if !stride.is_multiple_of(comp) {
        return Err(inv(fmt, format!("{what} accessor byteStride {stride} is not a multiple of its component size {comp}")));
    }
    if !view.offset().checked_add(start).ok_or_else(bad)?.is_multiple_of(comp) {
        return Err(inv(fmt, format!("{what} accessor data is not aligned to its component size {comp}")));
    }
    let end = stride
        .checked_mul(count - 1)
        .and_then(|x| x.checked_add(start))
        .and_then(|x| x.checked_add(elem))
        .ok_or_else(bad)?;
    if end > view.length() {
        return Err(bad());
    }
    Ok(())
}

/// [`check_span`] for the attribute loader (FYM-A1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_span_pub(
    fmt: &str,
    what: &str,
    view: &gltf::buffer::View,
    buffers: &[gltf::buffer::Data],
    start: usize,
    count: usize,
    elem: usize,
    comp: usize,
) -> crate::Result<()> {
    check_span(fmt, what, view, buffers, start, count, elem, comp)
}

fn type_name(acc: &gltf::Accessor) -> String {
    use gltf::accessor::{DataType as D, Dimensions as M};
    let ct = match acc.data_type() {
        D::I8 => "BYTE",
        D::U8 => "UNSIGNED_BYTE",
        D::I16 => "SHORT",
        D::U16 => "UNSIGNED_SHORT",
        D::U32 => "UNSIGNED_INT",
        D::F32 => "FLOAT",
    };
    let ty = match acc.dimensions() {
        M::Scalar => "SCALAR",
        M::Vec2 => "VEC2",
        M::Vec3 => "VEC3",
        M::Vec4 => "VEC4",
        M::Mat2 => "MAT2",
        M::Mat3 => "MAT3",
        M::Mat4 => "MAT4",
    };
    format!("{}{ct} {ty}", if acc.normalized() { "normalized " } else { "" })
}

/// Everything the gltf crate's reader would otherwise trip over (panic, abort on a huge allocation, garbage read):
/// format (POSITION = FLOAT VEC3, indices = UNSIGNED_BYTE/SHORT/INT SCALAR), byte spans and alignment of the base and
/// sparse views, a count cap for a sparse accessor without a base view, sparse indices strictly increasing and < count.
/// `quant`: the file lists KHR_mesh_quantization in extensionsUsed (a non-FLOAT POSITION then gets a re-export hint).
fn check_accessor(
    fmt: &str,
    what: &str,
    acc: &gltf::Accessor,
    buffers: &[gltf::buffer::Data],
    quant: bool,
    budget: &mut ViewlessBudget,
) -> crate::Result<()> {
    use gltf::accessor::{DataType as D, Dimensions as M};
    let ok = match what {
        "POSITION" => acc.data_type() == D::F32 && acc.dimensions() == M::Vec3 && !acc.normalized(),
        _ => matches!(acc.data_type(), D::U8 | D::U16 | D::U32) && acc.dimensions() == M::Scalar,
    };
    if !ok {
        let want = if what == "POSITION" { "FLOAT VEC3" } else { "UNSIGNED_BYTE, UNSIGNED_SHORT or UNSIGNED_INT SCALAR" };
        let hint = if quant && what == "POSITION" && acc.data_type() != D::F32 {
            " (KHR_mesh_quantization is not supported: re-export with float positions, e.g. gltfpack -noq)"
        } else {
            ""
        };
        return Err(inv(fmt, format!("{what} accessor {} is {}, expected {want}{hint}", acc.index(), type_name(acc))));
    }
    let comp = acc.data_type().size();
    if let Some(view) = acc.view() {
        check_span(fmt, what, &view, buffers, acc.offset(), acc.count(), acc.size(), comp)?;
    } else if acc.count() > GLTF_MAX_ELEMENTS {
        // spec-valid zero-filled base: nothing on disk bounds the count, so cap it (gltf would reserve count * size)
        return Err(inv(fmt, format!("{what} accessor {} has no bufferView and count {} > limit {GLTF_MAX_ELEMENTS}", acc.index(), acc.count())));
    } else {
        // FYM-T25: zero-filled elements are not in the file; their total is bounded by the file's own size
        let used = budget.used.saturating_add(acc.count());
        if used > budget.limit {
            return Err(inv(
                fmt,
                format!(
                    "{what} accessor {} has no bufferView and count {}: zero-filled elements {used} > limit {} (the larger of {GLTF_VIEWLESS_FLOOR} and the file's byte size)",
                    acc.index(),
                    acc.count(),
                    budget.limit
                ),
            ));
        }
        budget.used = used;
    }
    if let Some(sp) = acc.sparse() {
        let n = sp.count();
        if n == 0 {
            return Err(inv(fmt, format!("{what} accessor has a sparse block with count 0")));
        }
        if n > acc.count() {
            return Err(inv(fmt, format!("{what} accessor sparse count {n} > accessor count {}", acc.count())));
        }
        let (iv, vv) = (sp.indices(), sp.values());
        let isz = iv.index_type().size();
        check_span(fmt, what, &iv.view(), buffers, iv.offset(), n, isz, isz)?;
        check_span(fmt, what, &vv.view(), buffers, vv.offset(), n, acc.size(), comp)?;
        // the reader silently skips unsorted / out-of-range sparse indices: Err instead (spec: strictly increasing, < count)
        let view = iv.view();
        let data = &buffers[view.buffer().index()].0[view.offset()..view.offset() + view.length()];
        let stride = view.stride().unwrap_or(isz);
        let mut prev: Option<u64> = None;
        for k in 0..n {
            let at = iv.offset() + k * stride;
            let v = match isz {
                1 => data[at] as u64,
                2 => u16::from_le_bytes([data[at], data[at + 1]]) as u64,
                _ => u32_le(data, at) as u64,
            };
            if v >= acc.count() as u64 || prev.is_some_and(|p| v <= p) {
                return Err(inv(fmt, format!("{what} accessor sparse index {v} out of order or >= count {}", acc.count())));
            }
            prev = Some(v);
        }
    }
    Ok(())
}

type M4 = [[f64; 4]; 4];

/// True when the upper 3x3 of the (column-major) transform has a negative determinant (a mirror).
fn det3_negative(m: &M4) -> bool {
    let a = |r: usize, c: usize| m[c][r];
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
        + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    det < 0.0
}

fn m4_mul(a: &M4, b: &M4) -> M4 {
    // column-major like glTF: c[col][row]
    let mut c = [[0.0; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            c[col][row] = (0..4).map(|k| a[k][row] * b[col][k]).sum();
        }
    }
    c
}

pub(crate) fn m4_mul_pub(a: &M4, b: &M4) -> M4 {
    m4_mul(a, b)
}

fn m4_apply(m: &M4, p: [f64; 3]) -> [f64; 3] {
    let mut r = [0.0; 3];
    for row in 0..3 {
        r[row] = m[0][row] * p[0] + m[1][row] * p[1] + m[2][row] * p[2] + m[3][row];
    }
    r
}

/// gltf-json 1.4 requires `scene.nodes`, but glTF 2.0 makes it optional (a scene without nodes is empty), and Blender
/// writes such scenes (a second scene with nothing selected). Parse as is; only when that fails, insert `"nodes": []`
/// into every scene that lacks it and parse again. Any other parse error is reported exactly as before.
fn parse_root(json: &[u8], fmt: &str) -> crate::Result<gltf::json::Root> {
    let first = match gltf::json::deserialize::from_slice(json) {
        Ok(root) => return Ok(root),
        Err(e) => e,
    };
    if let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(json) {
        let mut patched = false;
        if let Some(scenes) = v.get_mut("scenes").and_then(|s| s.as_array_mut()) {
            for sc in scenes.iter_mut().filter_map(|sc| sc.as_object_mut()) {
                if !sc.contains_key("nodes") {
                    sc.insert("nodes".into(), serde_json::Value::Array(Vec::new()));
                    patched = true;
                }
            }
        }
        if patched {
            return gltf::json::deserialize::from_value(v).map_err(|e| inv(fmt, format!("invalid JSON: {e}")));
        }
    }
    Err(inv(fmt, format!("invalid JSON: {first}")))
}

/// FYM-IO1: geometry-compression extensions we have no decoder for; a file that REQUIRES one is refused naming it
/// (a file that only USES one keeps its uncompressed fallback buffers and loads).
pub const GLTF_COMPRESSION_EXTENSIONS: &[&str] = &["KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression"];

/// Parse + validate a glTF/GLB file without touching the gltf crate's importer: own GLB split, JSON parse, a pre-check
/// of what gltf-json's validation indexes unchecked, gltf-json validation, own buffer loading (no images). Also returns
/// the input's byte size: the file plus its external (URI) buffers.
type OpenedGltf = (gltf::Document, Vec<gltf::buffer::Data>, usize, Option<Vec<u8>>);

fn open_gltf(path: &Path, fmt: &str, keep_json: bool) -> crate::Result<OpenedGltf> {
    let bytes = std::fs::read(path)?;
    let (json, blob) = if bytes.starts_with(b"glTF") { split_glb(&bytes, fmt)? } else { (&bytes[..], None) };
    let mut root = parse_root(json, fmt)?;
    let json_copy = keep_json.then(|| json.to_vec());
    {
        // FYM-W1v (OQ2): material / texture extensions are carried verbatim as passthrough JSON and never alter
        // geometry, buffers or accessors. Allow them in `extensionsRequired` while still enforcing glTF 2.0 §5.14
        // (`extensionsRequired` subset of `extensionsUsed`) and rejecting unknown or geometry-affecting required
        // extensions (`KHR_draco_mesh_compression`, `KHR_mesh_quantization`, ...). FYM-IO1: also on the default
        // (geometry-only) path, which reads no texture, so a TRELLIS.2 `EXT_texture_webp` GLB (texture `source` only
        // inside the extension) loads; before, gltf-json refused it (`textures[0].source: Missing data`).
        for e in &root.extensions_required {
            if !root.extensions_used.contains(e) {
                return Err(inv(fmt, format!("extensionsRequired lists '{e}', which is not in extensionsUsed")));
            }
        }
        if let Some(e) = root.extensions_required.iter().find(|e| GLTF_COMPRESSION_EXTENSIONS.contains(&e.as_str())) {
            return Err(inv(fmt, format!("compressed: not supported: extensionsRequired lists '{e}' (decompress the file first)")));
        }
        root.extensions_required
            .retain(|e| !crate::attrs::passthrough::PASSTHROUGH_REQUIRED_EXTENSIONS.contains(&e.as_str()));
        for (ii, im) in root.images.iter().enumerate() {
            if im.uri.is_none() && im.buffer_view.is_none() {
                return Err(inv(fmt, format!("images[{ii}] has neither 'uri' nor 'bufferView'")));
            }
            if im.uri.is_some() && im.buffer_view.is_some() {
                return Err(inv(fmt, format!("images[{ii}] defines both 'uri' and 'bufferView'")));
            }
        }
        if !root.textures.is_empty() {
            if let Ok(raw) = serde_json::from_slice::<serde_json::Value>(json) {
                let n_img = root.images.len();
                for (ti, tex) in root.textures.iter_mut().enumerate() {
                    let mut fallback_src: Option<usize> = None;
                    for ext in ["EXT_texture_webp", "KHR_texture_basisu"] {
                        let Some(ext_val) = raw
                            .get("textures")
                            .and_then(|a| a.get(ti))
                            .and_then(|t| t.get("extensions"))
                            .and_then(|e| e.get(ext))
                        else {
                            continue;
                        };
                        let Some(src_val) = ext_val.as_object().and_then(|o| o.get("source")) else {
                            return Err(inv(fmt, format!("textures[{ti}].source (extensions.{ext}.source): Missing data")));
                        };
                        let Some(idx) = src_val.as_u64().and_then(|u| usize::try_from(u).ok()).filter(|&u| u < n_img) else {
                            return Err(inv(
                                fmt,
                                format!("textures[{ti}].source (extensions.{ext}.source): names image {src_val} of {n_img}"),
                            ));
                        };
                        if fallback_src.is_none() {
                            fallback_src = Some(idx);
                        }
                    }
                    if tex.source.value() == u32::MAX as usize {
                        if let Some(s) = fallback_src {
                            tex.source = gltf::json::Index::new(s as u32);
                        }
                    }
                }
            }
        }
    }
    // gltf-json's primitive validation hook indexes `root.accessors[POSITION]` unchecked (panic): check first
    for (mi, mesh) in root.meshes.iter().enumerate() {
        for (pi, prim) in mesh.primitives.iter().enumerate() {
            for (sem, a) in prim.attributes.iter() {
                if a.value() >= root.accessors.len() {
                    let sem = match sem {
                        gltf::json::validation::Checked::Valid(s) => s.to_string(),
                        gltf::json::validation::Checked::Invalid => "?".into(),
                    };
                    return Err(inv(fmt, format!("mesh {mi} primitive {pi} attribute {sem} names accessor {} of {}", a.value(), root.accessors.len())));
                }
            }
            if let Some(mat) = prim.material {
                if mat.value() >= root.materials.len() {
                    return Err(inv(fmt, format!("mesh {mi} primitive {pi} names material {} of {}", mat.value(), root.materials.len())));
                }
            }
        }
    }
    let doc = gltf::Document::from_json(root).map_err(|e| inv(fmt, e))?;
    let base = path.parent().unwrap_or_else(|| Path::new("./"));
    let self_real = std::fs::canonicalize(path).ok();
    let mut blob = blob;
    let mut buffers = Vec::with_capacity(doc.buffers().len());
    let mut input_bytes = bytes.len();
    for b in doc.buffers() {
        let i = b.index();
        let oom = |n: usize| inv(fmt, format!("cannot allocate memory for buffer {i} ({n} bytes)"));
        let mut data = match b.source() {
            gltf::buffer::Source::Bin => {
                let bin = blob.take().ok_or_else(|| inv(fmt, format!("buffer {i} refers to the GLB BIN chunk, which is missing")))?;
                // file-sized copy: fallible (+3 for the padding below, so that never reallocates)
                let mut v = Vec::new();
                v.try_reserve_exact(bin.len() + 3).map_err(|_| oom(bin.len()))?;
                v.extend_from_slice(bin);
                v
            }
            gltf::buffer::Source::Uri(uri) => {
                let d = read_buffer(fmt, i, uri, base, self_real.as_deref(), b.length())?;
                if !uri.starts_with("data:") {
                    input_bytes = input_bytes.saturating_add(d.len());
                }
                d
            }
        };
        if data.len() < b.length() {
            return Err(inv(fmt, format!("buffer {i} holds {} bytes, byteLength says {}", data.len(), b.length())));
        }
        let padded = data.len().next_multiple_of(4);
        data.try_reserve_exact(padded - data.len()).map_err(|_| oom(padded))?;
        data.resize(padded, 0);
        buffers.push(gltf::buffer::Data(data));
    }
    Ok((doc, buffers, input_bytes, json_copy))
}

/// What one mesh adds to the output: (vertices, triangle indices) over its TRIANGLES primitives, after validating
/// every accessor that will be read. POINTS/LINES and empty primitives add nothing; strips/fans are an Err.
fn mesh_contribution(
    fmt: &str,
    mesh: &gltf::Mesh,
    buffers: &[gltf::buffer::Data],
    quant: bool,
    budget: &mut ViewlessBudget,
    attrs: bool,
) -> crate::Result<(usize, usize)> {
    use gltf::mesh::Mode;
    let (mut nv, mut ni) = (0usize, 0usize);
    for prim in mesh.primitives() {
        match prim.mode() {
            Mode::Triangles => {}
            // not surfaces: skipped (documented); a file of only these has no faces
            Mode::Points | Mode::Lines | Mode::LineLoop | Mode::LineStrip => continue,
            m @ (Mode::TriangleStrip | Mode::TriangleFan) => {
                let name = if m == Mode::TriangleStrip { "TRIANGLE_STRIP" } else { "TRIANGLE_FAN" };
                return Err(inv(fmt, format!("mesh {} primitive {} has mode {name}; only TRIANGLES (4) is supported", mesh.index(), prim.index())));
            }
        }
        // gltf 1.4's accessor reader underflows (`count - 1`) on a zero-count accessor: skip empty primitives
        let Some(pos) = prim.get(&gltf::Semantic::Positions) else { continue };
        if pos.count() == 0 || prim.indices().is_some_and(|a| a.count() == 0) {
            continue;
        }
        check_accessor(fmt, "POSITION", &pos, buffers, quant, budget)?;
        if let Some(a) = prim.indices() {
            check_accessor(fmt, "index", &a, buffers, quant, budget)?;
        }
        if attrs {
            crate::attrs::gltf::check_prim_attrs(fmt, &prim, buffers, pos.count(), budget)?;
        }
        // saturating: an absurd sum (many primitives naming one huge accessor) then fails the vertex cap
        nv = nv.saturating_add(pos.count());
        ni = ni.saturating_add(prim.indices().map_or(pos.count(), |a| a.count()));
    }
    Ok((nv, ni))
}

/// Load every triangle primitive of the default scene (or all scenes) with node transforms applied.
/// Nothing reaches the gltf crate's accessor reader before it is validated (see docs/API.md, "glTF input contract").
pub fn load_gltf(path: &Path) -> crate::Result<TriMesh> {
    load_gltf_with(path, GltfLimits::default())
}

/// [`load_gltf`] with explicit caps (see [`GltfLimits`]).
pub fn load_gltf_with(path: &Path, lim: GltfLimits) -> crate::Result<TriMesh> {
    load_gltf_collect(path, lim, false).map(|(m, _)| m)
}

/// [`load_gltf_with`] that, with `attrs`, also validates and reads TEXCOORD_0 / NORMAL / COLOR_0 / materials (FYM-A1);
/// with `false` it is exactly the legacy loader (attribute accessors stay unvalidated and unread).
pub(crate) fn load_gltf_collect(
    path: &Path,
    lim: GltfLimits,
    attrs: bool,
) -> crate::Result<(TriMesh, Option<crate::attrs::WedgeAttrs>)> {
    use gltf::mesh::Mode;
    let fmt = path.extension().and_then(|e| e.to_str()).unwrap_or("gltf").to_ascii_lowercase();
    let fmt = if fmt == "glb" { "glb" } else { "gltf" };
    let (doc, buffers, input_bytes, json) = open_gltf(path, fmt, attrs)?;
    let mut budget = ViewlessBudget { used: 0, limit: input_bytes.max(GLTF_VIEWLESS_FLOOR) };
    let quant = doc.extensions_used().any(|e| e == "KHR_mesh_quantization");

    // Scene graph: glTF nodes form a forest (each node has at most one parent, scene roots have none and are listed
    // once per scene), so the walk is finite and acyclic; checked here, then walked with an explicit stack (no
    // recursion: a 1e6-deep chain is fine).
    let mut parent: Vec<Option<usize>> = vec![None; doc.nodes().len()];
    let mut any_child = false;
    for node in doc.nodes() {
        for c in node.children() {
            any_child = true;
            if let Some(p) = parent[c.index()].replace(node.index()) {
                return Err(inv(fmt, format!("node {} is a child of both node {p} and node {} (node graph must be a tree)", c.index(), node.index())));
            }
        }
    }
    let scenes: Vec<gltf::Scene> = match doc.default_scene() {
        Some(s) => vec![s],
        None => doc.scenes().collect(),
    };
    let ident: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    // Only meshes that add vertices are kept as instances; the output size is summed and capped during the walk, so
    // a scene that instances a mesh millions of times stops at the cap (or the visit cap) instead of growing a list.
    let mut instances: Vec<(gltf::Mesh, M4, Option<usize>)> = Vec::new();
    let mut scene_roots: Vec<usize> = Vec::new();
    let mut root_listed = vec![false; if attrs { doc.nodes().len() } else { 0 }];
    let mut contribution: Vec<Option<(usize, usize)>> = vec![None; doc.meshes().len()];
    let mut totals = Totals::default();
    let mut skipped = 0usize;
    let mut visits = 0usize;
    let mut root_seen = vec![usize::MAX; doc.nodes().len()];
    for s in &scenes {
        for root in s.nodes() {
            if let Some(p) = parent[root.index()] {
                return Err(inv(fmt, format!("scene {} lists node {} as a root, but it is a child of node {p} (cycle or invalid scene)", s.index(), root.index())));
            }
            // glTF 2.0: scene.nodes items are unique; a repeated root would walk (and load) its subtree again
            if std::mem::replace(&mut root_seen[root.index()], s.index()) == s.index() {
                return Err(inv(fmt, format!("scene {} lists node {} more than once (scene roots must be unique)", s.index(), root.index())));
            }
            // FYM-SK1: roots of the loaded scene(s), once each (attribute path only; O(1) per root)
            if attrs && !std::mem::replace(&mut root_listed[root.index()], true) {
                scene_roots.push(root.index());
            }
            // pre-order DFS, children in order (same order as the former recursive walk)
            let mut stack = vec![(root, ident)];
            while let Some((node, parent_m)) = stack.pop() {
                visits += 1;
                if visits > lim.max_node_visits {
                    return Err(inv(fmt, format!("scene graph walk exceeds {} node visits", lim.max_node_visits)));
                }
                let local = node.transform().matrix().map(|c| c.map(|v| v as f64));
                let world = m4_mul(&parent_m, &local);
                if let Some(mesh) = node.mesh() {
                    // FYM-FIX329: POINTS / LINES primitives are not surfaces: skipped, and said
                    skipped += mesh.primitives().filter(|p| matches!(p.mode(), Mode::Points | Mode::Lines | Mode::LineLoop | Mode::LineStrip)).count();
                    let (nv, ni) = match contribution[mesh.index()] {
                        Some(c) => c,
                        None => {
                            let c = mesh_contribution(fmt, &mesh, &buffers, quant, &mut budget, attrs)?;
                            contribution[mesh.index()] = Some(c);
                            c
                        }
                    };
                    if nv > 0 {
                        totals.add(nv, ni, &lim).map_err(|e| inv(fmt, e))?;
                        instances
                            .try_reserve(1)
                            .map_err(|_| inv(fmt, format!("cannot allocate memory for {} mesh instances", instances.len() + 1)))?;
                        instances.push((mesh, world, node.skin().map(|s| s.index())));
                    }
                }
                let kids: Vec<gltf::Node> = node.children().collect();
                stack.extend(kids.into_iter().rev().map(|c| (c, world)));
            }
        }
    }
    if any_child {
        // glTF 2.0 §3.3: every node subgraph (including skeleton joint subgraphs not listed directly in `scene.nodes`)
        // must be acyclic (a disjoint union of strict trees).
        let mut cyc = vec![0u8; doc.nodes().len()];
        for start in 0..doc.nodes().len() {
            let mut cur = Some(start);
            while let Some(u) = cur {
                if cyc[u] == 2 {
                    break;
                }
                if cyc[u] == 1 {
                    return Err(inv(fmt, format!("node {u} is part of a cycle in the node hierarchy (node graph must be a tree)")));
                }
                cyc[u] = 1;
                cur = parent[u];
            }
            let mut cur = Some(start);
            while let Some(u) = cur {
                if cyc[u] == 2 {
                    break;
                }
                cyc[u] = 2;
                cur = parent[u];
            }
        }
    }
    if skipped > 0 {
        load_note(path, format_args!("skipped {skipped} POINTS / LINES primitive(s): they are not surfaces"));
    }
    let (n_verts, n_idx) = (totals.verts, totals.idx);

    let mut m = TriMesh::default();
    let oom = |what: &str, n: usize| inv(fmt, format!("cannot allocate memory for {n} {what}"));
    m.positions.try_reserve_exact(n_verts).map_err(|_| oom("vertices", n_verts))?;
    m.triangles.try_reserve_exact(n_idx / 3).map_err(|_| oom("triangles", n_idx / 3))?;
    let mut col = attrs.then(crate::attrs::gltf::GltfCollector::default);
    for (mesh, world, skin) in &instances {
        if let (Some(c), Some(si)) = (col.as_mut(), *skin) {
            c.note_skin_instance(mesh.index(), si);
        }
        for prim in mesh.primitives() {
            if prim.mode() != Mode::Triangles {
                continue;
            }
            if prim.get(&gltf::Semantic::Positions).is_none_or(|a| a.count() == 0)
                || prim.indices().is_some_and(|a| a.count() == 0)
            {
                continue;
            }
            let reader = prim.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
            // unreachable after check_accessor; kept as an Err (never a silent skip)
            let Some(pos) = reader.read_positions() else {
                return Err(inv(fmt, "POSITION accessor reads outside its buffer"));
            };
            let off = m.positions.len() as u32;
            let tri0 = m.triangles.len();
            m.positions.extend(pos.map(|p| m4_apply(world, [p[0] as f64, p[1] as f64, p[2] as f64])));
            let n = m.positions.len() as u32 - off;
            match reader.read_indices() {
                None if prim.indices().is_some() => return Err(inv(fmt, "index accessor reads outside its buffer")),
                Some(idx) => {
                    // lenient on a trailing partial triangle (dropped) but every index, including those, is range-checked
                    let mut t = [0u32; 3];
                    for (k, i) in idx.into_u32().enumerate() {
                        check_indices(fmt, std::iter::once(i), n)?;
                        t[k % 3] = i;
                        if k % 3 == 2 {
                            m.triangles.push([t[0] + off, t[1] + off, t[2] + off]);
                        }
                    }
                }
                None => m.triangles.extend((0..n / 3).map(|i| [off + 3 * i, off + 3 * i + 1, off + 3 * i + 2])),
            }
            // glTF 2.0 §3.7.4 / FYM-A4 (GLM-R9, mirrored node): a negative-determinant world transform bakes a mirrored
            // position set, which reverses triangle winding; reverse it back for both default and attribute loaders
            // (corners follow: attribute tables are gathered through these triangles).
            if det3_negative(world) {
                for t in &mut m.triangles[tri0..] {
                    t.swap(1, 2);
                }
            }
            if let Some(c) = col.as_mut() {
                c.add_prim(fmt, &prim, &buffers, world, off, &m.triangles[tri0..], skin.map(|i| (i, doc.skins().nth(i).map_or(0, |s| s.joints().count()))))?;
            }
        }
    }
    let samples = crate::attrs::passthrough::uv_set_sampler(json.as_deref());
    let fin = col.map(|c| c.finish(m.n_faces(), &samples)).transpose()?;
    let w = match fin {
        None => None,
        Some((mut w, src_of, skin_pick)) => {
            // FYM-W1 / FYM-I10: validate the material / image URI side first under `--attributes` (even when no
            // primitive names a material, e.g. an untextured skinned glTF carrying top-level `images`), so node / skin
            // loading never bypasses `resolve_inside` URI checks; notes keep SK1v order (`skin`, then `gltf_source`).
            let mat_side = if let Some(json) = json.as_deref() {
                let base = path.parent().unwrap_or_else(|| Path::new("./"));
                let mut mat_notes = Vec::new();
                let g = crate::attrs::passthrough::gltf_source(fmt, json, &buffers, base, src_of, &mut mat_notes)?;
                (!w.material.is_empty()).then_some((g, mat_notes))
            } else {
                None
            };
            // FYM-SK1: the skin side (one skin, one world matrix for all its instances: see attrs::skin)
            if let (Some((skin_idx, world, sets)), Some(json)) = (skin_pick, json.as_deref()) {
                let mut notes = Vec::new();
                match crate::attrs::skin::build_source(&doc, &buffers, json, skin_idx, &world, scene_roots.clone(), sets, &mut notes) {
                    Ok(src) => w.skin_src = Some(std::sync::Arc::new(src)),
                    Err(e) => return Err(inv(fmt, format!("skin: {e}"))),
                }
                w.notes.extend(notes);
            } else {
                w.skin.clear();
            }
            if let Some((g, mat_notes)) = mat_side {
                w.notes.extend(mat_notes);
                w.gltf_src = Some(std::sync::Arc::new(g));
            }
            Some(w)
        }
    };
    Ok((m, w))
}

static ATOMIC_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn resolve_symlink_target(path: &Path) -> std::io::Result<std::path::PathBuf> {
    let mut cur = path.to_path_buf();
    for _ in 0..40 {
        let Ok(md) = std::fs::symlink_metadata(&cur) else {
            return Ok(cur);
        };
        if !md.file_type().is_symlink() {
            return Ok(cur);
        }
        let target = std::fs::read_link(&cur)?;
        let parent = cur
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        cur = parent.join(target);
    }
    // Symlink loop: let File::create surface the OS ELOOP error.
    let _ = std::fs::File::open(path)?;
    Ok(cur)
}

/// Atomically write `path` via a sibling temp file + `rename`, guarded by [`crate::progress::guard_temp`].
///
/// - Pre-existing destination files are never truncated in place: if the run fails or is cancelled during the write,
///   the temp file is removed and the pre-existing file stays byte-identical.
/// - Newly created files are registered with [`crate::progress::register_output`] right before `rename`, so a later
///   cancel in a multi-file command removes them.
/// - `/dev/null` is written directly; symlinks (when called by library users that do not call [`refuse_symlink_output`])
///   are followed to their target file so the symlink itself is preserved.
pub fn atomic_write<F>(path: &Path, write_fn: F) -> std::io::Result<()>
where
    F: FnOnce(&mut std::fs::File) -> std::io::Result<()>,
{
    let dest = resolve_symlink_target(path)?;
    let existing_meta = std::fs::symlink_metadata(&dest).ok();
    if let Some(ref md) = existing_meta {
        if is_dev_null(md) {
            let mut f = std::fs::OpenOptions::new().write(true).open(&dest)?;
            write_fn(&mut f)?;
            return f.flush();
        }
        // Probe write permission without truncating so a read-only existing file fails cleanly and stays untouched.
        let _probe = std::fs::OpenOptions::new().write(true).open(&dest)?;
    }
    let parent = dest
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base = dest.file_name().and_then(|n| n.to_str()).unwrap_or("out");
    let pid = std::process::id();
    let (mut tmp_file, tmp_path) = loop {
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cand = parent.join(format!(".fymesher-tmp-{base}-{pid}-{seq}"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => break (f, cand),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let temp_guard = crate::progress::guard_temp(tmp_path.clone());
    if let Some(ref md) = existing_meta {
        let _ = tmp_file.set_permissions(md.permissions());
    }
    let res = write_fn(&mut tmp_file).and_then(|()| tmp_file.flush());
    drop(tmp_file);
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    #[cfg(debug_assertions)]
    if let Ok(ms) = std::env::var("FYMESHER_DEBUG_TEST_PAUSE_BEFORE_RENAME_MS") {
        if let Ok(n) = ms.parse::<u64>() {
            std::thread::sleep(std::time::Duration::from_millis(n));
        }
    }
    crate::progress::checkpoint();
    if existing_meta.is_none() {
        crate::progress::register_output(dest.clone());
    }
    if let Err(e) = std::fs::rename(&tmp_path, &dest) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    drop(temp_guard);
    Ok(())
}

/// Convenience wrapper around [`atomic_write`] for a complete byte slice.
pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> std::io::Result<()> {
    atomic_write(path, |f| f.write_all(data))
}

/// Writers refuse a mesh whose triangles address a vertex that does not exist (before any file is touched).
fn check_mesh_indices(fmt: &str, m: &TriMesh) -> crate::Result<()> {
    let nv = u32::try_from(m.positions.len()).unwrap_or(u32::MAX);
    check_indices(fmt, m.triangles.iter().flat_map(|t| t.iter().copied()), nv)
}

pub fn save_obj(path: &Path, m: &TriMesh) -> crate::Result<()> {
    check_output_file("output file", path)?;
    check_mesh_indices("obj", m)?;
    atomic_write(path, |f| {
        let mut w = std::io::BufWriter::new(f);
        writeln!(w, "# fymesher {} v={} f={}", env!("CARGO_PKG_VERSION"), m.n_verts(), m.n_faces())?;
        for p in &m.positions {
            writeln!(w, "v {} {} {}", p[0], p[1], p[2])?;
        }
        for t in &m.triangles {
            writeln!(w, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
        }
        w.flush()
    })?;
    Ok(())
}

/// GLB lengths are u32 (the container is capped at 4 GiB - 1): a larger mesh is an Err, never a silently truncated header.
fn glb_total_u32(total: usize) -> crate::Result<u32> {
    u32::try_from(total).map_err(|_| {
        crate::Error::Invalid(format!("glb: output of {total} bytes exceeds the 4 GiB GLB container limit; write .obj instead"))
    })
}

/// Write a binary glTF 2.0 (one mesh, one primitive: POSITION as f32 VEC3 + u32 indices; no normals, UVs or
/// materials: those stay with the HIGH for the bake). Positions are written in the input's own frame.
pub fn save_glb(path: &Path, m: &TriMesh) -> crate::Result<()> {
    check_output_file("output file", path)?;
    check_mesh_indices("glb", m)?;
    let nv = m.n_verts();
    let nf = m.n_faces();
    let mut bin: Vec<u8> = Vec::with_capacity(nv * 12 + nf * 12);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &m.positions {
        for k in 0..3 {
            let x = p[k] as f32;
            lo[k] = lo[k].min(x);
            hi[k] = hi[k].max(x);
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    let pos_len = bin.len();
    for t in &m.triangles {
        for &v in t {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let idx_len = bin.len() - pos_len;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    if nv == 0 {
        lo = [0.0; 3];
        hi = [0.0; 3];
    }
    let json = serde_json::json!({
        "asset": {"version": "2.0", "generator": format!("fymesher {}", env!("CARGO_PKG_VERSION"))},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "fymesher"}],
        "meshes": [{"name": "fymesher", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_len, "target": 34962},
            {"buffer": 0, "byteOffset": pos_len, "byteLength": idx_len, "target": 34963}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3", "min": lo, "max": hi},
            {"bufferView": 1, "componentType": 5125, "count": nf * 3, "type": "SCALAR"}
        ]
    });
    let mut js = serde_json::to_vec(&json)?;
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let total = glb_total_u32(12 + 8 + js.len() + 8 + bin.len())?;
    atomic_write(path, |f| {
        let mut w = std::io::BufWriter::new(f);
        w.write_all(b"glTF")?;
        w.write_all(&2u32.to_le_bytes())?;
        w.write_all(&total.to_le_bytes())?;
        w.write_all(&(js.len() as u32).to_le_bytes())?;
        w.write_all(b"JSON")?;
        w.write_all(&js)?;
        w.write_all(&(bin.len() as u32).to_le_bytes())?;
        w.write_all(b"BIN\0")?;
        w.write_all(&bin)?;
        w.flush()
    })?;
    Ok(())
}

/// Verify via `std::fs::metadata` (following symlinks without opening the file) that `path` exists and resolves to a
/// regular file — never a directory, FIFO, device node, or socket — so opening it cannot block.
pub fn check_regular_file(what: &str, path: &Path) -> crate::Result<std::fs::Metadata> {
    if path.is_dir() {
        return Err(crate::Error::Invalid(format!("{what} '{}' is a directory, expected a file", path.display())));
    }
    match std::fs::metadata(path) {
        Ok(md) if md.is_file() => Ok(md),
        Ok(_) => Err(crate::Error::Invalid(format!("{what} '{}' is not a regular file", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Err(crate::Error::Invalid(format!("{what} '{}' not found", path.display())))
        }
        Err(e) => Err(crate::Error::Invalid(format!("cannot read {what} '{}': {e}", path.display()))),
    }
}

/// True when `md` refers to `/dev/null` (Unix) — a character device discard sink that never blocks on write and is
/// accepted for `--report /dev/null`, `--dump /dev/null`, `--scores /dev/null`, and library `save_obj`/`save_glb` calls.
#[cfg(unix)]
fn is_dev_null(md: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    static DEV_NULL: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let target = *DEV_NULL.get_or_init(|| std::fs::metadata("/dev/null").ok().map(|m| (m.dev(), m.ino())));
    target == Some((md.dev(), md.ino()))
}

#[cfg(not(unix))]
fn is_dev_null(_md: &std::fs::Metadata) -> bool {
    false
}

/// FYM-T38 / FYM-T38v (audit D6 P3-3, lead decision a): an output path that is a symlink (existing target OR dangling)
/// is refused, so `-o link` never follows a symlink or creates/replaces its target (matching `run` and the attribute
/// writers). Same wording as `run`'s `refusing to follow symlink inside output directory`, without the directory part.
pub fn refuse_symlink_output(path: &Path) -> crate::Result<()> {
    if std::fs::symlink_metadata(path).is_ok_and(|md| md.file_type().is_symlink()) {
        return Err(crate::Error::Invalid(format!("cannot write '{}': refusing to follow symlink", path.display())));
    }
    Ok(())
}

/// Output-side twin of `check_regular_file`: an EXISTING path that is not a regular file (FIFO, socket, device, directory)
/// is refused before it is opened for writing (a reader-less FIFO would block forever). A path that does not exist, or
/// `/dev/null` on Unix, is fine.
pub fn check_output_file(what: &str, path: &Path) -> crate::Result<()> {
    if path.is_dir() {
        return Err(crate::Error::Invalid(format!("{what} '{}' is a directory, expected a file", path.display())));
    }
    match std::fs::metadata(path) {
        Ok(md) if !md.is_file() && !is_dev_null(&md) => {
            Err(crate::Error::Invalid(format!("{what} '{}' is not a regular file", path.display())))
        }
        _ => Ok(()),
    }
}

/// FYM-L1b-2 (ROUTER_v02 1.2, M5): a mesh file through the registry's loader for its extension, with the checks
/// the CLI's `load_raw` did (moved verbatim, same order, same messages): the file exists and is a regular file (not a
/// directory, FIFO, device or socket), the extension has a loader (`reg.loader_for`: `unsupported input extension .x
/// for '<path>' (use .obj, .glb or .gltf)`), the loader's error as `cannot read '<path>': <e>`, then [`validate`]'s
/// checks naming `'<path>'`. Every error is `Error::Invalid`. No weld: that is `drivers::load::weld` (`Weld`).
pub fn load_checked(path: &Path, reg: &crate::registry::Registry) -> crate::Result<TriMesh> {
    let inv = crate::Error::Invalid;
    check_regular_file("input file", path)?;
    match std::fs::File::open(path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(inv(format!("input file '{}' not found", path.display())));
        }
        Err(e) => return Err(inv(format!("cannot read input file '{}': {e}", path.display()))),
    }
    let loader = reg.loader_for(path)?;
    let m = loader.load(path).map_err(|e| inv(format!("cannot read '{}': {e}", path.display())))?;
    check(&m, &format!("'{}'", path.display()))?;
    Ok(m)
}

/// FYM-L1b-2: the mesh checks of [`load_checked`] without file IO (for meshes from loaders called inside modules,
/// e.g. external tools): has faces, finite coordinates, coordinates within the f32 range, no face index beyond the
/// vertices, non-zero total area; in that order (the area is only computed once every index is in range).
/// `Err(Invalid)` naming "the mesh", e.g. `the mesh has 2 vertices with NaN/inf coordinates; fix or remove them first`.
pub fn validate(m: &TriMesh) -> crate::Result<()> {
    check(m, "the mesh")
}

/// The checks of the CLI's `load_raw` (crates/fymesher-cli/src/main.rs before FYM-L1b-2), `who` = `'<path>'` or
/// "the mesh".
fn check(m: &TriMesh, who: &str) -> crate::Result<()> {
    let inv = crate::Error::Invalid;
    if m.n_faces() == 0 {
        return Err(inv(format!("{who} has no faces (empty file or no triangle geometry)")));
    }
    check_coords(&m.positions, who)?;
    let oob = m.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= m.positions.len()));
    if oob {
        return Err(inv(format!("{who} has faces referencing missing vertices")));
    }
    if m.area() <= 0.0 {
        return Err(inv(format!("{who} is degenerate: all {} faces have zero area", m.n_faces())));
    }
    Ok(())
}

/// The coordinate checks of [`check`], shared with `drivers::load::load_poly` (FYM-FIX342): finite and within the f32 range.
pub(crate) fn check_coords(positions: &[[f64; 3]], who: &str) -> crate::Result<()> {
    let inv = crate::Error::Invalid;
    let bad = positions.iter().filter(|q| q.iter().any(|x| !x.is_finite())).count();
    if bad > 0 {
        return Err(inv(format!("{who} has {bad} vertices with NaN/inf coordinates; fix or remove them first")));
    }
    // beyond f32 (what glTF and Blender store): areas and distances would overflow to inf; no real scene gets there
    let huge = positions.iter().filter(|q| q.iter().any(|x| x.abs() > f32::MAX as f64)).count();
    if huge > 0 {
        return Err(inv(format!("{who} has {huge} vertices with coordinates beyond the f32 range (|x| > 3.4e38); rescale the mesh")));
    }
    Ok(())
}

pub fn save(path: &Path, m: &TriMesh) -> crate::Result<()> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "obj" => save_obj(path, m),
        "glb" => save_glb(path, m),
        _ => Err(crate::Error::Format(format!("{ext} (writers: .obj, .glb)"))),
    }
}

#[cfg(test)]
mod tests {
    /// FYM-T40: the range check is exact: idx == n_verts is out of range, idx == n_verts - 1 is the last vertex.
    #[test]
    fn check_indices_bound_is_exact() {
        assert!(super::check_indices("t", [0u32, 1, 2].into_iter(), 3).is_ok());
        assert!(super::check_indices("t", [2u32, 2, 0].into_iter(), 3).is_ok());
        let e = super::check_indices("t", [0u32, 1, 3].into_iter(), 3).unwrap_err().to_string();
        assert!(e.contains("triangle index 3 >= vertex count 3"), "{e}");
        assert!(super::check_indices("t", [4u32].into_iter(), 3).is_err());
        assert!(super::check_indices("t", [0u32].into_iter(), 0).is_err());
        assert!(super::check_indices("t", std::iter::empty(), 0).is_ok());
    }

    use super::*;

    /// Writers reject any out-of-range triangle slot (incl. u32::MAX) and leave absent/existing output untouched.
    #[test]
    fn writers_reject_out_of_range_indices() {
        let d = std::env::temp_dir().join(format!("fym_burn1_w_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let pos = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for bad in [3u32, 99, u32::MAX] {
            for slot in 0..3 {
                let mut t = [0u32, 1, 2];
                t[slot] = bad;
                let m = TriMesh::new(pos.clone(), vec![t]);
                for (name, is_obj) in [("a.obj", true), ("a.glb", false)] {
                    let p = d.join(format!("{slot}_{bad}_{name}"));
                    let r = if is_obj { save_obj(&p, &m) } else { save_glb(&p, &m) };
                    assert!(r.is_err(), "{name} slot {slot} idx {bad} must be Err");
                    assert!(!p.exists(), "absent output must stay absent");
                    std::fs::write(&p, b"keep").unwrap();
                    let r = if is_obj { save_obj(&p, &m) } else { save_glb(&p, &m) };
                    assert!(r.is_err());
                    assert_eq!(std::fs::read(&p).unwrap(), b"keep", "existing output must be preserved");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// FYM-POLISH20-io: a GLB whose total length does not fit the u32 header field is refused, not truncated.
    #[test]
    fn glb_total_length_must_fit_u32() {
        assert_eq!(glb_total_u32(u32::MAX as usize).unwrap(), u32::MAX);
        assert_eq!(glb_total_u32(0).unwrap(), 0);
        #[cfg(target_pointer_width = "64")]
        {
            let e = glb_total_u32(u32::MAX as usize + 1).unwrap_err().to_string();
            assert!(e.contains("4 GiB"), "{e}");
        }
    }

    /// FYM-T18t MUST-2: the count path alone (no allocation). The 2^28 total-index cap of T18s is gone: a scene of
    /// 92 M instanced triangles (276 M indices, which main loads) passes the count, and so do indices far beyond 2^32;
    /// only the vertex total is capped (at 2^31, inclusive). The 92 M-triangle load itself (9.6 GB) is not run here.
    #[test]
    fn totals_cap_vertices_only() {
        let lim = GltfLimits::default();
        let mut t = Totals::default();
        for _ in 0..35 {
            t.add(1_310_722, 3 * 2_621_440, &lim).unwrap();
        }
        assert_eq!(t.idx, 3 * 91_750_400);
        assert!(t.idx > 1 << 28);
        t.add(3, 1 << 40, &lim).unwrap();
        let mut t = Totals::default();
        t.add(GLTF_MAX_VERTICES - 1, 3, &lim).unwrap();
        t.add(1, 3, &lim).unwrap();
        assert_eq!(t.verts, 1 << 31);
        let e = t.add(1, 3, &lim).unwrap_err();
        assert!(e.contains("more than 2147483648 vertices"), "{e}");
        assert_eq!(t.verts, 1 << 31, "a failed add changes nothing");
        assert!(Totals::default().add(usize::MAX, 0, &GltfLimits { max_vertices: usize::MAX, max_node_visits: 1 }).is_ok());
        let mut t = Totals { verts: 1, idx: 0 };
        assert!(t.add(usize::MAX, 0, &GltfLimits { max_vertices: usize::MAX, max_node_visits: 1 }).is_err(), "overflow");
    }

    #[test]
    fn obj_polygon_stats_fallbacks_and_4096_cap() {
        let d = std::env::temp_dir().join(format!("fym_io_poly_stats_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();

        // 1. Degenerate all-collinear 5-gon -> fallback to fan, counted.
        let p_col = d.join("collinear.obj");
        std::fs::write(&p_col, "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 3 0 0\nv 4 0 0\nf 1 2 3 4 5\n").unwrap();
        let (m_col, st_col) = load_obj_impl(&p_col).unwrap();
        assert_eq!(m_col.triangles, vec![[0, 1, 2], [0, 2, 3], [0, 3, 4]]);
        assert_eq!(st_col, ObjTriangulateStats { ear_clipped: 0, fallbacks: 1 });

        // 2. Self-intersecting asymmetric bowtie quad + pentagram (all turns positive, winding 2) -> fallback, counted.
        let p_bow = d.join("bowtie.obj");
        std::fs::write(&p_bow, "v 0 0 0\nv 2 2 0\nv 2 0 0\nv 0 1 0\nf 1 2 3 4\n").unwrap();
        let (m_bow, st_bow) = load_obj_impl(&p_bow).unwrap();
        assert_eq!(m_bow.triangles, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(st_bow, ObjTriangulateStats { ear_clipped: 0, fallbacks: 1 });

        let p_star5 = d.join("pentagram.obj");
        let mut s5 = String::new();
        for k in [0usize, 2, 4, 1, 3] {
            let a = (k as f64) * std::f64::consts::TAU / 5.0;
            s5.push_str(&format!("v {} {} 0\n", a.cos(), a.sin()));
        }
        s5.push_str("f 1 2 3 4 5\n");
        std::fs::write(&p_star5, s5).unwrap();
        let (m_s5, st_s5) = load_obj_impl(&p_star5).unwrap();
        assert_eq!(m_s5.triangles, vec![[0, 1, 2], [0, 2, 3], [0, 3, 4]]);
        assert_eq!(st_s5, ObjTriangulateStats { ear_clipped: 0, fallbacks: 1 });

        // 3. NaN vertex in a quad -> does not panic, falls back to fan (later refused by io::check).
        let p_nan = d.join("nan_quad.obj");
        std::fs::write(&p_nan, "v 0 0 0\nv nan 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n").unwrap();
        let (m_nan, st_nan) = load_obj_impl(&p_nan).unwrap();
        assert_eq!(m_nan.triangles, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(st_nan, ObjTriangulateStats { ear_clipped: 0, fallbacks: 1 });

        // 4. Empty face line (`f`) -> InvalidPolygon error (matches tobj triangulate: true).
        let p_empty = d.join("empty_face.obj");
        std::fs::write(&p_empty, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf\n").unwrap();
        assert!(matches!(load_obj(&p_empty), Err(crate::Error::Obj(tobj::LoadError::InvalidPolygon))));

        // 5. Concave 4096-gon (at cap) ear-clips cleanly; concave 4097-gon (> cap) fans in O(n) with fallback count.
        let make_star = |n: usize| {
            let mut s = String::new();
            for i in 0..n {
                let a = (i as f64) * std::f64::consts::TAU / (n as f64);
                let r = if i.is_multiple_of(2) { 2.0 } else { 1.0 };
                s.push_str(&format!("v {} {} 0\n", r * a.cos(), r * a.sin()));
            }
            s.push('f');
            for i in 1..=n {
                s.push_str(&format!(" {i}"));
            }
            s.push('\n');
            s
        };
        let p_4096 = d.join("star4096.obj");
        std::fs::write(&p_4096, make_star(OBJ_EAR_CLIP_MAX_VERTS)).unwrap();
        let (m_4096, st_4096) = load_obj_impl(&p_4096).unwrap();
        assert_eq!(m_4096.n_faces(), OBJ_EAR_CLIP_MAX_VERTS - 2);
        assert_eq!(st_4096, ObjTriangulateStats { ear_clipped: 1, fallbacks: 0 });
        // Exact area of regular star with alternating radii R=2, r=1, 2k vertices = k * R * r * sin(pi / k)
        let k = (OBJ_EAR_CLIP_MAX_VERTS / 2) as f64;
        let want_area = k * 2.0 * (std::f64::consts::PI / k).sin();
        assert!((m_4096.area() - want_area).abs() / want_area < 1e-9, "4096-star area mismatch: {} vs {want_area}", m_4096.area());

        let n_over = OBJ_EAR_CLIP_MAX_VERTS + 1;
        let p_over = d.join("star4097.obj");
        std::fs::write(&p_over, make_star(n_over)).unwrap();
        let (m_over, st_over) = load_obj_impl(&p_over).unwrap();
        assert_eq!(m_over.n_faces(), n_over - 2);
        assert_eq!(st_over, ObjTriangulateStats { ear_clipped: 0, fallbacks: 1 });
        assert_eq!(m_over.triangles[0], [0, 1, 2]);
        assert_eq!(m_over.triangles[n_over - 3], [0, (n_over - 2) as u32, (n_over - 1) as u32]);

        // 6. Convex quad & L-hex stats check.
        let p_mix = d.join("mix.obj");
        std::fs::write(
            &p_mix,
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n\
             v 2 1 1\nv 1 1 1\nv 1 2 1\nv 0 2 1\nv 0 0 1\nv 2 0 1\nf 5 6 7 8 9 10\n",
        )
        .unwrap();
        let (m_mix, st_mix) = load_obj_impl(&p_mix).unwrap();
        assert_eq!(m_mix.n_faces(), 2 + 4);
        assert_eq!(st_mix, ObjTriangulateStats { ear_clipped: 1, fallbacks: 0 });

        let _ = std::fs::remove_dir_all(&d);
    }

    fn signed_volume(m: &TriMesh) -> f64 {
        m.triangles
            .iter()
            .map(|&[i, j, k]| {
                let (a, b, c) = (m.positions[i as usize], m.positions[j as usize], m.positions[k as usize]);
                dot3(a, cross3(b, c)) / 6.0
            })
            .sum()
    }

    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3u64);
        }
        h
    }

    fn write_glb_with_nodes(path: &Path, m: &TriMesh, nodes: serde_json::Value, roots: serde_json::Value) {
        let raw = path.with_extension("base.glb");
        save_glb(&raw, m).unwrap();
        let bytes = std::fs::read(&raw).unwrap();
        let _ = std::fs::remove_file(&raw);
        let jlen = u32_le(&bytes, 12) as usize;
        let mut json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + jlen]).unwrap();
        json["nodes"] = nodes;
        json["scenes"][0]["nodes"] = roots;
        let mut js = serde_json::to_vec(&json).unwrap();
        while !js.len().is_multiple_of(4) {
            js.push(b' ');
        }
        let bin = &bytes[20 + jlen + 8..];
        let mut out = Vec::with_capacity(12 + 8 + js.len() + 8 + bin.len());
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((12 + 8 + js.len() + 8 + bin.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&js);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(bin);
        std::fs::write(path, out).unwrap();
    }

    fn write_non_indexed_tet_glb(path: &Path, scale: [f32; 3]) {
        // Closed regular-ish tetrahedron with outward winding (signed volume = 1/6 before scale).
        let v = [
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let mut bin = Vec::with_capacity(12 * 12);
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for f in faces {
            for vi in f {
                let p = v[vi];
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                    bin.extend_from_slice(&p[k].to_le_bytes());
                }
            }
        }
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "scale": scale}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": bin.len(), "target": 34962}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 12, "type": "VEC3", "min": lo, "max": hi}]
        });
        let mut js = serde_json::to_vec(&json).unwrap();
        while !js.len().is_multiple_of(4) {
            js.push(b' ');
        }
        let mut out = Vec::with_capacity(12 + 8 + js.len() + 8 + bin.len());
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((12 + 8 + js.len() + 8 + bin.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&js);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn gltf_mirrored_node_flips_winding_to_positive_volume() {
        let d = std::env::temp_dir().join(format!("fym_fix284_mirror_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let c = crate::primitives::cube();
        assert!((signed_volume(&c) - 1.0).abs() < 1e-12);

        // Indexed closed cube with scale [-1, 1, 1]
        let p_scale = d.join("cube_mirror_scale.glb");
        write_glb_with_nodes(&p_scale, &c, serde_json::json!([{"mesh": 0, "scale": [-1.0, 1.0, 1.0]}]), serde_json::json!([0]));
        let m_scale = load_gltf(&p_scale).unwrap();
        let v_scale = signed_volume(&m_scale);
        assert!((v_scale - 1.0).abs() < 1e-12, "scale [-1,1,1] cube signed volume = {v_scale}, expected +1.0");
        let flipped_tris: Vec<[u32; 3]> = c.triangles.iter().map(|&[a, b, c]| [a, c, b]).collect();
        assert_eq!(m_scale.triangles, flipped_tris);

        // Same mirror expressed as an explicit column-major matrix
        let p_mat = d.join("cube_mirror_matrix.glb");
        let mat = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0];
        write_glb_with_nodes(&p_mat, &c, serde_json::json!([{"mesh": 0, "matrix": mat}]), serde_json::json!([0]));
        let m_mat = load_gltf(&p_mat).unwrap();
        let v_mat = signed_volume(&m_mat);
        assert!((v_mat - 1.0).abs() < 1e-12, "matrix mirror cube signed volume = {v_mat}, expected +1.0");
        assert_eq!(m_mat.triangles, flipped_tris);

        // Non-indexed closed tetrahedron with scale [-1, 1, 1]
        let p_tet = d.join("tet_mirror.glb");
        write_non_indexed_tet_glb(&p_tet, [-1.0, 1.0, 1.0]);
        let m_tet = load_gltf(&p_tet).unwrap();
        let v_tet = signed_volume(&m_tet);
        assert!((v_tet - (1.0 / 6.0)).abs() < 1e-12, "non-indexed mirrored tet signed volume = {v_tet}, expected +1/6");

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gltf_nested_mirrored_in_mirrored_does_not_flip() {
        let d = std::env::temp_dir().join(format!("fym_fix284_nested_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let c = crate::primitives::cube();

        // Two negative scales (det = (-2) * 1 * 1 * 1 * 1 * (-3) = +6 > 0): must NOT flip.
        let p2 = d.join("nested_two_mirrors.glb");
        write_glb_with_nodes(
            &p2,
            &c,
            serde_json::json!([
                {"scale": [-2.0, 1.0, 1.0], "children": [1]},
                {"mesh": 0, "scale": [1.0, 1.0, -3.0]}
            ]),
            serde_json::json!([0]),
        );
        let m2 = load_gltf(&p2).unwrap();
        let v2 = signed_volume(&m2);
        assert!((v2 - 6.0).abs() < 1e-12, "double-mirror signed volume = {v2}, expected +6.0");
        assert_eq!(m2.triangles, c.triangles, "double-mirror must preserve original winding");

        // Three negative scales (det = -1 < 0): MUST flip.
        let p3 = d.join("nested_three_mirrors.glb");
        write_glb_with_nodes(
            &p3,
            &c,
            serde_json::json!([
                {"scale": [-1.0, 1.0, 1.0], "children": [1]},
                {"scale": [1.0, -1.0, 1.0], "children": [2]},
                {"mesh": 0, "scale": [1.0, 1.0, -1.0]}
            ]),
            serde_json::json!([0]),
        );
        let m3 = load_gltf(&p3).unwrap();
        let v3 = signed_volume(&m3);
        assert!((v3 - 1.0).abs() < 1e-12, "triple-mirror signed volume = {v3}, expected +1.0");
        let flipped_tris: Vec<[u32; 3]> = c.triangles.iter().map(|&[a, b, c]| [a, c, b]).collect();
        assert_eq!(m3.triangles, flipped_tris, "triple-mirror must flip winding");

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gltf_non_uniform_positive_scale_does_not_flip() {
        let d = std::env::temp_dir().join(format!("fym_fix284_posscale_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let c = crate::primitives::cube();

        let p = d.join("cube_pos_scale.glb");
        write_glb_with_nodes(&p, &c, serde_json::json!([{"mesh": 0, "scale": [2.0, 3.0, 5.0]}]), serde_json::json!([0]));
        let m = load_gltf(&p).unwrap();
        let v = signed_volume(&m);
        assert!((v - 30.0).abs() < 1e-12, "non-uniform positive scale signed volume = {v}, expected +30.0");
        assert_eq!(m.triangles, c.triangles, "non-uniform positive scale must preserve original winding");

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gltf_positive_determinant_fixture_byte_identical() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/a4_f1_component.glb");
        let m = load_gltf(&fixture).unwrap();
        let d = std::env::temp_dir().join(format!("fym_fix284_fixture_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let out = d.join("out.glb");
        save_glb(&out, &m).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let _ = std::fs::remove_dir_all(&d);
        let h = fnv1a_64(&bytes);
        // Baseline recorded on unmodified main (9dc5cc75a71c9dd4fc956227260db8a45e9de695).
        assert_eq!(
            (m.n_verts(), m.n_faces(), bytes.len(), h),
            (3615, 1205, 58564, 0x856f_780b_a0ea_3082),
            "positive-determinant fixture output changed bytes"
        );
    }
}
