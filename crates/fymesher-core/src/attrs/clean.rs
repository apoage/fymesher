//! FYM-A2: attribute carry-through, step 2 (docs/design/ATTRIBUTES_v01.md section 4): `clean` / weld / vertex
//! remaps carry [`WedgeAttrs`]. Everything here is out-of-band and opt-in: `clean::clean`, `TriMesh::weld` etc. are
//! untouched in result; the `*_attrs` functions are the only entry points that see wedge tables.
//!
//! How the operations treat the tables:
//! - **weld** (`weld_grid_attrs`, `TriMesh::weld` via [`weld_attrs`]) and `remove_unreferenced` /
//!   `split_pinch_vertices` are VERTEX remaps: corners reference faces, so the corner values are never touched and a
//!   UV seam (one welded position, several UVs) survives by construction. Only `TriMesh::weld` can DROP faces (the
//!   ones that collapse to a degenerate triangle): their 3 wedges and their material entry go with them.
//! - **clean's face masks** (visibility drop, strip, repairs, manifold fix, orientation flip, sanitize, post-seal
//!   strip): `clean_pass` threads the exact face-origin map `(src_face, flipped)` (or `None` for fill faces) through
//!   every step when `attrs` is present (zero overhead on the table-free path). A kept face keeps its wedges; a dropped
//!   face drops its 3 wedges; a flipped face (`[a,b,c] -> [a,c,b]`) swaps corners 1 and 2 of every wedge table and NEGATES its three
//!   normals (the face is reversed, so the normals reverse with it; FYM-A4).
//! - **hole fills** (new faces): with `fill: minimal`, each fill corner takes the wedge of the lowest-numbered KEPT
//!   face that touches its vertex (uv0 / colour0 copied, never interpolated), and a corner on a vertex no kept face
//!   touches (in this pass) copies the first resolved corner of its own fill face (a later pass sees the earlier fill
//!   faces as kept faces, so such a vertex then resolves to the lowest-numbered of them), with material = the donor
//!   face's; with `fill: refine | fair`, loop corners use the same donor copy while interior fill vertices receive the
//!   harmonic (uniform-weight Laplace) interpolation of their patch's boundary donor values and every fill face of a
//!   patch takes the patch's dominant donor material. The normal is always the face's geometric normal. A fill face
//!   with no kept neighbour at all gets uv (0,0), colour white, material 0 and is counted in a note. Surviving
//!   zero-area UV fill triangles (`area <= 1e-12`) are counted and recorded in `notes`.

use super::WedgeAttrs;
use crate::clean::CleanParams;
use crate::math::*;
use crate::mesh::TriMesh;
use crate::{Error, Result};
use rayon::prelude::*;
use serde_json::Value;

/// Area threshold below which a UV triangle on a hole-fill cap is counted as zero-area.
pub const ZERO_UV_AREA_EPS: f64 = 1e-12;

/// 2D unsigned area of a triangle in UV space (`0.5 * |(u1 - u0) x (u2 - u0)|`), computed in f64.
pub(crate) fn uv_tri_area(u0: [f32; 2], u1: [f32; 2], u2: [f32; 2]) -> f64 {
    let e1x = u1[0] as f64 - u0[0] as f64;
    let e1y = u1[1] as f64 - u0[1] as f64;
    let e2x = u2[0] as f64 - u0[0] as f64;
    let e2y = u2[1] as f64 - u0[1] as f64;
    0.5 * (e1x * e2y - e1y * e2x).abs()
}

fn inv(m: String) -> Error {
    Error::Invalid(format!("attributes: {m}"))
}

/// The `clean.t210` params of a recipe step (same parser and validation as the module).
pub fn clean_params_from_json(v: &Value) -> Result<CleanParams> {
    use crate::module::Module;
    let p = crate::modules::clean::CLEAN_T210.parse_params(v)?;
    Ok(p.get::<CleanParams>()?.clone())
}

/// Where one output face's wedges come from: `src` = index of the input face, `perm[c]` = the source corner that
/// output corner `c` is. `None` = a new (fill) face.
type Src = Option<(u32, [u8; 3])>;

/// Check a table set against `n_faces` (I1 + value checks); the error names the attribute path.
fn check(w: &WedgeAttrs, n_faces: usize) -> Result<()> {
    w.validate(n_faces)
}

/// `weld_grid` with tables: faces are neither dropped nor reordered, so the tables pass through unchanged (a weld
/// never merges corner values). Returns the welded geometry exactly like [`crate::clean::weld_grid`].
pub fn weld_grid_attrs(m: &TriMesh, w: &WedgeAttrs, cell: f64) -> Result<(Vec<V3>, Vec<[u32; 3]>)> {
    check(w, m.n_faces())?;
    let (pos, tris) = crate::clean::weld_grid(m, cell);
    if tris.len() != m.n_faces() {
        return Err(inv("weld_grid changed the face count".into()));
    }
    Ok((pos, tris))
}

/// [`TriMesh::weld`] with tables: faces that collapse to a degenerate triangle are dropped together with their 3
/// wedges and their material entry; surviving faces keep their corner values untouched (a weld never merges corner
/// values, so two UVs at one welded position stay a seam).
pub fn weld_attrs(m: &mut TriMesh, w: &mut WedgeAttrs, tol: f64) -> Result<Vec<u32>> {
    check(w, m.n_faces())?;
    let old = m.triangles.clone();
    let remap = m.weld(tol);
    let keep: Vec<bool> = old
        .iter()
        .map(|t| {
            let a = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
            a[0] != a[1] && a[1] != a[2] && a[0] != a[2]
        })
        .collect();
    if keep.iter().filter(|k| **k).count() != m.n_faces() {
        return Err(inv("weld: surviving face count does not match the mask".into()));
    }
    let map: Vec<Src> = keep
        .iter()
        .enumerate()
        .filter(|(_, k)| **k)
        .map(|(f, _)| Some((f as u32, [0u8, 1, 2])))
        .collect();
    *w = permute(w, old.len(), &map)?;
    Ok(remap)
}

/// [`TriMesh::remove_unreferenced`]: a vertex-only remap, tables unchanged (checked before and after).
pub fn remove_unreferenced_attrs(m: &mut TriMesh, w: &WedgeAttrs) -> Result<Vec<u32>> {
    check(w, m.n_faces())?;
    let r = m.remove_unreferenced();
    check(w, m.n_faces())?;
    Ok(r)
}

/// [`TriMesh::split_pinch_vertices`]: adds vertices only (a no-op for wedges), tables unchanged.
pub fn split_pinch_vertices_attrs(m: &mut TriMesh, w: &WedgeAttrs) -> Result<usize> {
    check(w, m.n_faces())?;
    let n = m.split_pinch_vertices();
    check(w, m.n_faces())?;
    Ok(n)
}

/// Build the new table set: output face `i` takes its wedges from `map[i]` (perm applied); `None` faces are left
/// default and must be filled by the caller. Only the tables that are present are carried.
fn permute(old: &WedgeAttrs, old_faces: usize, map: &[Src]) -> Result<WedgeAttrs> {
    check(old, old_faces)?;
    let mut w = old.meta_only();
    for s in map.iter().flatten() {
        if s.0 as usize >= old_faces {
            return Err(inv(format!("source face {} out of range {old_faces}", s.0)));
        }
    }
    fn gather<T: Copy + Default + Send + Sync>(src: &[T], map: &[Src]) -> Vec<T> {
        if src.is_empty() {
            return Vec::new();
        }
        let mut out = vec![T::default(); map.len() * 3];
        out.par_chunks_mut(3).zip(map.par_iter()).for_each(|(o, s)| {
            if let Some((f, p)) = s {
                for c in 0..3 {
                    o[c] = src[3 * *f as usize + p[c] as usize];
                }
            }
        });
        out
    }
    w.uv0 = gather(&old.uv0, map);
    w.normal = gather(&old.normal, map);
    w.color0 = gather(&old.color0, map);
    w.uv_extra = old.uv_extra.iter().map(|t| gather(t, map)).collect();
    w.skin = gather(&old.skin, map);
    if !old.material.is_empty() {
        w.material = map.iter().map(|s| s.map_or(0, |(f, _)| old.material[f as usize])).collect();
    }
    Ok(w)
}

/// One pass of `clean` using the exact threaded face-origin map `src` (`Some((old_face, flipped))` or `None` for
/// hole-fill faces). Cross-checks every kept face against `old_tris[old_face]` with `flipped` applied.
/// Returns `(output_tables, unresolved_fill_mask)`.
pub(crate) fn carry_pass_tracked(
    old: &WedgeAttrs,
    old_tris: &[[u32; 3]],
    new_tris: &[[u32; 3]],
    src: &[Option<(u32, bool)>],
    pos: &[V3],
    emit_notes: bool,
) -> Result<(WedgeAttrs, Vec<bool>)> {
    carry_pass_tracked_fill(old, old_tris, new_tris, src, pos, emit_notes, false)
}

/// [`carry_pass_tracked`] with the FYM-H1 fill policy: with `harmonic` (clean `fill: refine | fair`) a fill corner
/// on a vertex no kept face touches gets the harmonic (uniform-weight Laplace) interpolation of the donor values of
/// its patch's boundary instead of a copy, and every fill face of a patch takes the patch's dominant boundary material.
pub(crate) fn carry_pass_tracked_fill(
    old: &WedgeAttrs,
    old_tris: &[[u32; 3]],
    new_tris: &[[u32; 3]],
    src: &[Option<(u32, bool)>],
    pos: &[V3],
    emit_notes: bool,
    harmonic: bool,
) -> Result<(WedgeAttrs, Vec<bool>)> {
    check(old, old_tris.len())?;
    if src.len() != new_tris.len() {
        return Err(inv("internal: face-origin map does not match the output faces".into()));
    }
    let nv = pos.len();
    if new_tris.iter().flatten().any(|&v| v as usize >= nv) {
        return Err(inv("internal: output face references a vertex outside positions".into()));
    }
    let map: Vec<Src> = new_tris
        .par_iter()
        .zip(src.par_iter())
        .map(|(t, &origin)| -> Result<Src> {
            let Some((f, flipped)) = origin else {
                return Ok(None);
            };
            let s = *old_tris
                .get(f as usize)
                .ok_or_else(|| inv(format!("internal: source face {f} out of range {}", old_tris.len())))?;
            let expected = if flipped { [s[0], s[2], s[1]] } else { s };
            if expected != *t {
                return Err(inv("internal: a kept face does not match its tracked source corners".into()));
            }
            let perm = if flipped { [0u8, 2, 1] } else { [0u8, 1, 2] };
            Ok(Some((f, perm)))
        })
        .collect::<Result<Vec<_>>>()?;
    let is_fill: Vec<bool> = src.iter().map(Option::is_none).collect();
    let mut w = permute(old, old_tris.len(), &map)?;
    // FYM-A4 (GLM-R9 F1): a flip reverses the face, so its carried normals reverse with it (UVs / colours follow the
    // swapped corners and need nothing). A fill face made earlier and flipped now is a kept face here, so it is
    // negated too; fill faces made in THIS pass get their geometric normal below, after the flip.
    if !w.normal.is_empty() {
        for (f, o) in src.iter().enumerate() {
            if matches!(o, Some((_, true))) {
                for n in &mut w.normal[3 * f..3 * f + 3] {
                    *n = [-n[0], -n[1], -n[2]];
                }
            }
        }
    }
    let n_fill = is_fill.iter().filter(|f| **f).count();
    let unresolved = if n_fill > 0 && !w.is_empty() {
        let u = fill_faces(&mut w, new_tris, &is_fill, pos);
        if harmonic {
            harmonic_fill(&mut w, new_tris, &is_fill);
        }
        u
    } else {
        vec![false; new_tris.len()]
    };
    if emit_notes {
        record_fill_notes_mode(&mut w, &is_fill, &unresolved, harmonic);
    }
    check(&w, new_tris.len())?;
    Ok((w, unresolved))
}

/// Resolve the wedges of the fill faces (policy in the module doc). Returns per-face `unresolved` mask.
fn fill_faces(w: &mut WedgeAttrs, tris: &[[u32; 3]], is_fill: &[bool], pos: &[V3]) -> Vec<bool> {
    let nv = pos.len();
    // lowest kept face per vertex, with the corner slot
    let mut first = vec![(u32::MAX, 0u8); nv];
    for (f, t) in tris.iter().enumerate() {
        if is_fill[f] {
            continue;
        }
        for (c, &v) in t.iter().enumerate() {
            let e = &mut first[v as usize];
            if e.0 == u32::MAX {
                *e = (f as u32, c as u8);
            }
        }
    }
    let (has_uv, has_n, has_c, has_m) = (!w.uv0.is_empty(), !w.normal.is_empty(), !w.color0.is_empty(), !w.material.is_empty());
    let mut unresolved = vec![false; tris.len()];
    for (f, t) in tris.iter().enumerate() {
        if !is_fill[f] {
            continue;
        }
        let mut donor: [Option<(u32, u8)>; 3] = [None; 3];
        for c in 0..3 {
            let e = first[t[c] as usize];
            if e.0 != u32::MAX {
                donor[c] = Some(e);
            }
        }
        let any = donor.iter().flatten().next().copied();
        if any.is_none() {
            unresolved[f] = true;
        }
        let nrm = {
            let (a, b, cc) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let n = normalize(tri_normal_raw(a, b, cc));
            [n[0] as f32, n[1] as f32, n[2] as f32]
        };
        for (c, dn) in donor.iter().enumerate() {
            let d = dn.or(any);
            let k = 3 * f + c;
            if has_uv {
                w.uv0[k] = d.map_or([0.0, 0.0], |(g, j)| w.uv0[3 * g as usize + j as usize]);
            }
            for t in w.uv_extra.iter_mut().filter(|t| !t.is_empty()) {
                t[k] = d.map_or([0.0, 0.0], |(g, j)| t[3 * g as usize + j as usize]);
            }
            if has_c {
                w.color0[k] = d.map_or([1.0; 4], |(g, j)| w.color0[3 * g as usize + j as usize]);
            }
            // FYM-SK1: influences follow the donor corner (an isolated fill face, already counted as unresolved,
            // follows joint 0)
            if !w.skin.is_empty() {
                w.skin[k] = d.map_or_else(
                    || {
                        let mut s = super::skin::SkinW::default();
                        s.weights[0] = 1.0;
                        s
                    },
                    |(g, j)| w.skin[3 * g as usize + j as usize],
                );
            }
            if has_n {
                w.normal[k] = nrm;
            }
        }
        if has_m {
            w.material[f] = any.map_or(0, |(g, _)| w.material[g as usize]);
        }
    }
    unresolved
}

/// FYM-H1: harmonic interpolation of uv0 / extra UVs / colour0 at fill vertices no kept face touches (Liepa 2003's
/// fairing weights: uniform umbrella, here the first-order Laplace equation so the values stay inside the boundary's
/// range), boundary values = the donor corners [`fill_faces`] chose; the fill faces of one edge-connected patch take
/// the patch's dominant donor material (ties: lowest material id). Gauss-Seidel, bounded sweeps, deterministic.
fn harmonic_fill(w: &mut WedgeAttrs, tris: &[[u32; 3]], is_fill: &[bool]) {
    use std::collections::{BTreeMap, HashMap, HashSet};
    let nv = tris.iter().flatten().map(|&v| v as usize + 1).max().unwrap_or(0);
    let mut kept_v = vec![false; nv];
    for (f, t) in tris.iter().enumerate() {
        if !is_fill[f] {
            for &v in t {
                kept_v[v as usize] = true;
            }
        }
    }
    // channel layout per corner value: uv0 (2), each extra UV set (2), colour0 (4)
    let extra: Vec<usize> = (0..w.uv_extra.len()).filter(|&i| !w.uv_extra[i].is_empty()).collect();
    let (has_uv, has_c) = (!w.uv0.is_empty(), !w.color0.is_empty());
    let dim = 2 * usize::from(has_uv) + 2 * extra.len() + 4 * usize::from(has_c);
    let get = |w: &WedgeAttrs, k: usize| -> Vec<f64> {
        let mut v = Vec::with_capacity(dim);
        if has_uv {
            v.extend(w.uv0[k].iter().map(|&x| x as f64));
        }
        for &i in &extra {
            v.extend(w.uv_extra[i][k].iter().map(|&x| x as f64));
        }
        if has_c {
            v.extend(w.color0[k].iter().map(|&x| x as f64));
        }
        v
    };
    // patches: fill faces joined across shared edges
    let fills: Vec<usize> = (0..tris.len()).filter(|&f| is_fill[f]).collect();
    let mut parent: HashMap<usize, usize> = fills.iter().map(|&f| (f, f)).collect();
    fn find(p: &mut HashMap<usize, usize>, mut x: usize) -> usize {
        while p[&x] != x {
            let g = p[&p[&x]];
            p.insert(x, g);
            x = g;
        }
        x
    }
    let mut dir: HashMap<(u32, u32), usize> = HashMap::new();
    for &f in &fills {
        let t = tris[f];
        for k in 0..3 {
            dir.insert((t[k], t[(k + 1) % 3]), f);
        }
    }
    for &f in &fills {
        let t = tris[f];
        for k in 0..3 {
            if let Some(&g) = dir.get(&(t[(k + 1) % 3], t[k])) {
                let (a, b) = (find(&mut parent, f), find(&mut parent, g));
                if a != b {
                    parent.insert(a.max(b), a.min(b));
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &f in &fills {
        let r = find(&mut parent, f);
        groups.entry(r).or_default().push(f);
    }
    for faces in groups.values() {
        // dominant boundary material over the patch's kept-vertex corners (their values were copied from donors)
        if !w.material.is_empty() {
            let mut cnt: BTreeMap<u32, usize> = BTreeMap::new();
            for &f in faces {
                if tris[f].iter().any(|&v| kept_v[v as usize]) {
                    *cnt.entry(w.material[f]).or_default() += 1;
                }
            }
            if let Some((&m, _)) = cnt.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))) {
                for &f in faces {
                    w.material[f] = m;
                }
            }
        }
        if dim == 0 {
            continue;
        }
        // known values: one per boundary vertex (its first corner in the patch, a copied donor value)
        let mut known: HashMap<u32, Vec<f64>> = HashMap::new();
        let mut nbrs: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &f in faces {
            let t = tris[f];
            for c in 0..3 {
                let v = t[c];
                if kept_v[v as usize] && !known.contains_key(&v) {
                    known.insert(v, get(w, 3 * f + c));
                }
                let e = nbrs.entry(v).or_default();
                e.push(t[(c + 1) % 3]);
                e.push(t[(c + 2) % 3]);
            }
        }
        let unknown: Vec<u32> = nbrs.keys().copied().filter(|v| !kept_v[*v as usize]).collect();
        if unknown.is_empty() || known.is_empty() {
            continue;
        }
        for l in nbrs.values_mut() {
            l.sort_unstable();
            l.dedup();
        }
        let mean_known: Vec<f64> = {
            let mut m = vec![0.0; dim];
            let mut ks: Vec<&u32> = known.keys().collect();
            ks.sort_unstable();
            for k in &ks {
                for (i, x) in known[k].iter().enumerate() {
                    m[i] += x / ks.len() as f64;
                }
            }
            m
        };
        let uset: HashSet<u32> = unknown.iter().copied().collect();
        let mut val: HashMap<u32, Vec<f64>> = unknown.iter().map(|&v| (v, mean_known.clone())).collect();
        for _ in 0..2000 {
            let mut delta = 0.0f64;
            for &v in &unknown {
                let l = &nbrs[&v];
                let mut acc = vec![0.0; dim];
                for x in l {
                    let xv = if uset.contains(x) { &val[x] } else { &known[x] };
                    for i in 0..dim {
                        acc[i] += xv[i];
                    }
                }
                let cur = val.get_mut(&v).expect("unknown vertex has a value");
                for i in 0..dim {
                    let nx = acc[i] / l.len() as f64;
                    delta = delta.max((nx - cur[i]).abs());
                    cur[i] = nx;
                }
            }
            if delta < 1e-9 {
                break;
            }
        }
        for &f in faces {
            for (c, &v) in tris[f].iter().enumerate() {
                let Some(x) = val.get(&v) else { continue };
                let k = 3 * f + c;
                let mut o = 0;
                if has_uv {
                    w.uv0[k] = [x[0] as f32, x[1] as f32];
                    o = 2;
                }
                for &i in &extra {
                    w.uv_extra[i][k] = [x[o] as f32, x[o + 1] as f32];
                    o += 2;
                }
                if has_c {
                    w.color0[k] = [x[o] as f32, x[o + 1] as f32, x[o + 2] as f32, x[o + 3] as f32];
                }
            }
        }
    }
}

/// Record accurate fill-face policy, zero-area UV cap count, and unresolved-fill notes on the final tables.
pub(crate) fn record_fill_notes_mode(w: &mut WedgeAttrs, is_fill: &[bool], is_unresolved: &[bool], harmonic: bool) {
    if w.is_empty() {
        return;
    }
    let fills = is_fill.iter().filter(|&&b| b).count();
    if fills == 0 {
        return;
    }
    let policy = if harmonic {
        "clean: hole-fill faces copy loop corners from the lowest-numbered kept face and harmonically interpolate uv0/colour0 at interior fill vertices, normal = geometric face normal, material = the patch's dominant donor material".to_string()
    } else {
        "clean: hole-fill faces copy uv0/colour0 from the lowest-numbered kept face at each corner vertex (no interpolation), normal = geometric face normal, material = the donor face's".to_string()
    };
    if !w.notes.contains(&policy) {
        w.notes.push(policy);
    }
    if !w.uv0.is_empty() {
        let zero_uv = (0..is_fill.len())
            .filter(|&f| is_fill[f] && uv_tri_area(w.uv0[3 * f], w.uv0[3 * f + 1], w.uv0[3 * f + 2]) <= ZERO_UV_AREA_EPS)
            .count();
        if zero_uv > 0 {
            w.notes.push(format!(
                "clean: {zero_uv} of {fills} hole-fill face(s) have zero-area UV triangles (area <= 1e-12)"
            ));
        }
    }
    let unresolved = is_unresolved.iter().filter(|&&b| b).count();
    if unresolved > 0 {
        w.notes.push(format!(
            "clean: {unresolved} fill face(s) had no kept neighbour; uv (0,0), colour white, material 0"
        ));
    }
}

/// `clean::clean` with tables: the same geometry and report as the table-free call, plus the tables of the output.
pub fn clean_attrs(
    input: &TriMesh,
    w: &WedgeAttrs,
    p: &CleanParams,
    log: &dyn Fn(&str),
) -> Result<(TriMesh, crate::clean::CleanReport, WedgeAttrs)> {
    check(w, input.n_faces())?;
    let mut tab = w.clone();
    let (m, rep) = crate::clean::clean_impl(input, p, log, Some(&mut tab))?;
    check(&tab, m.n_faces())?;
    Ok((m, rep, tab))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attrs::MatRef;

    fn mats() -> Vec<MatRef> {
        vec![
            MatRef { name: Some("a".into()), base_color: None },
            MatRef { name: Some("b".into()), base_color: None },
        ]
    }

    /// Four faces: a fan of 3 around vertex 0 plus one flipped-later face; 2 materials; a UV seam at vertex 0
    /// (faces 0 and 1 disagree on its UV).
    fn fixture() -> (TriMesh, WedgeAttrs) {
        let m = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]],
            vec![[0, 1, 2], [0, 2, 3], [1, 4, 2], [4, 1, 0]],
        );
        let uv: Vec<[f32; 2]> = (0..12).map(|i| [i as f32, 100.0 + i as f32]).collect();
        let nrm: Vec<[f32; 3]> = (0..12).map(|i| [i as f32, 1.0, 2.0]).collect();
        let col: Vec<[f32; 4]> = (0..12).map(|i| [i as f32, 0.5, 0.25, 1.0]).collect();
        let w = WedgeAttrs { uv0: uv, normal: nrm, color0: col, material: vec![0, 1, 1, 0], materials: mats(), notes: vec![], ..Default::default() };
        (m, w)
    }

    #[test]
    fn keep_flip_drop_permute_wedges_exactly() {
        let (m, w) = fixture();
        // output: old face 2 flipped, old face 0 kept, old face 1 dropped, old face 3 flipped; no fills
        let out_tris = vec![[1u32, 2, 4], [0, 1, 2], [4, 0, 1]];
        let src = vec![Some((2, true)), Some((0, false)), Some((3, true))];
        let (o, _) = carry_pass_tracked(&w, &m.triangles, &out_tris, &src, &m.positions, true).unwrap();
        // face 0 of the output = old face 2 [1,4,2] flipped -> corners [old 0, old 2, old 1]
        assert_eq!(o.uv0[0..3], [w.uv0[6], w.uv0[8], w.uv0[7]]);
        let neg = |n: [f32; 3]| [-n[0], -n[1], -n[2]];
        assert_eq!(o.normal[0..3], [neg(w.normal[6]), neg(w.normal[8]), neg(w.normal[7])], "a flip negates the normals");
        assert_eq!(o.color0[0..3], [w.color0[6], w.color0[8], w.color0[7]]);
        // face 1 = old face 0 unchanged
        assert_eq!(o.uv0[3..6], w.uv0[0..3]);
        // face 2 = old face 3 [4,1,0] flipped -> [4,0,1]: corners [old 0, old 2, old 1]
        assert_eq!(o.uv0[6..9], [w.uv0[9], w.uv0[11], w.uv0[10]]);
        assert_eq!(o.material, vec![1, 0, 0]);
        assert_eq!(o.materials, w.materials);
        assert_eq!(o.uv0.len(), 9);
        o.validate(3).unwrap();
    }

    #[test]
    fn fill_face_copies_the_nearest_kept_corner_and_a_geometric_normal() {
        let (m, w) = fixture();
        let mut tris = m.triangles.clone();
        tris.push([0, 4, 1]); // a new face over vertices that kept faces touch
        let src = vec![Some((0, false)), Some((1, false)), Some((2, false)), Some((3, false)), None];
        let (o, _) = carry_pass_tracked(&w, &m.triangles, &tris, &src, &m.positions, true).unwrap();
        assert_eq!(o.uv0.len(), 15);
        // vertex 0: lowest kept face is 0, corner 0; vertex 4: face 2 corner 1; vertex 1: face 0 corner 1
        assert_eq!(o.uv0[12..15], [w.uv0[0], w.uv0[7], w.uv0[1]]);
        assert_eq!(o.color0[12], w.color0[0]);
        assert_eq!(o.material[4], 0, "material of the first donor (face 0)");
        assert!(o.notes.iter().any(|n| n.contains("hole-fill")));
        // UVs [0,100], [7,107], [1,101] are collinear -> exact zero UV area -> noted!
        assert!(o.notes.iter().any(|n| n.contains("1 of 1 hole-fill face(s) have zero-area UV triangles")), "{:?}", o.notes);
        o.validate(5).unwrap();
    }

    #[test]
    fn fill_on_a_new_vertex_copies_its_own_face_and_isolated_fill_is_counted() {
        let (m, w) = fixture();
        let mut pos = m.positions.clone();
        pos.push([5.0, 5.0, 5.0]);
        pos.push([6.0, 5.0, 5.0]);
        pos.push([5.0, 6.0, 5.0]);
        let mut tris = m.triangles.clone();
        tris.push([0, 4, 5]); // vertex 5 is new: copies the first resolved corner of its own face -> 0 UV area
        tris.push([5, 6, 7]); // no kept neighbour at all -> all (0,0) -> 0 UV area
        let src = vec![Some((0, false)), Some((1, false)), Some((2, false)), Some((3, false)), None, None];
        let (o, _) = carry_pass_tracked(&w, &m.triangles, &tris, &src, &pos, true).unwrap();
        assert_eq!(o.uv0[12..15], [w.uv0[0], w.uv0[7], w.uv0[0]]);
        assert_eq!(o.uv0[15..18], [[0.0, 0.0]; 3]);
        assert_eq!(o.material[5], 0);
        assert!(o.notes.iter().any(|n| n.contains("no kept neighbour")));
        assert!(o.notes.iter().any(|n| n.contains("2 of 2 hole-fill face(s) have zero-area UV triangles")), "{:?}", o.notes);
        // normals of fills are the unit geometric normal
        let h = std::f32::consts::FRAC_1_SQRT_2;
        assert_eq!(o.normal[12], [0.0, -h, h]);
    }

    #[test]
    fn h1_harmonic_fill_interpolates_inside_each_patch_from_its_own_loop() {
        // two separate square holes, each fanned to a centre vertex; loop A's corners carry uv around (0, 0), loop
        // B's around (10, 10). The centre of A must get A's mean, not B's (and not a copied corner).
        let mut pos: Vec<V3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut uv: Vec<[f32; 2]> = Vec::new();
        let mut src = Vec::new();
        for (h, base) in [(0u32, 0.0f32), (1, 10.0)] {
            let o = pos.len() as u32;
            let x0 = 5.0 * h as f64;
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                pos.push([x0 + dx, dy, 0.0]);
            }
            // an outer kept face on each loop edge (third vertex far out)
            for k in 0..4u32 {
                let ox = pos.len() as u32;
                pos.push([x0 + 0.5, -3.0 + k as f64, 1.0]);
                let (a, b) = (o + k, o + (k + 1) % 4);
                tris.push([b, a, ox]);
                let ua = [base + [0.0, 1.0, 1.0, 0.0][k as usize], base + [0.0, 0.0, 1.0, 1.0][k as usize]];
                let ub = [base + [0.0, 1.0, 1.0, 0.0][((k + 1) % 4) as usize], base + [0.0, 0.0, 1.0, 1.0][((k + 1) % 4) as usize]];
                uv.extend([ub, ua, [base, base]]);
                src.push(Some((tris.len() as u32 - 1, false)));
            }
            let c = pos.len() as u32;
            pos.push([x0 + 0.5, 0.5, 0.0]);
            for k in 0..4u32 {
                tris.push([o + k, o + (k + 1) % 4, c]);
                src.push(None);
            }
        }
        let nk_tris: Vec<[u32; 3]> = tris.iter().zip(&src).filter(|x| x.1.is_some()).map(|x| *x.0).collect();
        // old tables: the kept faces in their own order (src indices refer to positions in `tris`; rebuild them)
        let mut old_tris = Vec::new();
        let mut src2 = Vec::new();
        for (t, s) in tris.iter().zip(&src) {
            if s.is_some() {
                old_tris.push(*t);
                src2.push(Some(((old_tris.len() - 1) as u32, false)));
            } else {
                src2.push(None);
            }
        }
        assert_eq!(old_tris, nk_tris);
        let w = WedgeAttrs { uv0: uv, material: (0..old_tris.len() as u32).map(|f| f / 4).collect(), materials: mats(), ..Default::default() };
        let (o, _) = carry_pass_tracked_fill(&w, &old_tris, &tris, &src2, &pos, false, true).unwrap();
        // centre corners of the A fill faces (faces 4..8, corner 2) and of B (faces 12..16)
        for (faces, base) in [(4..8, 0.0f32), (12..16, 10.0)] {
            for f in faces {
                let u = o.uv0[3 * f + 2];
                assert!((u[0] - (base + 0.5)).abs() < 1e-5 && (u[1] - (base + 0.5)).abs() < 1e-5, "face {f}: {u:?}");
                assert_eq!(o.material[f], (base / 10.0) as u32);
            }
        }
        // without `harmonic` the centre copies a corner (today's policy, unchanged)
        let (o0, _) = carry_pass_tracked_fill(&w, &old_tris, &tris, &src2, &pos, false, false).unwrap();
        assert_ne!(o0.uv0[3 * 4 + 2], [0.5, 0.5]);
    }

    #[test]
    fn wrong_length_tables_and_bad_masks_are_errors_not_panics() {
        let (m, w) = fixture();
        let all = vec![Some((0, false)), Some((1, false)), Some((2, false)), Some((3, false))];
        let mut bad = w.clone();
        bad.uv0.pop();
        assert!(carry_pass_tracked(&bad, &m.triangles, &m.triangles, &all, &m.positions, true).is_err());
        assert!(carry_pass_tracked(&w, &m.triangles, &m.triangles, &all[..3], &m.positions, true).is_err());
        // an output face whose source corners do not match its tracked origin
        assert!(carry_pass_tracked(&w, &m.triangles, &[[0, 2, 4]], &[Some((0, false))], &m.positions, true).is_err());
        // out-of-range source face id
        assert!(carry_pass_tracked(&w, &m.triangles, &[[0, 1, 2]], &[Some((99, false))], &m.positions, true).is_err());
        // out-of-range vertex index
        assert!(carry_pass_tracked(&w, &m.triangles, &[[0, 1, 99]], &[None], &m.positions, true).is_err());
    }

    #[test]
    fn partial_tables_stay_partial() {
        let (m, mut w) = fixture();
        w.normal.clear();
        w.color0.clear();
        w.material.clear();
        w.materials.clear();
        let (o, _) = carry_pass_tracked(&w, &m.triangles, &[[0, 2, 1]], &[Some((0, true))], &m.positions, true).unwrap();
        assert_eq!((o.uv0.len(), o.normal.len(), o.color0.len(), o.material.len()), (3, 0, 0, 0));
        assert_eq!(o.uv0, vec![w.uv0[0], w.uv0[2], w.uv0[1]]);
    }

    #[test]
    fn a4v_fill_face_flipped_in_later_pass_negates_its_geometric_normal() {
        let (m, w) = fixture();
        // Pass 0: keep faces 0..4 and add a fill face [0, 4, 1] (geometric normal = -z because (4-0)x(1-0) = (2,0,0)x(1,0,0) -> wait: use non-collinear [0, 4, 3])
        let mut p0_tris = m.triangles.clone();
        p0_tris.push([0, 4, 3]); // (4-0)=(2,0,0), (3-0)=(0,1,0) -> +z geometric normal [0, 0, 1]
        let p0_src = vec![Some((0, false)), Some((1, false)), Some((2, false)), Some((3, false)), None];
        let (w0, _) = carry_pass_tracked(&w, &m.triangles, &p0_tris, &p0_src, &m.positions, false).unwrap();
        assert_eq!(w0.normal[12..15], [[0.0, 0.0, 1.0]; 3], "pass 0 fill gets +geometric normal");
        // Pass 1: flip that fill face [0, 4, 3] -> [0, 3, 4] (kept in pass 1 with flipped=true)
        let p1_tris = vec![[0, 3, 4]];
        let p1_src = vec![Some((4, true))];
        let (w1, _) = carry_pass_tracked(&w0, &p0_tris, &p1_tris, &p1_src, &m.positions, false).unwrap();
        assert_eq!(w1.normal[0..3], [[0.0, 0.0, -1.0]; 3], "pass 1 flip of an earlier fill face negates its normal");
    }

    #[test]
    fn h1v_harmonic_fill_note_does_not_claim_no_interpolation() {
        // D5 regression: when `clean_attrs` runs with `fill: refine | fair`, interior fill vertices are harmonically
        // interpolated; `WedgeAttrs::notes` must state harmonic interpolation instead of "(no interpolation)".
        let (nu, nv) = (24usize, 12usize);
        let mut s_pos: Vec<V3> = vec![[0.0, 0.0, 1.0]];
        for i in 1..nv {
            let th = std::f64::consts::PI * i as f64 / nv as f64;
            for j in 0..nu {
                let ph = 2.0 * std::f64::consts::PI * j as f64 / nu as f64;
                s_pos.push([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
            }
        }
        s_pos.push([0.0, 0.0, -1.0]);
        let south = (s_pos.len() - 1) as u32;
        let r = |i: usize, j: usize| (1 + (i - 1) * nu + j % nu) as u32;
        let mut s_tris: Vec<[u32; 3]> = Vec::new();
        for j in 0..nu {
            s_tris.push([0, r(1, j), r(1, j + 1)]);
        }
        for i in 1..nv - 1 {
            for j in 0..nu {
                s_tris.push([r(i, j), r(i + 1, j), r(i + 1, j + 1)]);
                s_tris.push([r(i, j), r(i + 1, j + 1), r(i, j + 1)]);
            }
        }
        for j in 0..nu {
            s_tris.push([south, r(nv - 1, j + 1), r(nv - 1, j)]);
        }
        let tris: Vec<[u32; 3]> = s_tris
            .into_iter()
            .filter(|t| t.iter().all(|&v| s_pos[v as usize][2] < 0.6))
            .collect();
        let mut cup = TriMesh::new(s_pos, tris);
        cup.remove_unreferenced();
        let uv0: Vec<[f32; 2]> = cup
            .triangles
            .iter()
            .flat_map(|t| t.map(|v| [0.5 * (cup.positions[v as usize][0] as f32 + 1.0), 0.5 * (cup.positions[v as usize][1] as f32 + 1.0)]))
            .collect();
        let w = WedgeAttrs { uv0, ..Default::default() };
        let (_, _, ow_fair) = clean_attrs(&cup, &w, &CleanParams { fill: "fair".into(), ..Default::default() }, &|_| {}).unwrap();
        assert!(ow_fair.notes.iter().any(|n| n.contains("hole-fill") && n.contains("interpolat")), "notes={:?}", ow_fair.notes);
        assert!(!ow_fair.notes.iter().any(|n| n.contains("no interpolation")), "notes={:?}", ow_fair.notes);

        let (_, _, ow_min) = clean_attrs(&cup, &w, &CleanParams { fill: "minimal".into(), ..Default::default() }, &|_| {}).unwrap();
        assert!(ow_min.notes.iter().any(|n| n.contains("hole-fill") && n.contains("no interpolation")), "notes={:?}", ow_min.notes);
    }
}
