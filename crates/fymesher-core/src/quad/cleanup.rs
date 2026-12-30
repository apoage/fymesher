//! S7 (part 1): quad cleanup. Doublets (a vertex inside two quads only) are dissolved, the remaining triangles are
//! paired through quad strips for `--mode quad` (a path T, Q1 .. Qk, T' is re-split so that it becomes k + 1 quads),
//! and a tangential relaxation evens the quads out (features and snapped vertices stay; vertices are projected back
//! onto the working copy). Own code.

use super::poly::PolyMesh;
use crate::bvh::Bvh;
use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};

/// FYM-Q6 work counters of `pair_by_walk_keep` (process-wide; tests read them): candidate paths whose defect count was
/// evaluated, and the faces visited to evaluate them.
pub static WALK_CANDIDATES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WALK_CHECK_FACES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Debug, Default, Serialize)]
pub struct CleanupStats {
    pub doublets: usize,
    pub tris_left: usize,
    pub relax_iters: usize,
    pub relax_reverted: usize,
}

/// Dissolve interior vertices that belong to exactly two quads (and nothing else).
pub fn remove_doublets(pm: &mut PolyMesh, flags: &mut [u8]) -> usize {
    let mut total = 0;
    loop {
        let vf = pm.vertex_faces();
        let mut dead = vec![false; pm.faces.len()];
        let mut newf: Vec<Vec<u32>> = Vec::new();
        let mut n = 0;
        for (v, fs) in vf.iter().enumerate() {
            if fs.len() != 2 || flags.get(v).copied().unwrap_or(0) >= 2 {
                continue;
            }
            let (f1, f2) = (fs[0] as usize, fs[1] as usize);
            if dead[f1] || dead[f2] || pm.faces[f1].len() != 4 || pm.faces[f2].len() != 4 {
                continue;
            }
            let v = v as u32;
            // q1 = (v, b, x, a), q2 = (v, a, y, b) -> (a, y, b, x)
            let rot = |q: &Vec<u32>| -> [u32; 4] {
                let i = q.iter().position(|&w| w == v).unwrap();
                [q[i], q[(i + 1) % 4], q[(i + 2) % 4], q[(i + 3) % 4]]
            };
            let (q1, q2) = (rot(&pm.faces[f1]), rot(&pm.faces[f2]));
            if q1[1] != q2[3] || q1[3] != q2[1] {
                continue; // not the two-edge sharing pattern (boundary vertex)
            }
            let (a, b, x, y) = (q1[3], q1[1], q1[2], q2[2]);
            if x == y {
                continue;
            }
            dead[f1] = true;
            dead[f2] = true;
            newf.push(vec![a, y, b, x]);
            n += 1;
        }
        if n == 0 {
            break;
        }
        let mut faces: Vec<Vec<u32>> = pm.faces.iter().enumerate().filter(|(i, _)| !dead[*i]).map(|(_, f)| f.clone()).collect();
        faces.extend(newf);
        let cand = PolyMesh { positions: pm.positions.clone(), faces };
        if !merge_keeps_topology(&cand, pm) {
            break;
        }
        pm.faces = cand.faces;
        total += n;
    }
    total
}

/// FYM-FIX259: two triangles of one doublet pair whose unit normals have a dot product under this are folded onto each
/// other (more than 120 degrees apart).
const FOLD_DOT: f64 = -0.5;

/// Does the triangulation of `pm` hold two triangles, both from the faces in `of`, that are folded onto each other?
fn folded_among(pm: &PolyMesh, of: &[usize]) -> bool {
    let (tm, map) = pm.triangulate_with_map();
    let mut ns: Vec<V3> = Vec::new();
    for (i, t) in tm.triangles.iter().enumerate() {
        if of.contains(&(map[i] as usize)) {
            let [a, b, c] = t.map(|v| tm.positions[v as usize]);
            let n = cross(sub(b, a), sub(c, a));
            let l = dot(n, n).sqrt();
            if l > 0.0 {
                ns.push(scale(n, 1.0 / l));
            }
        }
    }
    ns.iter().enumerate().any(|(i, &a)| ns[i + 1..].iter().any(|&b| dot(a, b) < FOLD_DOT))
}

/// FYM-FIX259: dissolve the FOLDED doublets of a mirrored mesh: a vertex in exactly two faces (quad + quad or quad +
/// triangle) that share both its edges, where the pair's triangulation folds back on itself. The two faces become one
/// (a quad or a triangle). One doublet at a time, kept only when no topology counter gets worse and the new face is
/// not folded itself. Unfolded doublets stay. The dropped vertex stays in `positions` (the caller compacts).
pub fn remove_folded_doublets(pm: &mut PolyMesh) -> usize {
    let mut total = 0;
    'pass: loop {
        for (v, fs) in pm.vertex_faces().iter().enumerate() {
            if fs.len() != 2 {
                continue;
            }
            let (f1, f2) = (fs[0] as usize, fs[1] as usize);
            let (n1, n2) = (pm.faces[f1].len(), pm.faces[f2].len());
            if n1.max(n2) != 4 || n1.min(n2) < 3 {
                continue;
            }
            // q1 = (v, b, .., a), q2 = (v, a, .., b) -> (a, inner of q2, b, inner of q1)
            let rot = |f: usize| {
                let mut q = pm.faces[f].clone();
                let i = q.iter().position(|&w| w as usize == v).unwrap();
                q.rotate_left(i);
                q
            };
            let (q1, q2) = (rot(f1), rot(f2));
            let (b, a) = (q1[1], q1[n1 - 1]);
            if q2[1] != a || q2[n2 - 1] != b || !folded_among(pm, &[f1, f2]) {
                continue;
            }
            let mut merged = vec![a];
            merged.extend_from_slice(&q2[2..n2 - 1]);
            merged.push(b);
            merged.extend_from_slice(&q1[2..n1 - 1]);
            if (1..merged.len()).any(|i| merged[..i].contains(&merged[i])) {
                continue;
            }
            let mut faces: Vec<Vec<u32>> = pm.faces.iter().enumerate().filter(|(i, _)| *i != f1 && *i != f2).map(|(_, f)| f.clone()).collect();
            faces.push(merged);
            let cand = PolyMesh { positions: pm.positions.clone(), faces };
            if !merge_keeps_topology(&cand, pm) || folded_among(&cand, &[cand.faces.len() - 1]) {
                continue;
            }
            pm.faces = cand.faces;
            total += 1;
            continue 'pass;
        }
        return total;
    }
}

/// Re-split a face path T, Q1 .. Qk, T' (shared edges e0 .. ek) into k + 1 quads.
fn repair_path(pm: &PolyMesh, path: &[u32]) -> Option<Vec<Vec<u32>>> {
    let k = path.len();
    let shared = |f: &[u32], g: &[u32]| -> Option<(u32, u32)> {
        for i in 0..f.len() {
            let (a, b) = (f[i], f[(i + 1) % f.len()]);
            for j in 0..g.len() {
                if g[j] == b && g[(j + 1) % g.len()] == a {
                    return Some((a, b));
                }
            }
        }
        None
    };
    let faces: Vec<&Vec<u32>> = path.iter().map(|&f| &pm.faces[f as usize]).collect();
    let mut edges = Vec::new();
    for i in 0..k - 1 {
        edges.push(shared(faces[i], faces[i + 1])?);
    }
    // pieces: first triangle, then per quad two triangles (one on each shared edge), last triangle
    let has = |t: &[u32; 3], e: (u32, u32)| -> bool { (0..3).any(|i| t[i] == e.0 && t[(i + 1) % 3] == e.1) };
    let mut pieces: Vec<[u32; 3]> = vec![[faces[0][0], faces[0][1], faces[0][2]]];
    for i in 1..k - 1 {
        let q = faces[i];
        let (ein, eout) = (edges[i - 1], edges[i]);
        // ein is seen from q in reverse (b, a)
        let ein_q = (ein.1, ein.0);
        let mut ok = None;
        for d in 0..2 {
            let t = PolyMesh::quad_split(q, d);
            if has(&t[0], ein_q) && has(&t[1], eout) {
                ok = Some((t[0], t[1]));
            } else if has(&t[1], ein_q) && has(&t[0], eout) {
                ok = Some((t[1], t[0]));
            }
            if ok.is_some() {
                break;
            }
        }
        let (tin, tout) = ok?;
        pieces.push(tin);
        pieces.push(tout);
    }
    pieces.push([faces[k - 1][0], faces[k - 1][1], faces[k - 1][2]]);
    let mut out = Vec::new();
    for j in 0..pieces.len() / 2 {
        let q = super::extract::merge_tris(pieces[2 * j], pieces[2 * j + 1])?;
        out.push(q.to_vec());
    }
    Some(out)
}

/// Strip-walk guards (V-FYMESHER-M3 M3): every quad a re-split path makes must have `quad_quality` >= `min_quality`
/// (its two triangles folding by less than `max_fold_deg` along either diagonal).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct WalkGuard {
    pub min_quality: f64,
    pub max_fold_deg: f64,
}
impl Default for WalkGuard {
    fn default() -> Self {
        WalkGuard { min_quality: 0.25, max_fold_deg: 35.0 }
    }
}

/// Pair the remaining triangles through quad strips (shortest face path through quads), unguarded (the M3 behaviour).
/// Returns (pairs, failed).
pub fn pair_by_walk(pm: &mut PolyMesh, max_len: usize) -> (usize, usize) {
    pair_by_walk_guarded(pm, max_len, None)
}

/// As `pair_by_walk`; with a guard, a path whose new quads fail it is refused.
pub fn pair_by_walk_guarded(pm: &mut PolyMesh, max_len: usize, guard: Option<WalkGuard>) -> (usize, usize) {
    pair_by_walk_keep(pm, max_len, guard, None)
}

/// As `pair_by_walk_guarded`; with `keep`, a path whose new quads would drop a kept edge (an M4 guide line's edge) is
/// refused.
pub fn pair_by_walk_keep(pm: &mut PolyMesh, max_len: usize, guard: Option<WalkGuard>, keep: Option<&dyn Fn(u32, u32) -> bool>) -> (usize, usize) {
    let (mut pairs, mut failed) = (0, 0);
    let mut tried_all = false;
    while !tried_all {
        // FYM-Q6: a cancel checkpoint per round and per triangle tried (the loop had none)
        crate::progress::checkpoint();
        tried_all = true;
        let ef = pm.edge_faces();
        // FYM-Q6: the defect count of a candidate from the faces it replaces (was: two full checks per candidate);
        // the tables are built at the round's first candidate
        let mut tables: Option<super::lod::StepTables> = None;
        let tris: Vec<u32> = (0..pm.faces.len() as u32).filter(|&f| pm.faces[f as usize].len() == 3).collect();
        let mut skip = std::collections::HashSet::new();
        for &t0 in &tris {
            if skip.contains(&t0) {
                continue;
            }
            crate::progress::checkpoint();
            // BFS through quads to the nearest other triangle
            let mut prev: HashMap<u32, u32> = HashMap::new();
            prev.insert(t0, u32::MAX);
            let mut dq = VecDeque::new();
            dq.push_back((t0, 0usize));
            let mut target = None;
            while let Some((f, dpt)) = dq.pop_front() {
                if dpt >= max_len {
                    continue;
                }
                let fv = &pm.faces[f as usize];
                for i in 0..fv.len() {
                    let e = ekey(fv[i], fv[(i + 1) % fv.len()]);
                    for &(g, _) in &ef[&e] {
                        if g == f || prev.contains_key(&g) {
                            continue;
                        }
                        prev.insert(g, f);
                        let gl = pm.faces[g as usize].len();
                        if gl == 3 && !skip.contains(&g) {
                            target = Some(g);
                            break;
                        }
                        if gl == 4 {
                            dq.push_back((g, dpt + 1));
                        }
                    }
                    if target.is_some() {
                        break;
                    }
                }
                if target.is_some() {
                    break;
                }
            }
            let Some(t1) = target else {
                failed += 1;
                skip.insert(t0);
                continue;
            };
            let mut path = vec![t1];
            let mut c = t1;
            while prev[&c] != u32::MAX {
                c = prev[&c];
                path.push(c);
            }
            path.reverse();
            let ok_quads = |q: &Vec<Vec<u32>>| -> bool {
                let Some(g) = guard else { return true };
                q.iter().all(|f| {
                    let p = [pm.positions[f[0] as usize], pm.positions[f[1] as usize], pm.positions[f[2] as usize], pm.positions[f[3] as usize]];
                    super::extract::quad_quality(p, g.max_fold_deg) >= g.min_quality
                })
            };
            let rp = repair_path(pm, &path);
            if std::env::var("FYM_DEBUG_WALK").is_ok() {
                match &rp {
                    None => eprintln!("walk: path {} repair None", path.len()),
                    Some(q) => {
                        let worst = q.iter().map(|f| {
                            let p = [pm.positions[f[0] as usize], pm.positions[f[1] as usize], pm.positions[f[2] as usize], pm.positions[f[3] as usize]];
                            super::extract::quad_quality(p, guard.map(|g| g.max_fold_deg).unwrap_or(180.0))
                        }).fold(1.0f64, f64::min);
                        eprintln!("walk: path {} worst quality {worst:.3}", path.len());
                    }
                }
            }
            let keeps_lines = |q: &Vec<Vec<u32>>| -> bool {
                let Some(k) = keep else { return true };
                let ne: std::collections::HashSet<(u32, u32)> = q.iter().flat_map(|f| (0..f.len()).map(move |i| ekey(f[i], f[(i + 1) % f.len()]))).collect();
                path.iter().all(|&g| {
                    let f = &pm.faces[g as usize];
                    (0..f.len()).all(|i| {
                        let e = ekey(f[i], f[(i + 1) % f.len()]);
                        !k(e.0, e.1) || ne.contains(&e)
                    })
                })
            };
            if let Some(newq) = rp.filter(ok_quads).filter(keeps_lines) {
                let mut old: Vec<usize> = path.iter().map(|&g| g as usize).collect();
                old.sort_unstable();
                old.dedup();
                // the new quads go after every kept face (as below)
                let nf = pm.faces.len();
                let new: Vec<(usize, Vec<u32>)> = newq.iter().enumerate().map(|(i, f)| (nf + i, f.clone())).collect();
                let tables = tables.get_or_insert_with(|| super::lod::StepTables::new(pm));
                let c_pm = tables.counts();
                let mut work = 0;
                let c_cand = tables.counts_after(pm, &old, &new, &HashMap::new(), &mut work);
                WALK_CANDIDATES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                WALK_CHECK_FACES.fetch_add(work, std::sync::atomic::Ordering::Relaxed);
                let build = || {
                    let mut faces: Vec<Vec<u32>> = pm.faces.iter().enumerate().filter(|(i, _)| !path.contains(&(*i as u32))).map(|(_, f)| f.clone()).collect();
                    faces.extend(newq.iter().cloned());
                    faces
                };
                debug_assert_eq!(c_cand, super::lod::StepCounts::of_check(&PolyMesh { positions: pm.positions.clone(), faces: build() }.check()), "walk: fast defect count");
                debug_assert_eq!(c_pm, super::lod::StepCounts::of_check(&pm.check()));
                if c_cand.keeps_topology(c_pm) {
                    pm.faces = build();
                    pairs += 1;
                    tried_all = false;
                    break; // indices changed: rebuild
                }
            }
            failed += 1;
            skip.insert(t0);
        }
    }
    (pairs, failed)
}

/// Tangential relaxation (umbrella over the polygon neighbours), projected onto the surface; vertices with flag >= 1
/// (snapped to a crease or corner) stay.
pub fn relax(pm: &mut PolyMesh, flags: &[u8], bvh: &Bvh, iters: usize, step: f64) {
    relax_with(pm, flags, bvh, iters, step, false)
}

/// Mean edge length of a polygon mesh (0 when it has no edges).
fn mean_edge(pm: &PolyMesh) -> f64 {
    let ef = pm.edge_faces();
    if ef.is_empty() {
        return 0.0;
    }
    let mut keys: Vec<&(u32, u32)> = ef.keys().collect();
    keys.sort_unstable();
    keys.iter().map(|&&(a, b)| dist(pm.positions[a as usize], pm.positions[b as usize])).sum::<f64>() / keys.len() as f64
}

/// `relax`; with `oriented` (FYM-Q7) each vertex is projected onto the sheet its vertex normal faces
/// (`extract::sheet_closest`, radius 2 mean edges) instead of the nearest point.
pub fn relax_with(pm: &mut PolyMesh, flags: &[u8], bvh: &Bvh, iters: usize, step: f64, oriented: bool) {
    let radius = if oriented { 2.0 * mean_edge(pm) } else { 0.0 };
    let ef = pm.edge_faces();
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); pm.positions.len()];
    let mut boundary = vec![false; pm.positions.len()];
    for (&(a, b), fs) in &ef {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
        if fs.len() != 2 {
            boundary[a as usize] = true;
            boundary[b as usize] = true;
        }
    }
    for _ in 0..iters {
        let vn = {
            let tm = pm.triangulate();
            super::posfield::vertex_normals(&tm)
        };
        let old = pm.positions.clone();
        for v in 0..old.len() {
            if flags.get(v).copied().unwrap_or(0) >= 1 || boundary[v] || nb[v].is_empty() {
                continue;
            }
            let mut c = [0.0; 3];
            for &u in &nb[v] {
                c = add(c, old[u as usize]);
            }
            let c = scale(c, 1.0 / nb[v].len() as f64);
            let d = sub(c, old[v]);
            let n = vn[v];
            let dt = sub(d, scale(n, dot(n, d)));
            let p = add(old[v], scale(dt, step));
            pm.positions[v] = if oriented {
                super::extract::sheet_closest(bvh, p, n, radius).unwrap_or(p)
            } else {
                bvh.closest(p).map(|h| h.point).unwrap_or(p)
            };
        }
    }
}

pub fn cleanup(pm: &mut PolyMesh, flags: &mut [u8], bvh: &Bvh, relax_iters: usize) -> CleanupStats {
    cleanup_with(pm, flags, bvh, relax_iters, false)
}

/// `cleanup`; `oriented` (FYM-Q7, `extract.oriented_projection`): the relaxation projects onto the vertex's own sheet.
pub fn cleanup_with(pm: &mut PolyMesh, flags: &mut [u8], bvh: &Bvh, relax_iters: usize, oriented: bool) -> CleanupStats {
    let mut st = CleanupStats { doublets: remove_doublets(pm, flags), ..Default::default() };
    if relax_iters > 0 {
        // relaxation must not fold anything: vertices of faces that turn (> 60 deg) go back
        let before = pm.clone();
        relax_with(pm, flags, bvh, relax_iters, 0.5, oriented);
        for _ in 0..8 {
            let mut any = false;
            for f in 0..pm.faces.len() {
                let (a, b) = (normalize(pm.face_normal_raw(f)), normalize(before.face_normal_raw(f)));
                if dot(a, b) < 0.5 {
                    for &v in &pm.faces[f].clone() {
                        if pm.positions[v as usize] != before.positions[v as usize] {
                            pm.positions[v as usize] = before.positions[v as usize];
                            any = true;
                            st.relax_reverted += 1;
                        }
                    }
                }
            }
            if !any {
                break;
            }
        }
        st.relax_iters = relax_iters;
    }
    st.tris_left = pm.n_tris();
    st
}

/// Faces (triangulated) whose normal points against the reference's at the centroid's nearest point.
/// With `sheet` = Some(radius) (FYM-Q7) the reference normal is read on the sheet the face's vertex normals face
/// (`extract::closest_on_sheet`), so a face over a thin wall is not compared with the wall's far side.
fn inverted_faces(pm: &PolyMesh, reference: &Bvh, ref_mesh: &crate::mesh::TriMesh, sheet: Option<f64>) -> Vec<usize> {
    let (tm, map) = pm.triangulate_with_map();
    let vn = if sheet.is_some() { super::posfield::vertex_normals(&tm) } else { Vec::new() };
    let mut out: Vec<usize> = (0..tm.n_faces())
        .filter(|&f| {
            let (a, b, c) = tm.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            if let Some(r) = sheet {
                let t = tm.triangles[f];
                let hint = add(add(vn[t[0] as usize], vn[t[1] as usize]), vn[t[2] as usize]);
                return super::extract::closest_on_sheet(ref_mesh, reference, cen, hint, r).map(|h| dot(tm.face_normal(f), h.1) < 0.0).unwrap_or(false);
            }
            reference.closest(cen).map(|h| dot(tm.face_normal(f), ref_mesh.face_normal(h.prim as usize)) < 0.0).unwrap_or(false)
        })
        .map(|f| map[f] as usize)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Untangle inverted faces against the reference: umbrella smoothing of their vertices (and rings), projected onto the
/// reference; kept only while the inverted count goes down. Returns (before, after).
pub fn untangle_against(pm: &mut PolyMesh, reference: &Bvh, ref_mesh: &crate::mesh::TriMesh, iters: usize) -> (usize, usize) {
    untangle_against_with(pm, reference, ref_mesh, iters, false)
}

/// `untangle_against`; `oriented` (FYM-Q7): the inversion test and the projection use the vertex's own sheet
/// (radius 2 mean edges).
pub fn untangle_against_with(pm: &mut PolyMesh, reference: &Bvh, ref_mesh: &crate::mesh::TriMesh, iters: usize, oriented: bool) -> (usize, usize) {
    let sheet = if oriented { Some(2.0 * mean_edge(pm)) } else { None };
    let before = inverted_faces(pm, reference, ref_mesh, sheet).len();
    let mut best = before;
    let ef = pm.edge_faces();
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); pm.positions.len()];
    for &(a, b) in ef.keys() {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    for _ in 0..iters {
        let bad = inverted_faces(pm, reference, ref_mesh, sheet);
        if bad.is_empty() {
            break;
        }
        let mut movers: Vec<u32> = Vec::new();
        for &f in &bad {
            for &v in &pm.faces[f] {
                movers.push(v);
                movers.extend(nb[v as usize].iter().copied());
            }
        }
        movers.sort_unstable();
        movers.dedup();
        let old = pm.positions.clone();
        let vn = if sheet.is_some() { super::posfield::vertex_normals(&pm.triangulate()) } else { Vec::new() };
        for &v in &movers {
            if nb[v as usize].is_empty() {
                continue;
            }
            let mut c = [0.0; 3];
            for &u in &nb[v as usize] {
                c = add(c, old[u as usize]);
            }
            let c = scale(c, 1.0 / nb[v as usize].len() as f64);
            pm.positions[v as usize] = match sheet {
                Some(r) => super::extract::sheet_closest(reference, c, vn[v as usize], r).unwrap_or(c),
                None => reference.closest(c).map(|h| h.point).unwrap_or(c),
            };
        }
        let n = inverted_faces(pm, reference, ref_mesh, sheet).len();
        if n >= best {
            pm.positions = old;
            break;
        }
        best = n;
    }
    (before, best)
}

/// Remove faces on non-manifold / inconsistent edges (smallest first) until every edge is clean, then close the new
/// holes (ear-clipped triangles; no new vertices). Original boundary edges stay open. Returns faces removed.
pub fn repair_nonmanifold(pm: &mut PolyMesh) -> usize {
    split_double_diagonal_quads(pm);
    let bnd0: std::collections::HashSet<(u32, u32)> = pm.edge_faces().into_iter().filter(|(_, f)| f.len() == 1).map(|(e, _)| e).collect();
    let mut removed = 0;
    for _ in 0..20 {
        let ef = pm.edge_faces();
        let mut directed: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (fi, f) in pm.faces.iter().enumerate() {
            for i in 0..f.len() {
                directed.entry((f[i], f[(i + 1) % f.len()])).or_default().push(fi as u32);
            }
        }
        let mut kill: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for fs in ef.values() {
            if fs.len() > 2 {
                let mut v: Vec<u32> = fs.iter().map(|x| x.0).collect();
                v.sort_by(|a, b| norm(pm.face_normal_raw(*a as usize)).total_cmp(&norm(pm.face_normal_raw(*b as usize))));
                kill.extend(v.into_iter().take(fs.len() - 2));
            }
        }
        for fs in directed.values() {
            if fs.len() > 1 {
                let mut v = fs.clone();
                v.sort_by(|a, b| norm(pm.face_normal_raw(*a as usize)).total_cmp(&norm(pm.face_normal_raw(*b as usize))));
                kill.extend(v.into_iter().take(fs.len() - 1));
            }
        }
        for (fi, f) in pm.faces.iter().enumerate() {
            let mut s = f.clone();
            s.sort_unstable();
            s.dedup();
            if s.len() < f.len() {
                kill.insert(fi as u32);
            }
        }
        if kill.is_empty() {
            break;
        }
        removed += kill.len();
        pm.faces = pm.faces.iter().enumerate().filter(|(i, _)| !kill.contains(&(*i as u32))).map(|(_, f)| f.clone()).collect();
    }
    // close new holes: walk new boundary edges into loops, ear-clip by fan from the loop's first vertex
    let ef = pm.edge_faces();
    let mut next: HashMap<u32, u32> = HashMap::new();
    for (e, fs) in &ef {
        if fs.len() == 1 && !bnd0.contains(e) {
            let (f, i) = fs[0];
            let fv = &pm.faces[f as usize];
            let (a, b) = (fv[i as usize], fv[(i as usize + 1) % fv.len()]);
            next.insert(b, a); // the hole runs opposite to the face
        }
    }
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut keys: Vec<u32> = next.keys().copied().collect();
    keys.sort_unstable();
    for s in keys {
        if seen.contains(&s) {
            continue;
        }
        let mut lp = vec![s];
        seen.insert(s);
        let mut c = next[&s];
        let mut ok = true;
        while c != s {
            if !seen.insert(c) || lp.len() > 64 {
                ok = false;
                break;
            }
            lp.push(c);
            match next.get(&c) {
                Some(&n) => c = n,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || lp.len() < 3 {
            continue;
        }
        for k in 1..lp.len() - 1 {
            pm.faces.push(vec![lp[0], lp[k], lp[k + 1]]);
        }
    }
    removed
}

/// FYM-Q7b: a short-edge merge is taken when the defect count does not grow AND no topological defect the watertight
/// rule reads grows (non-manifold or inconsistent edges, of the polygons or of their triangulation, boundary edges).
/// Before, only the total counted: a merge of two coincident vertices whose common neighbours violate the link
/// condition traded its zero-area faces (degenerate, harmless for the watertight rule) for a non-manifold edge and two
/// inconsistent edges (the scan squirrel at 2,500 quads with FYM-Q7: exit 3).
pub(crate) fn check_total(c: &super::poly::PolyCheck) -> usize {
    c.nonmanifold_edges + c.inconsistent_edges + c.degenerate_faces + c.pinch_vertices + c.degenerate_tris + c.tri_nonmanifold_edges + c.duplicate_faces
}

pub(crate) fn keeps_topology_check(a: &super::poly::PolyCheck, b: &super::poly::PolyCheck) -> bool {
    check_total(a) <= check_total(b)
        && a.nonmanifold_edges <= b.nonmanifold_edges
        && a.inconsistent_edges <= b.inconsistent_edges
        && a.tri_nonmanifold_edges <= b.tri_nonmanifold_edges
        && a.boundary_edges <= b.boundary_edges
}

fn merge_keeps_topology(next: &PolyMesh, cur: &PolyMesh) -> bool {
    keeps_topology_check(&next.check(), &cur.check())
}

/// Merge the two ends of every edge shorter than `tol` (and of coincident vertices that share a face), so no
/// triangle of the output has zero area after the project's 1 um weld. Returns merges done.
pub fn collapse_short_edges(pm: &mut PolyMesh, tol: f64) -> usize {
    let n = merge_or_nudge(pm, tol, true);
    n + separate_face_sharing(pm, tol)
}

/// `collapse_short_edges` without its moves: a refused merge is skipped and nothing is separated, so no vertex moves. For
/// a `tol` far above the weld distance, where a nudge of 10 x `tol` would leave the surface. Returns merges done.
pub(crate) fn merge_short_edges(pm: &mut PolyMesh, tol: f64) -> usize {
    merge_or_nudge(pm, tol, false)
}

fn merge_or_nudge(pm: &mut PolyMesh, tol: f64, nudge: bool) -> usize {
    let mut n = 0;
    let max_steps = pm.positions.len().saturating_mul(2).max(10);
    let mut nudged: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
    for step in 0..max_steps {
        let mut cand: Vec<(f64, u32, u32)> = Vec::new();
        for f in &pm.faces {
            for i in 0..f.len() {
                for j in i + 1..f.len() {
                    let (a, b) = (f[i], f[j]);
                    let d = dist(pm.positions[a as usize], pm.positions[b as usize]);
                    if d < tol {
                        cand.push((d, a.min(b), a.max(b)));
                    }
                }
            }
        }
        cand.sort_by(|x, y| x.partial_cmp(y).unwrap());
        cand.dedup();
        if cand.is_empty() {
            break;
        }
        let mut any = false;
        for (_, a, b) in cand {
            let faces: Vec<Vec<u32>> = pm
                .faces
                .iter()
                .filter_map(|f| {
                    let mut g: Vec<u32> = f.iter().map(|&v| if v == b { a } else { v }).collect();
                    g.dedup();
                    if g.len() > 1 && g[0] == *g.last().unwrap() {
                        g.pop();
                    }
                    if g.len() < 3 {
                        None
                    } else {
                        Some(g)
                    }
                })
                .collect();
            let cand_pm = PolyMesh { positions: pm.positions.clone(), faces };
            if merge_keeps_topology(&cand_pm, pm) {
                pm.faces = cand_pm.faces;
                n += 1;
                any = true;
                break; // positions of other candidates may now be stale: rescan
            }
            if !nudge || (step >= 10 && nudged.contains(&(a, b))) {
                continue;
            }
            // refused: nudge b toward the centroid of its face neighbours (other than a) by 10 x tol
            let mut c = [0.0; 3];
            let mut k = 0.0;
            for f in &pm.faces {
                if let Some(i) = f.iter().position(|&v| v == b) {
                    for w in [f[(i + 1) % f.len()], f[(i + f.len() - 1) % f.len()]] {
                        if w != a {
                            c = add(c, pm.positions[w as usize]);
                            k += 1.0;
                        }
                    }
                }
            }
            if k > 0.0 {
                let c = scale(c, 1.0 / k);
                let mut d = normalize(sub(c, pm.positions[b as usize]));
                if step >= 10 && d == [0.0; 3] {
                    d = normalize(sub(pm.positions[b as usize], pm.positions[a as usize]));
                    if d == [0.0; 3] {
                        d = [1.0, 0.0, 0.0];
                    }
                }
                pm.positions[b as usize] = add(pm.positions[b as usize], scale(d, 10.0 * tol));
                nudged.insert((a, b));
                n += 1;
                any = true;
                break;
            }
        }
        if !any {
            break;
        }
    }
    n
}

/// FYM-Q7b: the last pass of `collapse_short_edges`. Two vertices that share a face and are still closer than `tol`
/// after the loop (their merge refused, their nudge undone by a later nudge of the partner: in a knot of three
/// coincident vertices two of them have the same face neighbours and move toward the same centroid; from step 10 on a
/// pair nudged once is skipped) end with f32-equal positions, and the output's weld turns them into non-manifold edges
/// (exit 3 on the scan squirrel at 10,000 quads and the cleaned buddha at 50,000 triangles, main and FYM-Q7 alike).
/// Each such pair: the larger index moves toward the centroid of its face neighbours that are not within `tol` of it
/// (along the pair's difference when that centroid is on it, else +x), by the first of 10, 20, 40, 80, 160 x `tol`
/// that leaves it at least `tol` from every vertex it shares a face with. At most 4 rounds. Returns moves.
pub fn separate_face_sharing(pm: &mut PolyMesh, tol: f64) -> usize {
    if !(tol > 0.0 && tol.is_finite()) {
        return 0;
    }
    let mut moved = 0;
    for _ in 0..4 {
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for f in &pm.faces {
            for i in 0..f.len() {
                for j in i + 1..f.len() {
                    let (a, b) = (f[i].min(f[j]), f[i].max(f[j]));
                    if a != b && dist(pm.positions[a as usize], pm.positions[b as usize]) < tol {
                        pairs.push((a, b));
                    }
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        if pairs.is_empty() {
            break;
        }
        for (a, b) in pairs {
            let (pa, pb) = (pm.positions[a as usize], pm.positions[b as usize]);
            if dist(pa, pb) >= tol {
                continue;
            }
            let mut c = [0.0; 3];
            let mut k = 0.0;
            for f in &pm.faces {
                if let Some(i) = f.iter().position(|&v| v == b) {
                    for w in [f[(i + 1) % f.len()], f[(i + f.len() - 1) % f.len()]] {
                        if dist(pm.positions[w as usize], pb) >= tol {
                            c = add(c, pm.positions[w as usize]);
                            k += 1.0;
                        }
                    }
                }
            }
            let mut d = if k > 0.0 { normalize(sub(scale(c, 1.0 / k), pb)) } else { [0.0; 3] };
            if d == [0.0; 3] {
                d = normalize(sub(pb, pa));
            }
            if d == [0.0; 3] {
                d = [1.0, 0.0, 0.0];
            }
            // the first step that leaves b at least `tol` from every vertex it shares a face with: in a knot of three
            // the centroid direction can point straight at the third vertex (scan squirrel 20,000: 10 x tol landed b
            // on it, then back on the first, every round)
            let ring: Vec<u32> = pm.faces.iter().filter(|f| f.contains(&b)).flat_map(|f| f.iter().copied()).filter(|&w| w != b).collect();
            let mut q = pb;
            for m in [10.0, 20.0, 40.0, 80.0, 160.0] {
                q = add(pb, scale(d, m * tol));
                if ring.iter().all(|&w| dist(pm.positions[w as usize], q) >= tol) {
                    break;
                }
            }
            pm.positions[b as usize] = q;
            moved += 1;
        }
    }
    moved
}

/// A vertex this far outside its own source part (share of that part's diagonal) was pulled out, not merely rounded off
/// a sharp edge (measured on the cylinder fixtures: up to 0.026 of the diagonal).
const PART_OVERSHOOT_REL: f64 = 0.05;

/// Pull back the vertices a pass threw off the input: a vertex more than `slack` outside the bounding box of `high` AND
/// more than [`PART_OVERSHOOT_REL`] outside the box of the part (vertex-connected) nearest to it goes to the box of
/// `high` widened by `slack`. Returns how many moved; nothing is computed when no vertex is past that box.
pub fn clamp_to_box(pm: &mut PolyMesh, high: &TriMesh, slack: f64) -> usize {
    let (lo, hi) = high.bbox();
    // a hair inside the slack: a reader that sums the diagonal in another order still finds the vertex within it
    let slack = slack * (1.0 - 1e-9);
    let held = |p: V3| [0, 1, 2].map(|k| p[k].clamp(lo[k] - slack, hi[k] + slack));
    let mut out: Vec<u32> = pm.faces.iter().flatten().copied().filter(|&v| held(pm.positions[v as usize]) != pm.positions[v as usize]).collect();
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        return 0;
    }
    let w = crate::watertight::position_welded(high);
    let (lab, sizes) = crate::edges::face_components_by_vertex(&w.triangles, w.n_verts(), |_| true);
    let mut boxes = vec![([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]); sizes.len()];
    for (f, t) in w.triangles.iter().enumerate() {
        let b = &mut boxes[lab[f] as usize];
        for &v in t {
            let p = w.positions[v as usize];
            for k in 0..3 {
                b.0[k] = b.0[k].min(p[k]);
                b.1[k] = b.1[k].max(p[k]);
            }
        }
    }
    let bvh = crate::bvh::Bvh::from_mesh(&w);
    let mut n = 0;
    for v in out {
        let p = pm.positions[v as usize];
        let Some(h) = bvh.closest(p) else { continue };
        let (plo, phi) = boxes[lab[h.prim as usize] as usize];
        let limit = PART_OVERSHOOT_REL * crate::math::dist(plo, phi);
        if (0..3).any(|k| p[k] < plo[k] - limit || p[k] > phi[k] + limit) {
            pm.positions[v as usize] = held(p);
            n += 1;
        }
    }
    n
}

/// Vertices closer than `tol` that share no face (two sheets projected onto one point of a thin part) are pushed
/// apart along their own vertex normals (outward, `tol` each), so a weld at the project's 10 um grid cannot join them.
/// Returns the vertices moved.
pub fn separate_coincident(pm: &mut PolyMesh, tol: f64) -> usize {
    if !(tol > 0.0 && tol.is_finite()) {
        return 0;
    }
    let vf = pm.vertex_faces();
    let vn = super::posfield::vertex_normals(&pm.triangulate());
    let cell = |p: V3| -> (i64, i64, i64) { ((p[0] / tol).floor() as i64, (p[1] / tol).floor() as i64, (p[2] / tol).floor() as i64) };
    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
    for (v, p) in pm.positions.iter().enumerate() {
        if !vf[v].is_empty() {
            grid.entry(cell(*p)).or_default().push(v as u32);
        }
    }
    let mut moved = std::collections::HashSet::new();
    for (v, p) in pm.positions.clone().iter().enumerate() {
        if vf[v].is_empty() {
            continue;
        }
        let c = cell(*p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let (Some(cx), Some(cy), Some(cz)) = (c.0.checked_add(dx), c.1.checked_add(dy), c.2.checked_add(dz)) else {
                        continue;
                    };
                    if let Some(l) = grid.get(&(cx, cy, cz)) {
                        for &u in l {
                            if u as usize <= v || dist(*p, pm.positions[u as usize]) >= tol {
                                continue;
                            }
                            if vf[v].iter().any(|f| vf[u as usize].contains(f)) {
                                continue;
                            }
                            moved.insert(v as u32);
                            moved.insert(u);
                        }
                    }
                }
            }
        }
    }
    for &v in &moved {
        let n = vn[v as usize];
        pm.positions[v as usize] = add(pm.positions[v as usize], scale(n, 2.0 * tol));
    }
    moved.len()
}

/// Quads whose two diagonals are both already occupied in the triangulation (either existing polygon edges or
/// diagonals claimed by earlier quads / ngons during `PolyMesh::triangulate_with_map`: every triangulation would
/// duplicate an edge -> `c0_nonmanifold`; V-FYMESHER-M3 cooler LOD1, FYM-D4v `gso-squirrel` @5000) are split into 4
/// triangles around a new centre vertex. Returns quads split.
pub fn split_double_diagonal_quads(pm: &mut PolyMesh) -> usize {
    let mut used: std::collections::HashSet<(u32, u32)> = pm.edge_faces().keys().copied().collect();
    let mut out = Vec::new();
    let mut n = 0;
    let faces = std::mem::take(&mut pm.faces);
    for f in faces {
        if f.len() == 4 {
            let dk = |d: usize| if d == 0 { ekey(f[0], f[2]) } else { ekey(f[1], f[3]) };
            if used.contains(&dk(0)) && used.contains(&dk(1)) {
                let c = scale(
                    add(
                        add(pm.positions[f[0] as usize], pm.positions[f[1] as usize]),
                        add(pm.positions[f[2] as usize], pm.positions[f[3] as usize]),
                    ),
                    0.25,
                );
                let ci = pm.positions.len() as u32;
                pm.positions.push(c);
                for i in 0..4 {
                    out.push(vec![f[i], f[(i + 1) % 4], ci]);
                }
                n += 1;
            } else {
                let pref = pm.quad_diagonal(&f);
                let d = if used.contains(&dk(pref)) && !used.contains(&dk(1 - pref)) { 1 - pref } else { pref };
                used.insert(dk(d));
                out.push(f);
            }
        } else {
            if f.len() > 4 {
                for k in 2..f.len() - 1 {
                    used.insert(ekey(f[0], f[k]));
                }
            }
            out.push(f);
        }
    }
    pm.faces = out;
    n
}

#[cfg(test)]
mod polish19_tests {
    use super::*;

    /// FYM-POLISH19: a non-finite position made a face normal NaN, and the smallest-first sort of the faces on a
    /// non-manifold edge unwrapped `partial_cmp` (panic). It must now repair without panicking.
    #[test]
    fn repair_nonmanifold_survives_nan_positions() {
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [f64::NAN, 0.0, 1.0]];
        // three triangles on the edge (0, 1); the third has a NaN apex
        let faces = vec![vec![0, 1, 2], vec![1, 0, 3], vec![0, 1, 4], vec![0, 1, 5]];
        let mut pm = PolyMesh { positions, faces };
        let removed = repair_nonmanifold(&mut pm);
        assert!(removed >= 1, "faces on the over-used edge must be removed, removed {removed}");
    }
}
