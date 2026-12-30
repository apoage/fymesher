//! FYM-A13: what a decimation floor is made of (diagnostics only; opt-in `attributes.diagnose_floor`).
//!
//! For a mesh (the decimator's index topology, i.e. after `clean.t210`'s non-manifold cut) this counts per
//! edge-connected component the Euler characteristic `chi = V - E + F`, the boundary loops `b` and the genus
//! `g = (2 - chi - b) / 2` (orientable surface classification), and sums a LOWER BOUND on the faces any edge-collapse
//! decimation can reach without changing that topology: a closed component of genus `g` needs at least
//! `F = 2 V_min - 4 + 4 g` faces with `V_min = ceil((7 + sqrt(1 + 48 g)) / 2)` (Heawood bound, attained by the minimal
//! triangulations of Jungerman and Ringel (1980), except `g = 2`: 10 vertices; `V_min = 4` for the sphere); a component with boundary loops at
//! least `max(1, 4 g + 2 (b - 1))` (a weak bound). It also welds equal positions to show what the cut separated
//! (`welded_nonmanifold_edges` = edges where cut sheets touch again) and counts UV charts of `uv0`.
use crate::edges::EdgeTable;
use crate::mesh::TriMesh;
use serde::Serialize;
use std::collections::HashMap;

/// Topology + chart counts of one mesh (see the module doc).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct FloorStats {
    /// Faces.
    pub faces: usize,
    /// Edges (index topology).
    pub edges: usize,
    /// Edge-connected components (index topology).
    pub components: usize,
    /// Components without a boundary edge.
    pub closed_components: usize,
    /// `V - E + F` over the mesh (vertices used by a face).
    pub euler: i64,
    /// Boundary loops (connected chains of one-face edges).
    pub boundary_loops: usize,
    /// Edges with three or more faces (index topology).
    pub nonmanifold_edges: usize,
    /// Sum of the per-component genus `(2 - chi_c - b_c) / 2` (handles + tunnels).
    pub genus_sum: i64,
    /// The largest per-component genus.
    pub genus_max: i64,
    /// Components with genus > 0.
    pub components_with_handles: usize,
    /// Lower bound on the faces of any triangulation with the same per-component topology (module doc).
    pub topo_floor_faces: usize,
    /// Components after welding bitwise-equal positions.
    pub welded_components: usize,
    /// Edges with three or more faces after welding bitwise-equal positions (cut sheets that touch).
    pub welded_nonmanifold_edges: usize,
    /// UV charts of `uv0` (faces joined across a two-face edge whose two endpoints carry equal UVs within `uv_eps` on
    /// both sides); 0 without `uv0`.
    pub charts: usize,
    /// Edges that are not inside one chart (chart borders, boundary and non-manifold edges); 0 without `uv0`.
    pub chart_border_edges: usize,
    /// Vertices whose faces form two or more fans (joined only through the vertex or a non-manifold edge).
    pub pinch_vertices: usize,
    /// Sheets: edge-connected components after every vertex is split per face fan (what the surface is made of).
    pub sheets: usize,
    /// Sheets without a boundary edge.
    pub sheets_closed: usize,
    /// Sum of the per-sheet genus.
    pub sheet_genus_sum: i64,
    /// Lower bound on the faces of the sheets (same rule as `topo_floor_faces`, per sheet).
    pub sheet_floor_faces: usize,
    /// Edges whose collapse fails the link condition (the endpoints share a neighbour that is not the third vertex of a
    /// face on the edge, or the edge has more than two faces).
    pub link_fail_edges: usize,
    /// Of those, edges with an endpoint that is a pinch vertex or lies on a non-manifold edge.
    pub link_fail_at_pinch: usize,
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        let nx = p[p[x as usize] as usize];
        p[x as usize] = nx;
        x = nx;
    }
    x
}

fn union(p: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(p, a), find(p, b));
    if ra != rb {
        p[ra.max(rb) as usize] = ra.min(rb);
    }
}

/// Minimum faces of a triangulated closed orientable surface of genus `g` (module doc).
pub fn closed_floor_faces(g: i64) -> usize {
    if g <= 0 {
        return 4;
    }
    // Jungerman and Ringel (1980): the Heawood bound is attained for every orientable genus except g = 2 (10 vertices)
    let vmin = if g == 2 { 10 } else { ((7.0 + (1.0 + 48.0 * g as f64).sqrt()) / 2.0).ceil() as i64 };
    (2 * vmin - 4 + 4 * g) as usize
}

/// `m` with every vertex split per face fan (corners joined across two-face edges), and the fan count of each vertex
/// of `m` (0 for unused vertices).
pub fn split_fans(m: &TriMesh) -> (TriMesh, Vec<u32>) {
    let nf = m.n_faces();
    let et = EdgeTable::build(&m.triangles);
    let mut cp: Vec<u32> = (0..3 * nf as u32).collect();
    let corner = |f: usize, v: u32| -> u32 { (3 * f + m.triangles[f].iter().position(|&x| x == v).unwrap_or(0)) as u32 };
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() != 2 {
            continue;
        }
        let (a, b) = crate::edges::unkey(et.keys[e]);
        let (f, g) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
        union(&mut cp, corner(f, a), corner(g, a));
        union(&mut cp, corner(f, b), corner(g, b));
    }
    let mut id: HashMap<u32, u32> = HashMap::new();
    let mut pos = Vec::new();
    let mut fans = vec![0u32; m.n_verts()];
    let mut tris = Vec::with_capacity(nf);
    for (f, t) in m.triangles.iter().enumerate() {
        let mut nt = [0u32; 3];
        for k in 0..3 {
            let r = find(&mut cp, (3 * f + k) as u32);
            let n = id.len() as u32;
            nt[k] = *id.entry(r).or_insert_with(|| {
                pos.push(m.positions[t[k] as usize]);
                fans[t[k] as usize] += 1;
                n
            });
        }
        tris.push(nt);
    }
    (TriMesh::new(pos, tris), fans)
}

/// Per-component topology of `m`: (components, closed, euler, loops, genus sum, genus max, with handles, floor faces).
fn components_topology(m: &TriMesh, et: &EdgeTable) -> (usize, usize, i64, usize, i64, i64, usize, usize) {
    let (nf, nv) = (m.n_faces(), m.n_verts());
    let mut fp: Vec<u32> = (0..nf as u32).collect();
    // Corners joined across two-face edges (face fans), so boundary loops split at pinch vertices and never merge
    // across distinct edge-connected components that share a pinch vertex.
    let mut cp: Vec<u32> = (0..3 * nf as u32).collect();
    let corner = |f: usize, v: u32| -> u32 { (3 * f + m.triangles[f].iter().position(|&x| x == v).unwrap_or(0)) as u32 };
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() >= 2 {
            for w in inc.windows(2) {
                union(&mut fp, w[0] >> 2, w[1] >> 2);
            }
            if inc.len() == 2 {
                let (a, b) = crate::edges::unkey(et.keys[e]);
                let (f, g) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
                union(&mut cp, corner(f, a), corner(g, a));
                union(&mut cp, corner(f, b), corner(g, b));
            }
        }
    }
    let mut comp_of: HashMap<u32, usize> = HashMap::new();
    for f in 0..nf as u32 {
        let r = find(&mut fp, f);
        let k = comp_of.len();
        comp_of.entry(r).or_insert(k);
    }
    let nc = comp_of.len();
    let face_comp: Vec<usize> = (0..nf as u32).map(|f| comp_of[&find(&mut fp, f)]).collect();
    let (mut cf, mut ce, mut cv, mut cb) = (vec![0i64; nc], vec![0i64; nc], vec![0i64; nc], vec![0i64; nc]);
    let mut comp_faces: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut used_v = vec![false; nv];
    for (f, t) in m.triangles.iter().enumerate() {
        let c = face_comp[f];
        cf[c] += 1;
        comp_faces[c].push(f);
        for &v in t {
            used_v[v as usize] = true;
        }
    }
    let mut stamp = vec![0usize; nv];
    for (c, fs) in comp_faces.iter().enumerate() {
        let tag = c + 1;
        for &f in fs {
            for &v in &m.triangles[f] {
                if stamp[v as usize] != tag {
                    stamp[v as usize] = tag;
                    cv[c] += 1;
                }
            }
        }
    }
    for e in 0..et.len() {
        ce[face_comp[(et.incidences(e)[0] >> 2) as usize]] += 1;
    }
    let mut bnd_fan: Vec<u32> = (0..3 * nf as u32).collect();
    let mut on_bnd_fan = vec![false; 3 * nf];
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() == 1 {
            let f = (inc[0] >> 2) as usize;
            let (a, b) = crate::edges::unkey(et.keys[e]);
            let fa = find(&mut cp, corner(f, a));
            let fb = find(&mut cp, corner(f, b));
            union(&mut bnd_fan, fa, fb);
            on_bnd_fan[fa as usize] = true;
            on_bnd_fan[fb as usize] = true;
        }
    }
    let mut loops = 0;
    let mut seen_loop = vec![false; 3 * nf];
    for (k, _) in on_bnd_fan.iter().enumerate().filter(|x| *x.1) {
        let r = find(&mut bnd_fan, k as u32) as usize;
        if !seen_loop[r] {
            seen_loop[r] = true;
            cb[face_comp[r / 3]] += 1;
            loops += 1;
        }
    }
    let euler = used_v.iter().filter(|&&u| u).count() as i64 - et.len() as i64 + nf as i64;
    let (mut closed, mut gsum, mut gmax, mut handles, mut floor) = (0, 0i64, 0i64, 0, 0usize);
    for c in 0..nc {
        let chi = cv[c] - ce[c] + cf[c];
        let g = ((2 - chi - cb[c]) / 2).max(0);
        gsum += g;
        gmax = gmax.max(g);
        if g > 0 {
            handles += 1;
        }
        if cb[c] == 0 {
            closed += 1;
            floor += closed_floor_faces(g);
        } else {
            floor += (4 * g + 2 * (cb[c] - 1)).max(1) as usize;
        }
    }
    (nc, closed, euler, loops, gsum, gmax, handles, floor)
}

/// [`FloorStats`] of `m`; `uv0` per corner (`3 * n_faces`) or empty.
pub fn floor_stats(m: &TriMesh, uv0: &[[f32; 2]], uv_eps: f32) -> FloorStats {
    let nf = m.n_faces();
    let nv = m.n_verts();
    let et = EdgeTable::build(&m.triangles);
    let mut s = FloorStats { faces: nf, edges: et.len(), ..Default::default() };
    for e in 0..et.len() {
        if et.incidences(e).len() > 2 {
            s.nonmanifold_edges += 1;
        }
    }
    (s.components, s.closed_components, s.euler, s.boundary_loops, s.genus_sum, s.genus_max, s.components_with_handles, s.topo_floor_faces) =
        components_topology(m, &et);
    // sheets: vertices split per face fan
    let (sm, fans) = split_fans(m);
    s.pinch_vertices = fans.iter().filter(|&&c| c > 1).count();
    let set = EdgeTable::build(&sm.triangles);
    let (sheets, sheets_closed, _, _, sg, _, _, sfloor) = components_topology(&sm, &set);
    (s.sheets, s.sheets_closed, s.sheet_genus_sum, s.sheet_floor_faces) = (sheets, sheets_closed, sg, sfloor);
    // link condition per edge (Dey et al. 1999 / Hoppe 1993): the endpoints' common neighbours are exactly the third
    // vertices of the edge's faces
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            nbr[a as usize].push(b);
            nbr[b as usize].push(a);
        }
    }
    for l in &mut nbr {
        l.sort_unstable();
        l.dedup();
    }
    let mut bad_v = vec![false; nv];
    for e in 0..et.len() {
        if et.incidences(e).len() > 2 {
            let (a, b) = crate::edges::unkey(et.keys[e]);
            bad_v[a as usize] = true;
            bad_v[b as usize] = true;
        }
    }
    for (b, &c) in bad_v.iter_mut().zip(&fans) {
        *b |= c > 1;
    }
    for e in 0..et.len() {
        let inc = et.incidences(e);
        let (a, b) = crate::edges::unkey(et.keys[e]);
        let fail = if inc.len() > 2 {
            true
        } else {
            let thirds: Vec<u32> = inc
                .iter()
                .map(|&i| {
                    let t = m.triangles[(i >> 2) as usize];
                    t.iter().copied().find(|&x| x != a && x != b).unwrap_or(a)
                })
                .collect();
            let (na, nb) = (&nbr[a as usize], &nbr[b as usize]);
            let (mut i, mut j, mut extra) = (0, 0, false);
            while i < na.len() && j < nb.len() {
                match na[i].cmp(&nb[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        if !thirds.contains(&na[i]) {
                            extra = true;
                            break;
                        }
                        i += 1;
                        j += 1;
                    }
                }
            }
            extra
        };
        if fail {
            s.link_fail_edges += 1;
            if bad_v[a as usize] || bad_v[b as usize] {
                s.link_fail_at_pinch += 1;
            }
        }
    }
    // welded view: bitwise-equal positions are one vertex
    let mut idx: HashMap<[u64; 3], u32> = HashMap::with_capacity(nv);
    let wid: Vec<u32> = m
        .positions
        .iter()
        .map(|p| {
            let k = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
            let n = idx.len() as u32;
            *idx.entry(k).or_insert(n)
        })
        .collect();
    let wt: Vec<[u32; 3]> = m.triangles.iter().map(|t| t.map(|v| wid[v as usize])).collect();
    let wet = EdgeTable::build(&wt);
    let mut wp: Vec<u32> = (0..nf as u32).collect();
    for e in 0..wet.len() {
        let inc = wet.incidences(e);
        if inc.len() > 2 {
            s.welded_nonmanifold_edges += 1;
        }
        for w in inc.windows(2) {
            union(&mut wp, w[0] >> 2, w[1] >> 2);
        }
    }
    s.welded_components = (0..nf as u32).filter(|&f| find(&mut wp, f) == f).count();
    // charts of uv0
    if uv0.len() == 3 * nf && nf > 0 {
        let mut cp: Vec<u32> = (0..nf as u32).collect();
        let corner = |f: usize, v: u32| -> [f32; 2] {
            let k = m.triangles[f].iter().position(|&x| x == v).unwrap_or(0);
            uv0[3 * f + k]
        };
        let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() <= uv_eps && (a[1] - b[1]).abs() <= uv_eps;
        for e in 0..et.len() {
            let inc = et.incidences(e);
            if inc.len() != 2 {
                s.chart_border_edges += 1;
                continue;
            }
            let (a, b) = crate::edges::unkey(et.keys[e]);
            let (f0, f1) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            if near(corner(f0, a), corner(f1, a)) && near(corner(f0, b), corner(f1, b)) {
                union(&mut cp, f0 as u32, f1 as u32);
            } else {
                s.chart_border_edges += 1;
            }
        }
        s.charts = (0..nf as u32).filter(|&f| find(&mut cp, f) == f).count();
    }
    s
}

/// FYM-A15: the face floor of a decimation that keeps a set of seam patches (see [`patch_floor`]).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct PatchFloor {
    /// Patches: faces joined across two-face edges that are not in the seam set.
    pub patches: usize,
    /// Sum over the patches' border loops of `max(3, locked vertices on the loop)` (capped at the loop's length).
    pub corners: usize,
    /// Lower bound on the faces of any triangulation that keeps every patch with its border loops and the locked
    /// vertices on them: per patch with `h > 0` border loops and genus `g`, `max(1, L - 4 + 4 g + 2 h)` (`L` = its
    /// corners; Euler's formula for a triangulated surface whose only vertices are `L` border vertices); a closed patch
    /// adds the closed-surface floor of its genus.
    pub floor_faces: usize,
}

/// FYM-A15: [`PatchFloor`] of `m` for the seam edges `seams` (sorted `(lo, hi)` pairs; mesh boundary and edges with more
/// than two faces are borders too) and the per-vertex lock mask `locked` (`n_verts` long, or empty = no locks).
///
/// Each patch is cut open on its own (corners joined only across its interior edges), so a patch that touches itself
/// along a seam or at a vertex is counted as the surface the decimator sees. `V - E + F = 2 - 2 g - h` with every
/// vertex on the border and `3 F = 2 E - L` gives `F = L - 4 + 4 g + 2 h`; a loop keeps at least 3 vertices.
pub fn patch_floor(m: &TriMesh, seams: &[(u32, u32)], locked: &[bool]) -> PatchFloor {
    let nf = m.n_faces();
    if nf == 0 {
        return PatchFloor::default();
    }
    let et = EdgeTable::build(&m.triangles);
    let is_seam = |a: u32, b: u32| seams.binary_search(&(a.min(b), a.max(b))).is_ok();
    let mut fp: Vec<u32> = (0..nf as u32).collect();
    let mut cp: Vec<u32> = (0..3 * nf as u32).collect();
    let corner = |f: usize, v: u32| -> u32 { (3 * f + m.triangles[f].iter().position(|&x| x == v).unwrap_or(0)) as u32 };
    let mut interior = vec![false; et.len()];
    for e in 0..et.len() {
        let inc = et.incidences(e);
        let (a, b) = crate::edges::unkey(et.keys[e]);
        if inc.len() == 2 && !is_seam(a, b) {
            interior[e] = true;
            let (f, g) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            union(&mut fp, f as u32, g as u32);
            union(&mut cp, corner(f, a), corner(g, a));
            union(&mut cp, corner(f, b), corner(g, b));
        }
    }
    let mut pid: HashMap<u32, usize> = HashMap::new();
    let face_patch: Vec<usize> = (0..nf as u32)
        .map(|f| {
            let r = find(&mut fp, f);
            let n = pid.len();
            *pid.entry(r).or_insert(n)
        })
        .collect();
    let np = pid.len();
    // per patch: F, interior edges, border half-edges, cut-open vertices (corner groups)
    let (mut pf, mut pe, mut pb, mut pv) = (vec![0i64; np], vec![0i64; np], vec![0i64; np], vec![0i64; np]);
    for &p in &face_patch {
        pf[p] += 1;
    }
    let mut lp: Vec<u32> = (0..3 * nf as u32).collect(); // border loops over corner groups
    let mut on_border = vec![false; 3 * nf];
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if interior[e] {
            pe[face_patch[(inc[0] >> 2) as usize]] += 1;
            continue;
        }
        let (a, b) = crate::edges::unkey(et.keys[e]);
        for &i in inc {
            let f = (i >> 2) as usize;
            pb[face_patch[f]] += 1;
            let (ga, gb) = (find(&mut cp, corner(f, a)), find(&mut cp, corner(f, b)));
            union(&mut lp, ga, gb);
            on_border[ga as usize] = true;
            on_border[gb as usize] = true;
        }
    }
    let mut lid: HashMap<u32, usize> = HashMap::new();
    let mut loop_patch: Vec<usize> = Vec::new();
    let mut loop_len: Vec<usize> = Vec::new();
    let mut loop_locked: Vec<usize> = Vec::new();
    for c in 0..3 * nf as u32 {
        if find(&mut cp, c) != c {
            continue;
        }
        let p = face_patch[c as usize / 3];
        pv[p] += 1;
        if !on_border[c as usize] {
            continue;
        }
        let r = find(&mut lp, c);
        let n = lid.len();
        let l = *lid.entry(r).or_insert(n);
        if l == loop_len.len() {
            loop_patch.push(p);
            loop_len.push(0);
            loop_locked.push(0);
        }
        loop_len[l] += 1;
        let v = m.triangles[c as usize / 3][c as usize % 3] as usize;
        if locked.get(v).copied().unwrap_or(false) {
            loop_locked[l] += 1;
        }
    }
    let (mut ph, mut pl) = (vec![0i64; np], vec![0i64; np]);
    let mut corners = 0usize;
    for ((&p, &len), &lk) in loop_patch.iter().zip(&loop_len).zip(&loop_locked) {
        let k = lk.max(3).min(len);
        corners += k;
        ph[p] += 1;
        pl[p] += k as i64;
    }
    let mut floor = 0usize;
    for (((&v, &e), &b), ((&f, &h), &l)) in pv.iter().zip(&pe).zip(&pb).zip(pf.iter().zip(&ph).zip(&pl)) {
        // E = interior edges + border half-edges (a border edge is one edge of the cut-open patch per side)
        let chi = v - (e + b) + f;
        let g = ((2 - chi - h) / 2).max(0);
        floor += if h == 0 { closed_floor_faces(g) } else { (l - 4 + 4 * g + 2 * h).max(1) as usize };
    }
    PatchFloor { patches: np, corners, floor_faces: floor }
}
