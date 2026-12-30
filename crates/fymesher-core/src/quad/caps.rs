//! Planar cap layout (M3 rework-1, V-FYMESHER-M3 MUST (M5)): a near-planar disk of the extracted mesh bounded by one
//! crease loop (the barrel's lids) is re-laid as one quad ring along the loop plus an inner k1 x k2 grid (4 valence-3
//! poles at the grid's corners), instead of the lattice + strip-walk soup the extraction leaves there.
//!
//! A cap: faces connected without crossing an edge whose faces fold by more than `crease_deg`, every face within
//! `planar_deg` of the region's mean normal, disk topology (Euler 1, one boundary loop of N >= `min_loop` vertices, N
//! even or odd: one ring triangle), at most `max_loop_corners` corner-snapped vertices on the loop, round enough (every loop vertex within [1 - `round_tol`, 1 + `round_tol`] x the mean radius). The loop's N
//! vertices stay; the inner rectangle has the same N boundary vertices (k1 + k2 = N / 2) at `inner_rel` of the radius,
//! turned and shifted to match the loop; inner points are bilinear and projected onto the working copy. Own code.

use super::poly::{defects, PolyMesh};
use crate::bvh::Bvh;
use crate::math::*;
use crate::mesh::ekey;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CapParams {
    pub enabled: bool,
    pub crease_deg: f64,
    pub planar_deg: f64,
    pub min_loop: usize,
    pub round_tol: f64,
    pub inner_rel: f64,
    /// A cap is re-laid only when it has at least this many faces (smaller caps are already simple).
    pub min_faces: usize,
    /// Move the loop's vertices onto a circle (mean radius, monotone angles) before the ring is built.
    pub regularise_loop: bool,
    /// A loop with more corner-snapped vertices than this is a polygonal face, not a cap.
    pub max_loop_corners: usize,
    /// M3R2: a cap layout may add at most `max_growth * region faces` faces (1.0: never more than the region had).
    pub max_growth: f64,
}

impl Default for CapParams {
    fn default() -> Self {
        CapParams { enabled: true, crease_deg: 35.0, planar_deg: 12.0, min_loop: 8, round_tol: 0.35, inner_rel: 0.6, min_faces: 6, regularise_loop: true, max_loop_corners: 2, max_growth: 1.0 }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CapStats {
    pub regions: usize,
    pub caps: usize,
    pub refused: usize,
    /// Per cap: (loop vertices, faces before, faces after).
    pub layout: Vec<(usize, usize, usize)>,
}

fn region_loop(pm: &PolyMesh, region: &[u32]) -> Option<Vec<u32>> {
    let inr: std::collections::HashSet<u32> = region.iter().copied().collect();
    let ef = pm.edge_faces();
    let mut next: HashMap<u32, u32> = HashMap::new();
    for (&(a, b), fs) in &ef {
        let inside: Vec<&(u32, u8)> = fs.iter().filter(|x| inr.contains(&x.0)).collect();
        if inside.len() == 1 {
            let (f, i) = *inside[0];
            let fv = &pm.faces[f as usize];
            let (x, y) = (fv[i as usize], fv[(i as usize + 1) % fv.len()]);
            let _ = (a, b);
            // the new faces run along the region's own direction x -> y
            if next.insert(x, y).is_some() {
                return None;
            }
        }
    }
    let s = *next.keys().min()?;
    let mut lp = vec![s];
    let mut c = next[&s];
    while c != s {
        if lp.len() > next.len() {
            return None;
        }
        lp.push(c);
        c = *next.get(&c)?;
    }
    if lp.len() != next.len() {
        return None;
    }
    Some(lp)
}

/// Re-lay planar caps (see the module doc). `flags` grows with the new vertices (0). Returns statistics.
pub fn layout_caps(pm: &mut PolyMesh, flags: &mut Vec<u8>, bvh: &Bvh, p: &CapParams) -> CapStats {
    let mut st = CapStats::default();
    if !p.enabled {
        return st;
    }
    let cc = p.crease_deg.to_radians().cos();
    let nrm: Vec<V3> = (0..pm.faces.len()).map(|f| normalize(pm.face_normal_raw(f))).collect();
    let ef = pm.edge_faces();
    // regions: union faces across non-crease manifold edges
    let mut dsu = crate::edges::Dsu::new(pm.faces.len());
    for fs in ef.values() {
        if fs.len() == 2 && dot(nrm[fs[0].0 as usize], nrm[fs[1].0 as usize]) >= cc {
            dsu.union(fs[0].0, fs[1].0);
        }
    }
    let mut regions: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for f in 0..pm.faces.len() as u32 {
        regions.entry(dsu.find(f)).or_default().push(f);
    }
    st.regions = regions.len();
    let mut new_faces: Vec<Vec<u32>> = Vec::new();
    let mut dead = vec![false; pm.faces.len()];
    let pc = p.planar_deg.to_radians().cos();
    for (_, reg0) in regions {
        if reg0.len() < p.min_faces {
            continue;
        }
        // planar core: faces within planar_deg of the (re-estimated) mean normal, largest edge-connected part
        let mut mn = [0.0; 3];
        for &f in &reg0 {
            mn = add(mn, pm.face_normal_raw(f as usize));
        }
        let mut mn = normalize(mn);
        let mut core: Vec<u32> = reg0.clone();
        for _ in 0..3 {
            core = reg0.iter().copied().filter(|&f| dot(nrm[f as usize], mn) >= pc).collect();
            if core.is_empty() {
                break;
            }
            let mut m2 = [0.0; 3];
            for &f in &core {
                m2 = add(m2, pm.face_normal_raw(f as usize));
            }
            mn = normalize(m2);
        }
        let reg = {
            let cs: std::collections::HashSet<u32> = core.iter().copied().collect();
            let mut d2 = crate::edges::Dsu::new(pm.faces.len());
            for fs in ef.values() {
                if fs.len() == 2 && cs.contains(&fs[0].0) && cs.contains(&fs[1].0) {
                    d2.union(fs[0].0, fs[1].0);
                }
            }
            let mut parts: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for &f in &core {
                parts.entry(d2.find(f)).or_default().push(f);
            }
            parts.into_values().max_by_key(|v| v.len()).unwrap_or_default()
        };
        if reg.len() < p.min_faces {
            continue;
        }
        let dbg = std::env::var("FYM_DEBUG_CAPS").is_ok();
        if dbg {
            let worst = reg.iter().map(|&f| dot(nrm[f as usize], mn).clamp(-1.0, 1.0).acos().to_degrees()).fold(0.0f64, f64::max);
            let lp = region_loop(pm, &reg).map(|l| l.len());
            eprintln!("caps: region faces {} normal {:?} worst dev {worst:.1} deg loop {:?}", reg.len(), mn.map(|x| (x * 100.0).round() / 100.0), lp);
        }
        if reg.iter().any(|&f| dot(nrm[f as usize], mn) < pc) {
            continue;
        }
        // disk: one loop, Euler 1
        let Some(lp) = region_loop(pm, &reg) else { continue };
        let n = lp.len();
        let mut vs: Vec<u32> = reg.iter().flat_map(|&f| pm.faces[f as usize].iter().copied()).collect();
        vs.sort_unstable();
        vs.dedup();
        let mut es: Vec<(u32, u32)> = Vec::new();
        for &f in &reg {
            let fv = &pm.faces[f as usize];
            for i in 0..fv.len() {
                es.push(ekey(fv[i], fv[(i + 1) % fv.len()]));
            }
        }
        es.sort_unstable();
        es.dedup();
        let euler = vs.len() as i64 - es.len() as i64 + reg.len() as i64;
        // a loop through several corner-snapped vertices bounds a polygonal face (a cube side has 4), not a round cap
        // (a lid can carry a stray corner snap or two)
        let corners = lp.iter().filter(|&&v| flags.get(v as usize).copied().unwrap_or(0) >= 2).count();
        let has_corner = corners > p.max_loop_corners;
        if euler != 1 || n < p.min_loop || has_corner {
            if std::env::var("FYM_DEBUG_CAPS").is_ok() {
                eprintln!("caps: refused euler {euler} loop {n}");
            }
            st.refused += 1;
            continue;
        }
        // round
        let mut c = [0.0; 3];
        for &v in &lp {
            c = add(c, pm.positions[v as usize]);
        }
        let c = scale(c, 1.0 / n as f64);
        let rads: Vec<f64> = lp.iter().map(|&v| {
            let d = sub(pm.positions[v as usize], c);
            norm(sub(d, scale(mn, dot(mn, d))))
        }).collect();
        let rm = rads.iter().sum::<f64>() / n as f64;
        if rm <= 0.0 || rads.iter().any(|r| (r / rm - 1.0).abs() > p.round_tol) {
            if std::env::var("FYM_DEBUG_CAPS").is_ok() {
                let w = rads.iter().map(|r| (r / rm - 1.0).abs()).fold(0.0f64, f64::max);
                eprintln!("caps: refused round: worst {w:.2} rm {rm:.3}");
            }
            st.refused += 1;
            continue;
        }
        // local frame; the loop's rotational sense around mn
        let e1 = normalize(sub(sub(pm.positions[lp[0] as usize], c), scale(mn, dot(mn, sub(pm.positions[lp[0] as usize], c)))));
        let e2 = cross(mn, e1);
        let ang: Vec<f64> = lp.iter().map(|&v| {
            let d = sub(pm.positions[v as usize], c);
            dot(d, e2).atan2(dot(d, e1))
        }).collect();
        let mut turn = 0.0;
        for i in 0..n {
            let mut da = ang[(i + 1) % n] - ang[i];
            while da > std::f64::consts::PI {
                da -= 2.0 * std::f64::consts::PI;
            }
            while da < -std::f64::consts::PI {
                da += 2.0 * std::f64::consts::PI;
            }
            turn += da;
        }
        let sense = turn.signum(); // +1: counter-clockwise around mn
        if std::env::var("FYM_DEBUG_CAPS").is_ok() {
            let pts: Vec<String> = (0..n).map(|m| format!("{:.0},{:.0}", 1000.0 * rads[m] * ang[m].cos(), 1000.0 * rads[m] * ang[m].sin())).collect();
            eprintln!("caps: loop n {n} turn {turn:.2} rm {rm:.3} pts {}", pts.join(" "));
        }
        // inner rectangle k1 x k2 (k1 + k2 = kk / 2 with kk = n rounded down to even), boundary walked in the loop's
        // sense; loop vertex m faces inner vertex jm(m) = m kk / n (an odd loop gets one ring triangle)
        let kk = n - n % 2;
        let jm = |m: usize| -> usize { m * kk / n };
        let half = kk / 2;
        let k1 = (half / 2).max(1);
        let k2 = half - k1;
        if k2 == 0 {
            continue;
        }
        // boundary order counter-clockwise (around mn) from grid node (0, 0): bottom (i up), right (j up), top (i down),
        // left (j down); reversed for a clockwise loop
        let mut bnd: Vec<(usize, usize)> = Vec::new();
        for i in 0..k1 {
            bnd.push((i, 0));
        }
        for j in 0..k2 {
            bnd.push((k1, j));
        }
        for i in (1..=k1).rev() {
            bnd.push((i, k2));
        }
        for j in (1..=k2).rev() {
            bnd.push((0, j));
        }
        if sense < 0.0 {
            bnd.reverse();
        }
        debug_assert_eq!(bnd.len(), kk);
        // the inner ring is the loop shrunk toward its centre (a star-shaped loop's ring quads cannot fold); grid node of
        // boundary index b sits under loop vertex m(b) (the first loop vertex mapped to b); the interior is the Coons
        // patch of the four sides
        // inner ring on a circle (the core's loop follows the lattice and can be jagged: a radial shrink of it folds
        // the grid): radius min(inner_rel x mean, 0.8 x smallest loop radius); angle of loop vertex m = the mean of a
        // uniform step and the loop's own unwrapped angle made monotone (strictly increasing either way)
        let r_in = (p.inner_rel * rm).min(0.8 * rads.iter().cloned().fold(f64::INFINITY, f64::min));
        let mut unw = vec![ang[0]; n];
        for m in 1..n {
            let mut da = (ang[m] - ang[m - 1]) * sense;
            while da > std::f64::consts::PI {
                da -= 2.0 * std::f64::consts::PI;
            }
            while da < -std::f64::consts::PI {
                da += 2.0 * std::f64::consts::PI;
            }
            unw[m] = unw[m - 1] + da.max(0.0) * sense;
        }
        let phi: Vec<f64> = (0..n).map(|m| 0.5 * (ang[0] + sense * 2.0 * std::f64::consts::PI * m as f64 / n as f64) + 0.5 * unw[m]).collect();
        let shrink = |m: usize| -> V3 { add(c, add(scale(e1, r_in * phi[m].cos()), scale(e2, r_in * phi[m].sin()))) };
        let mut gpos: HashMap<(usize, usize), V3> = HashMap::new();
        for (b, &node) in bnd.iter().enumerate() {
            let m = (0..n).find(|&m| jm(m) == b).unwrap_or(0);
            gpos.insert(node, shrink(m));
        }
        for i in 1..k1 {
            for j in 1..k2 {
                let (u, v) = (i as f64 / k1 as f64, j as f64 / k2 as f64);
                let (b0, t0, l0, r0) = (gpos[&(i, 0)], gpos[&(i, k2)], gpos[&(0, j)], gpos[&(k1, j)]);
                let (p00, p10, p01, p11) = (gpos[&(0, 0)], gpos[&(k1, 0)], gpos[&(0, k2)], gpos[&(k1, k2)]);
                let lin = add(add(scale(b0, 1.0 - v), scale(t0, v)), add(scale(l0, 1.0 - u), scale(r0, u)));
                let bil = add(add(scale(p00, (1.0 - u) * (1.0 - v)), scale(p10, u * (1.0 - v))), add(scale(p01, (1.0 - u) * v), scale(p11, u * v)));
                gpos.insert((i, j), sub(lin, bil));
            }
        }
        let sh = 0usize;
        let to3 = |p3: V3| -> V3 { bvh.closest(p3).map(|h| h.point).unwrap_or(p3) };
        let mut gid: HashMap<(usize, usize), u32> = HashMap::new();
        let mut cand = pm.clone();
        let mut cflags = flags.clone();
        // the loop itself onto the circle of radius rm at the same monotone angles (a jagged loop that steps back
        // twists its ring quads); refused below when a face outside the cap turns over
        if p.regularise_loop {
            for m in 0..n {
                // crease / corner vertices (flag >= 1) stay where the extraction snapped them
                if flags.get(lp[m] as usize).copied().unwrap_or(0) >= 1 {
                    continue;
                }
                let q = add(c, add(scale(e1, rm * phi[m].cos()), scale(e2, rm * phi[m].sin())));
                cand.positions[lp[m] as usize] = to3(q);
            }
        }
        for i in 0..=k1 {
            for j in 0..=k2 {
                gid.insert((i, j), cand.positions.len() as u32);
                cand.positions.push(to3(gpos[&(i, j)]));
                cflags.push(0);
            }
        }
        let regset: std::collections::HashSet<u32> = reg.iter().copied().collect();
        let mut faces: Vec<Vec<u32>> = cand.faces.iter().enumerate().filter(|(i, _)| !regset.contains(&(*i as u32)) && !dead[*i]).map(|(_, f)| f.clone()).collect();
        let before_new = faces.len();
        // ring: (L_m, L_m+1, I_m+1, I_m) contains L_m -> L_m+1 (the loop runs along the region's own edges)
        for m in 0..n {
            let (a, b) = (lp[m], lp[(m + 1) % n]);
            let (ja, jb) = (jm(m), jm((m + 1) % n));
            let ia = gid[&bnd[(ja + sh) % kk]];
            let ib = gid[&bnd[(jb + sh) % kk]];
            if ia == ib {
                faces.push(vec![a, b, ia]);
            } else {
                faces.push(vec![a, b, ib, ia]);
            }
        }
        // grid quads, oriented like the region (normal along mn)
        for i in 0..k1 {
            for j in 0..k2 {
                let mut q = vec![gid[&(i, j)], gid[&(i + 1, j)], gid[&(i + 1, j + 1)], gid[&(i, j + 1)]];
                // (i, j) runs counter-clockwise around mn when the loop does (bnd order); one orientation for all
                if sense < 0.0 {
                    q.reverse();
                }
                faces.push(q);
            }
        }
        let added = faces.len() - before_new;
        cand.faces = faces;
        let mut base = pm.clone();
        base.faces = pm.faces.iter().enumerate().filter(|(i, _)| !dead[*i]).map(|(_, f)| f.clone()).collect();
        base.faces.extend(new_faces.iter().cloned());
        let mut cand_full = cand.clone();
        cand_full.faces.extend(new_faces.iter().cloned());
        // keep only when it adds no defect and nothing faces against the cap normal
        let flipped = cand_full.faces[before_new..before_new + added].iter().any(|f| {
            let t = PolyMesh { positions: cand_full.positions.clone(), faces: vec![f.clone()] };
            dot(normalize(t.face_normal_raw(0)), mn) < 0.2
        });
        // faces outside the cap that touch the loop must not turn (> 60 degrees) when the loop is regularised
        let lset: std::collections::HashSet<u32> = lp.iter().copied().collect();
        let outside_turned = p.regularise_loop
            && pm.faces.iter().enumerate().any(|(fi, f)| {
                !regset.contains(&(fi as u32)) && !dead[fi] && f.iter().any(|v| lset.contains(v)) && {
                    let a = PolyMesh { positions: pm.positions.clone(), faces: vec![f.clone()] };
                    let b = PolyMesh { positions: cand_full.positions.clone(), faces: vec![f.clone()] };
                    dot(normalize(a.face_normal_raw(0)), normalize(b.face_normal_raw(0))) < 0.5
                }
            });
        let flipped = flipped || outside_turned;
        // M3R2 MUST-2: a cap layout may never add faces (flat lids bloated 31 -> 87)
        let bloats = added as f64 > p.max_growth * reg.len() as f64;
        if bloats || flipped || defects(&cand_full) > defects(&base) {
            if std::env::var("FYM_DEBUG_CAPS").is_ok() {
                eprintln!("caps: refused flipped {flipped} defects {} > {}: {:?}", defects(&cand_full), defects(&base), cand_full.check());
            }
            st.refused += 1;
            continue;
        }
        for &f in &reg {
            dead[f as usize] = true;
        }
        let made: Vec<Vec<u32>> = cand.faces[before_new..].to_vec();
        new_faces.extend(made);
        pm.positions = cand.positions;
        *flags = cflags;
        st.caps += 1;
        st.layout.push((n, reg.len(), added));
    }
    if st.caps > 0 {
        let mut faces: Vec<Vec<u32>> = pm.faces.iter().enumerate().filter(|(i, _)| !dead[*i]).map(|(_, f)| f.clone()).collect();
        faces.extend(new_faces);
        pm.faces = faces;
    }
    st
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::TriMesh;

    /// A flat disk (fan of n triangles around a centre) on top of a cylinder wall (one quad strip going down) with a
    /// bottom fan: a closed drum. The top disk is a cap.
    fn drum(n: usize) -> (PolyMesh, TriMesh) {
        let mut pos = vec![[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
        for k in 0..n {
            let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            pos.push([a.cos(), 1.0, -a.sin()]);
        }
        for k in 0..n {
            let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            pos.push([a.cos(), 0.0, -a.sin()]);
        }
        let t = |k: usize| (2 + k % n) as u32;
        let b = |k: usize| (2 + n + k % n) as u32;
        let mut faces = Vec::new();
        for k in 0..n {
            faces.push(vec![0, t(k), t(k + 1)]);
            faces.push(vec![t(k + 1), t(k), b(k), b(k + 1)]);
            faces.push(vec![1, b(k + 1), b(k)]);
        }
        let pm = PolyMesh { positions: pos, faces };
        let tm = pm.triangulate();
        (pm, tm)
    }

    #[test]
    fn caps_never_add_faces() {
        for n in [6usize, 8, 10, 12, 16, 24, 32] {
            let (mut pm, tm) = drum(n);
            let bvh = Bvh::from_mesh(&tm);
            let mut flags = vec![0u8; pm.positions.len()];
            let st = layout_caps(&mut pm, &mut flags, &bvh, &CapParams { min_faces: 4, ..Default::default() });
            for &(_, was, added) in &st.layout {
                assert!(added <= was, "n {n}: a cap grew {was} -> {added}: {st:?}");
            }
        }
    }

    #[test]
    fn drum_tops_become_ring_plus_grid() {
        for n in [16usize, 17] {
            let (mut pm, tm) = drum(n);
            let c0 = pm.check();
            assert_eq!((c0.nonmanifold_edges, c0.inconsistent_edges), (0, 0), "{c0:?}");
            // the top normal must be +y (faces counter-clockwise from outside)
            let up = normalize(pm.face_normal_raw(0));
            assert!(up[1] > 0.9, "top fan normal {up:?}");
            let bvh = Bvh::from_mesh(&tm);
            let mut flags = vec![0u8; pm.positions.len()];
            let st = layout_caps(&mut pm, &mut flags, &bvh, &CapParams { min_faces: 4, max_growth: 2.1, ..Default::default() });
            let c = pm.check();
            assert_eq!(st.caps, 2, "n {n}: {st:?}");
            assert_eq!((c.nonmanifold_edges, c.inconsistent_edges, c.boundary_edges, c.degenerate_faces), (0, 0, 0, 0), "n {n}: {c:?}");
            assert_eq!(c.tris, 2 * (n % 2), "n {n}: one ring triangle per odd cap: {c:?}");
            assert_eq!(flags.len(), pm.positions.len());
        }
    }
}
