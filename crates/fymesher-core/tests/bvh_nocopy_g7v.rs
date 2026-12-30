//! FYM-G7v: correctness & caller audit tests for the no-copy BVH (`prims` in original id order,
//! leaves index via `ids[slot]`; every query returns the ORIGINAL primitive id, not the leaf slot).
//!
//! 1. Property test on 20 seeded random meshes of 2,000-20,000 triangles (well above `LEAF = 4`, so slot
//!    order differs from id order; case 7 duplicates every triangle, case 12 inserts repeated-vertex and
//!    collinear degenerate triangles): every BVH query (`closest`, `closest_oriented`, `first_hit`,
//!    `first_hit_filter`, `occluded`, `occluded_slack`, `occluded_world_slack` incl. ambiguous edge-strip
//!    hits, `query_box`, `prim`, `tris`, `into_parts`) matches a brute-force loop over ALL triangles in
//!    distance (1e-9 relative) and in id (an id is accepted only when its brute-force distance equals the
//!    minimum; exact ties accept any minimiser, unique minima pin the id).
//! 2. Exhaustive variant on 20 small seeded meshes (24-124 triangles, every face targeted) plus one
//!    duplicated and one degenerate small mesh, same brute-force rules.
//! 3. Property test across 20 seeded random segment sets (`closest`, `closest_segment_aligned`,
//!    `query_box`, `prim`).
//! 4. Caller-level tests on meshes above LEAF with shuffled face order (slot order != id order):
//!    remesh (guarded oriented + segment-aligned), metrics / bench_score, visibility, clean /
//!    clean_owned / attrs::clean, close, voxel, quad (surface_normal, sizing, flipped_against,
//!    untangle_against, refit, guided PathIndex / alignment / field_alignment / mirror_check),
//!    features (guide stroke snapping), field (stroke constraints + apply_poles).

use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::bvh::{Bvh, Hit, Prim};
use fymesher_core::clean::{clean, clean_owned, CleanParams};
use fymesher_core::close::{close_handles, CloseParams};
use fymesher_core::edges::EdgeTable;
use fymesher_core::features::{detect_features_voting, VotingParams};
use fymesher_core::field::{apply_poles, build_constraints, frames, solve, FieldParams};
use fymesher_core::guides::{Guides, Pole, Stroke, StrokeKind};
use fymesher_core::math::*;
use fymesher_core::metrics::{bench_score, dense_distance, distance, BenchParams};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::quad::cleanup::untangle_against;
use fymesher_core::quad::extract::surface_normal;
use fymesher_core::quad::guided::{alignment, field_alignment, mirror_check, GPath, PathIndex, PathKind, Plane};
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::quad::refit::{refit_creases, sample_surface, RefitParams};
use fymesher_core::quad::sizing::{density, SizingParams};
use fymesher_core::quad::flipped_against;
use fymesher_core::quad::posfield::Snap;
use fymesher_core::remesh::isotropic::{remesh_isotropic, IsotropicParams};
use fymesher_core::visibility::{face_visibility, VisParams};
use fymesher_core::voxel::{voxel_remesh, Resolution, VoxelParams};
use fymesher_core::TriMesh;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn shuffle<T>(&mut self, s: &mut [T]) {
        for i in (1..s.len()).rev() {
            let j = self.usize(i + 1);
            s.swap(i, j);
        }
    }
}

fn shuffle_faces(m: &TriMesh, seed: u64) -> TriMesh {
    let mut tris = m.triangles.clone();
    Rng::new(seed).shuffle(&mut tris);
    TriMesh::new(m.positions.clone(), tris)
}

fn random_tri_mesh(seed: u64, n_tris: usize) -> TriMesh {
    let mut rng = Rng::new(seed);
    let mut pos = Vec::with_capacity(n_tris * 3);
    let mut tris = Vec::with_capacity(n_tris);
    for _ in 0..n_tris {
        let c = [rng.range(-3.0, 3.0), rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)];
        let a = add(c, [rng.range(-0.4, 0.4), rng.range(-0.4, 0.4), rng.range(-0.4, 0.4)]);
        let mut b = add(c, [rng.range(-0.4, 0.4), rng.range(-0.4, 0.4), rng.range(-0.4, 0.4)]);
        let mut d = add(c, [rng.range(-0.4, 0.4), rng.range(-0.4, 0.4), rng.range(-0.4, 0.4)]);
        if norm(tri_normal_raw(a, b, d)) < 1e-3 {
            b = add(a, [0.25, 0.0, 0.0]);
            d = add(a, [0.0, 0.25, 0.0]);
        }
        let base = pos.len() as u32;
        pos.push(a);
        pos.push(b);
        pos.push(d);
        tris.push([base, base + 1, base + 2]);
    }
    rng.shuffle(&mut tris);
    TriMesh::new(pos, tris)
}

/// Every triangle of a base mesh twice (shuffled together): exact geometric ties everywhere.
fn duplicated_tri_mesh(seed: u64, n_unique: usize) -> TriMesh {
    let base = random_tri_mesh(seed, n_unique);
    let mut tris = base.triangles.clone();
    tris.extend_from_slice(&base.triangles);
    Rng::new(seed ^ 0xD00D).shuffle(&mut tris);
    TriMesh::new(base.positions.clone(), tris)
}

/// Random triangles with every 7th face a repeated-vertex degenerate and every 11th a collinear one
/// (both keep the vertex allocations, so positions stay finite; brute force and the BVH share the same
/// primitive tests, and NaN distances fall out of BOTH minima by comparison, never by index).
fn degenerate_tri_mesh(seed: u64, n_tris: usize) -> TriMesh {
    let mut m = random_tri_mesh(seed, n_tris);
    let mut pos = m.positions.clone();
    for (i, t) in m.triangles.iter_mut().enumerate() {
        if i % 7 == 3 {
            *t = [t[0], t[0], t[1]];
        } else if i % 11 == 5 {
            // collapse the third vertex onto the a-b edge: a degenerate sliver with 3 distinct vertices
            let (a, b) = (pos[t[0] as usize], pos[t[1] as usize]);
            pos[t[2] as usize] = scale(add(a, b), 0.5);
        }
    }
    TriMesh::new(pos, m.triangles)
}

fn random_segments(seed: u64, n_segs: usize) -> Vec<(V3, V3)> {
    let mut rng = Rng::new(seed);
    let mut segs = Vec::with_capacity(n_segs);
    for _ in 0..n_segs {
        let a = [rng.range(-3.0, 3.0), rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)];
        let dir = normalize([rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]);
        let len = rng.range(0.15, 0.7);
        let b = add(a, scale(dir, len));
        segs.push((a, b));
    }
    rng.shuffle(&mut segs);
    segs
}

fn brute_ray_tri(o: V3, d: V3, a: V3, b: V3, c: V3, tmin: f64, tmax: f64) -> Option<f64> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-300 {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t > tmin && t < tmax).then_some(t)
}

/// 1e-9 relative equality (task rule; brute force and the BVH share the same f64 primitive tests, so
/// agreeing queries are bitwise equal and this is slack for tie paths only).
fn rel_close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// Brute-force minimum of `d(f)` over all faces: (minimum, smallest minimiser, number of exact ties).
fn brute_min(mut d: impl FnMut(usize) -> f64, n: usize) -> (f64, u32, u32) {
    let mut mn = f64::INFINITY;
    let mut arg = u32::MAX;
    let mut ties = 0u32;
    for f in 0..n {
        let x = d(f);
        if x < mn {
            mn = x;
            arg = f as u32;
            ties = 1;
        } else if x == mn {
            ties += 1;
        }
    }
    (mn, arg, ties)
}

/// The BVH's closest hit must reach the brute-force minimum, its id must BE a minimiser, and a unique
/// minimum pins the id (ties accept any minimiser: a tied face may sit in a box-pruned node).
fn check_closest_hit(h: Hit, p: V3, m: &TriMesh, brute: (f64, u32, u32), what: &str) {
    let (bmin, barg, ties) = brute;
    assert!(rel_close(h.dist2, bmin), "{what}: dist2 {} vs brute min {bmin}", h.dist2);
    let (a, b, c) = m.tri(h.prim as usize);
    let dprim = dist2(p, closest_on_triangle(p, a, b, c));
    assert!(rel_close(dprim, bmin), "{what}: id {} has dist2 {dprim}, brute min {bmin}", h.prim);
    if ties == 1 {
        assert_eq!(h.prim, barg, "{what}: unique-minimum id");
    }
}

#[test]
fn property_20_meshes_2000_to_20000_tris_every_query_matches_brute_force() {
    for case in 0..20u64 {
        let n_tris = 2000 + case as usize * 900; // 2,000 .. 19,100
        let m = match case {
            7 => duplicated_tri_mesh(0xA11C_E000 + case * 97, n_tris / 2),
            12 => degenerate_tri_mesh(0xA11C_E000 + case * 97, n_tris),
            _ => random_tri_mesh(0xA11C_E000 + case * 97, n_tris),
        };
        let bvh = Bvh::from_mesh(&m);
        let n = m.n_faces();

        // tris() and prim(id) preserve original id order; into_parts hands the input back
        assert_eq!(bvh.tris(), &m.triangles[..], "case {case}: tris() order");
        for id in 0..n as u32 {
            let (a, b, c) = m.tri(id as usize);
            match bvh.prim(id) {
                Prim::Tri(x, y, z) => assert_eq!((x, y, z), (a, b, c), "case {case} prim({id})"),
                _ => panic!("expected Tri"),
            }
        }
        let (p_back, t_back) = bvh.clone().into_parts();
        assert_eq!(p_back, m.positions);
        assert_eq!(t_back, m.triangles);

        let mut rng = Rng::new(0xBEEF_0000 + case * 131);

        // 1. random closest + closest_oriented (kills Mutant 1: prims[slot] instead of prims[ids[slot]])
        for q_idx in 0..6 {
            let p = [rng.range(-3.5, 3.5), rng.range(-3.5, 3.5), rng.range(-3.5, 3.5)];
            let brute = brute_min(
                |f| {
                    let (a, b, c) = m.tri(f);
                    dist2(p, closest_on_triangle(p, a, b, c))
                },
                n,
            );
            check_closest_hit(bvh.closest(p).unwrap(), p, &m, brute, &format!("case {case} q {q_idx} closest"));

            let n_dir = normalize([rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]);
            let min_cos = rng.range(-0.2, 0.85);
            let max_d2 = rng.range(0.5, 18.0);
            let nn = norm(n_dir);
            let n_unit = scale(n_dir, 1.0 / nn);
            let bo = brute_min(
                |f| {
                    let (a, b, c) = m.tri(f);
                    let raw = tri_normal_raw(a, b, c);
                    let rl = norm(raw);
                    if rl <= 1e-300 || dot(raw, n_unit) < min_cos * rl {
                        return f64::INFINITY;
                    }
                    let d = dist2(p, closest_on_triangle(p, a, b, c));
                    if d > max_d2 {
                        f64::INFINITY
                    } else {
                        d
                    }
                },
                n,
            );
            let ho = bvh.closest_oriented(p, n_dir, min_cos, max_d2);
            assert_eq!(ho.is_some(), bo.0.is_finite(), "case {case} q {q_idx}: closest_oriented presence");
            if let (Some(hh), Some(br)) = (ho, bo.0.is_finite().then_some(bo)) {
                check_closest_hit(hh, p, &m, br, &format!("case {case} q {q_idx} oriented"));
            }
        }

        // 2. targeted closest_oriented just above 5 sampled non-degenerate faces (guaranteed hits)
        let mut sample = Vec::new();
        for f in (0..n).step_by((n / 40).max(1)) {
            let (a, b, c) = m.tri(f);
            if norm(tri_normal_raw(a, b, c)) > 1e-9 {
                sample.push(f);
                if sample.len() == 5 {
                    break;
                }
            }
        }
        for &f in &sample {
            let (a, b, c) = m.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            let nrm = normalize(tri_normal_raw(a, b, c));
            let p = add(cen, scale(nrm, 0.005));
            let bo = brute_min(
                |g| {
                    let (ga, gb, gc) = m.tri(g);
                    let raw = tri_normal_raw(ga, gb, gc);
                    let rl = norm(raw);
                    if rl <= 1e-300 || dot(raw, nrm) < 0.9 * rl {
                        return f64::INFINITY;
                    }
                    let d = dist2(p, closest_on_triangle(p, ga, gb, gc));
                    if d <= 0.25 {
                        d
                    } else {
                        f64::INFINITY
                    }
                },
                n,
            );
            let ho = bvh.closest_oriented(p, nrm, 0.9, 0.25);
            assert!(bo.0.is_finite(), "case {case} tri {f}: targeted brute found nothing");
            assert!(ho.is_some(), "case {case} tri {f}: targeted oriented missed the face under the query");
            check_closest_hit(ho.unwrap(), p, &m, bo, &format!("case {case} tri {f} targeted oriented"));
        }

        // 3. first_hit, first_hit_filter, occluded, occluded_slack from 4 random origins
        let accept = |id: u32| !id.is_multiple_of(3);
        for r_idx in 0..4 {
            let target_tri = rng.usize(n);
            let (ta, tb, tc) = m.tri(target_tri);
            let target = add(add(scale(ta, 0.31), scale(tb, 0.37)), scale(tc, 0.32));
            let o = [rng.range(-4.0, 4.0), rng.range(-4.0, 4.0), rng.range(-4.0, 4.0)];
            let d = normalize(sub(target, o));
            let mut brute_t = f64::INFINITY;
            let mut brute_arg = u32::MAX;
            let mut brute_ties = 0u32;
            let mut brute_filt_t = f64::INFINITY;
            let mut brute_filt_arg = u32::MAX;
            let mut brute_filt_ties = 0u32;
            for g in 0..n {
                let (ga, gb, gc) = m.tri(g);
                if let Some(t) = brute_ray_tri(o, d, ga, gb, gc, 0.0, 100.0) {
                    if t < brute_t {
                        brute_t = t;
                        brute_arg = g as u32;
                        brute_ties = 1;
                    } else if t == brute_t {
                        brute_ties += 1;
                    }
                    if accept(g as u32) {
                        if t < brute_filt_t {
                            brute_filt_t = t;
                            brute_filt_arg = g as u32;
                            brute_filt_ties = 1;
                        } else if t == brute_filt_t {
                            brute_filt_ties += 1;
                        }
                    }
                }
            }
            let h = bvh.first_hit(o, d, 0.0, 100.0);
            assert_eq!(h.is_some(), brute_t.is_finite(), "case {case} ray {r_idx}: first_hit presence");
            if let (Some(hh), Some((bt, barg, bties))) = (h, brute_t.is_finite().then_some((brute_t, brute_arg, brute_ties))) {
                assert!(rel_close(hh.t, bt), "case {case} ray {r_idx}: first_hit t {} vs {bt}", hh.t);
                let (pa, pb, pc) = m.tri(hh.prim as usize);
                let tprim = brute_ray_tri(o, d, pa, pb, pc, 0.0, 100.0).unwrap();
                assert!(rel_close(tprim, bt), "case {case} ray {r_idx}: id {} has t {tprim} vs min {bt}", hh.prim);
                if bties == 1 {
                    assert_eq!(hh.prim, barg, "case {case} ray {r_idx}: unique-minimum t id");
                }
            }
            let hf = bvh.first_hit_filter(o, d, 0.0, 100.0, &accept);
            assert_eq!(hf.is_some(), brute_filt_t.is_finite(), "case {case} ray {r_idx}: filter presence");
            if let (Some(hh), Some((bt, barg, bties))) = (hf, brute_filt_t.is_finite().then_some((brute_filt_t, brute_filt_arg, brute_filt_ties))) {
                assert!(rel_close(hh.t, bt), "case {case} ray {r_idx}: filter t");
                let (pa, pb, pc) = m.tri(hh.prim as usize);
                let tprim = brute_ray_tri(o, d, pa, pb, pc, 0.0, 100.0).unwrap();
                assert!(rel_close(tprim, bt), "case {case} ray {r_idx}: filter id {} has t {tprim}", hh.prim);
                assert!(accept(hh.prim), "case {case} ray {r_idx}: filter returned a rejected id");
                if bties == 1 {
                    assert_eq!(hh.prim, barg, "case {case} ray {r_idx}: filter unique-minimum id");
                }
            }
            assert_eq!(bvh.occluded(o, d, 0.0, 100.0), brute_t.is_finite(), "case {case} ray {r_idx}: occluded");
            if brute_t.is_finite() {
                assert!(bvh.occluded_slack(o, d, 0.0, 100.0, 1e-5), "case {case} ray {r_idx}: occluded_slack");
            }
        }

        // 4. occluded_world_slack on edge-grazing rays of 3 sampled faces (forces Class::Ambiguous ->
        //    the f64 leaf tier: kills Mutant 3 when prims[s + k] reads the wrong triangle)
        for &f in &sample {
            let (a, b, c) = m.tri(f);
            let nrm = normalize(tri_normal_raw(a, b, c));
            let edge = sub(b, a);
            let elen = norm(edge);
            if elen < 1e-4 {
                continue;
            }
            let out_dir = normalize(cross(edge, nrm));
            let out_dir = if dot(out_dir, sub(c, a)) > 0.0 { scale(out_dir, -1.0) } else { out_dir };
            let mid_ab = scale(add(a, b), 0.5);
            let slack = 1e-4;
            let p_in = add(mid_ab, scale(out_dir, 0.25 * slack));
            let o_in = add(p_in, scale(nrm, 0.05));
            let d_in = scale(nrm, -1.0);
            let brute_in = (0..n).any(|g| {
                let (ga, gb, gc) = m.tri(g);
                Bvh::ray_tri_world(o_in, d_in, ga, gb, gc, 0.0, 0.1, slack)
            });
            assert!(brute_in, "case {case} tri {f}: edge ray must hit in brute ray_tri_world");
            assert!(
                bvh.occluded_world_slack(o_in, d_in, 0.0, 0.1, slack),
                "case {case} tri {f}: occluded_world_slack inside-slack miss"
            );
            // outside the world slack but inside the f32 Ambiguous band: only asserted when no OTHER
            // face is genuinely hit in f32
            let p_out = add(mid_ab, scale(out_dir, 3.0 * slack));
            let o_out = add(p_out, scale(nrm, 0.05));
            let brute_out = (0..n).any(|g| {
                let (ga, gb, gc) = m.tri(g);
                Bvh::ray_tri_world(o_out, d_in, ga, gb, gc, 0.0, 0.1, slack)
            });
            let other_hit = (0..n).any(|g| {
                if g == f {
                    return false;
                }
                let (ga, gb, gc) = m.tri(g);
                Bvh::ray_tri_world(o_out, d_in, ga, gb, gc, 0.0, 0.1, 0.02)
            });
            if !other_hit {
                assert_eq!(
                    bvh.occluded_world_slack(o_out, d_in, 0.0, 0.1, slack),
                    brute_out,
                    "case {case} tri {f}: occluded_world_slack outside-slack mismatch"
                );
            }
        }

        // 5. query_box: exact id sets (sorted, duplicates included)
        let mut out = Vec::new();
        for b_idx in 0..4 {
            let c = [rng.range(-2.5, 2.5), rng.range(-2.5, 2.5), rng.range(-2.5, 2.5)];
            let half = [rng.range(0.1, 1.2), rng.range(0.1, 1.2), rng.range(0.1, 1.2)];
            let lo = sub(c, half);
            let hi = add(c, half);
            bvh.query_box(lo, hi, &mut out);
            let mut brute: Vec<u32> = Vec::new();
            for f in 0..n {
                let (a, b, cc) = m.tri(f);
                let mut plo = [f64::INFINITY; 3];
                let mut phi = [f64::NEG_INFINITY; 3];
                for p in [a, b, cc] {
                    for k in 0..3 {
                        plo[k] = plo[k].min(p[k]);
                        phi[k] = phi[k].max(p[k]);
                    }
                }
                if (0..3).all(|k| plo[k] <= hi[k] && phi[k] >= lo[k]) {
                    brute.push(f as u32);
                }
            }
            brute.sort_unstable();
            assert_eq!(out, brute, "case {case} box {b_idx}: query_box");
        }
    }
}

#[test]
fn property_small_meshes_exhaustive_all_faces_match_brute_force() {
    // 20 random small meshes (24-124 tris): cheap enough to target EVERY face with an oriented query,
    // plus one duplicated and one degenerate mesh with the same tie rules as the big test.
    for case in 0..22u64 {
        let n_tris = 24 + (case as usize * 7) % 100;
        let m = match case {
            20 => duplicated_tri_mesh(0xA11C_E000 + case * 97, n_tris / 2),
            21 => degenerate_tri_mesh(0xA11C_E000 + case * 97, n_tris),
            _ => random_tri_mesh(0xA11C_E000 + case * 97, n_tris),
        };
        let bvh = Bvh::from_mesh(&m);
        let n = m.n_faces();
        let mut rng = Rng::new(0xBEEF_0000 + case * 131);
        for q_idx in 0..8 {
            let p = [rng.range(-3.5, 3.5), rng.range(-3.5, 3.5), rng.range(-3.5, 3.5)];
            let brute = brute_min(
                |f| {
                    let (a, b, c) = m.tri(f);
                    dist2(p, closest_on_triangle(p, a, b, c))
                },
                n,
            );
            check_closest_hit(bvh.closest(p).unwrap(), p, &m, brute, &format!("small case {case} q {q_idx} closest"));
            let n_dir = normalize([rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]);
            let min_cos = rng.range(-0.2, 0.85);
            let max_d2 = rng.range(0.5, 18.0);
            let nn = norm(n_dir);
            let n_unit = scale(n_dir, 1.0 / nn);
            let bo = brute_min(
                |f| {
                    let (a, b, c) = m.tri(f);
                    let raw = tri_normal_raw(a, b, c);
                    let rl = norm(raw);
                    if rl <= 1e-300 || dot(raw, n_unit) < min_cos * rl {
                        return f64::INFINITY;
                    }
                    let d = dist2(p, closest_on_triangle(p, a, b, c));
                    if d > max_d2 {
                        f64::INFINITY
                    } else {
                        d
                    }
                },
                n,
            );
            let ho = bvh.closest_oriented(p, n_dir, min_cos, max_d2);
            assert_eq!(ho.is_some(), bo.0.is_finite(), "small case {case} q {q_idx}: oriented presence");
            if let (Some(hh), Some(br)) = (ho, bo.0.is_finite().then_some(bo)) {
                check_closest_hit(hh, p, &m, br, &format!("small case {case} q {q_idx} oriented"));
            }
        }
        // targeted closest_oriented above EVERY face
        for f in 0..n {
            let (a, b, c) = m.tri(f);
            let raw = tri_normal_raw(a, b, c);
            let rl = norm(raw);
            if rl <= 1e-9 {
                continue;
            }
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            let nrm = normalize(raw);
            let p = add(cen, scale(nrm, 0.005));
            let bo = brute_min(
                |g| {
                    let (ga, gb, gc) = m.tri(g);
                    let rawg = tri_normal_raw(ga, gb, gc);
                    let rlg = norm(rawg);
                    if rlg <= 1e-300 || dot(rawg, nrm) < 0.9 * rlg {
                        return f64::INFINITY;
                    }
                    let d = dist2(p, closest_on_triangle(p, ga, gb, gc));
                    if d <= 0.25 {
                        d
                    } else {
                        f64::INFINITY
                    }
                },
                n,
            );
            let ho = bvh.closest_oriented(p, nrm, 0.9, 0.25);
            assert_eq!(ho.is_some(), bo.0.is_finite(), "small case {case} tri {f}: targeted presence");
            if let (Some(hh), Some(br)) = (ho, bo.0.is_finite().then_some(bo)) {
                check_closest_hit(hh, p, &m, br, &format!("small case {case} tri {f} targeted"));
            }
        }
    }
}

#[test]
fn property_20_random_segment_sets_match_brute_force() {
    for case in 0..20u64 {
        let n_segs = 25 + (case as usize * 5) % 60;
        let segs = random_segments(0x5E60_0000 + case * 89, n_segs);
        let sb = Bvh::from_segments(&segs);
        for (i, &(a, b)) in segs.iter().enumerate() {
            match sb.prim(i as u32) {
                Prim::Seg(x, y) => assert_eq!((x, y), (a, b), "case {case} seg prim({i})"),
                _ => panic!("expected Seg"),
            }
        }
        let mut rng = Rng::new(0xC0DE_0000 + case * 73);
        for q_idx in 0..40 {
            let p = [rng.range(-3.5, 3.5), rng.range(-3.5, 3.5), rng.range(-3.5, 3.5)];
            let h = sb.closest(p).unwrap();
            let mut best: Option<(f64, u32, V3)> = None;
            for (i, &(a, b)) in segs.iter().enumerate() {
                let q = closest_on_segment(p, a, b);
                let d = dist2(p, q);
                if best.is_none_or(|(bd, bi, _)| d < bd || (d == bd && (i as u32) < bi)) {
                    best = Some((d, i as u32, q));
                }
            }
            let (bd, bi, bq) = best.unwrap();
            assert_eq!(h.prim, bi, "case {case} q {q_idx}: seg closest prim");
            assert!(rel_close(h.dist2, bd), "case {case} q {q_idx}: seg dist2");
            assert!(dist(h.point, bq) < 1e-12, "case {case} q {q_idx}: seg point");

            // closest_segment_aligned (kills Mutant 2 if prims[slot] is used instead of prims[ids[slot]])
            let tang = normalize([rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]);
            let min_abs_cos = rng.range(0.1, 0.9);
            let max_d2 = rng.range(0.5, 16.0);
            let ha = sb.closest_segment_aligned(p, tang, min_abs_cos, max_d2);
            let mut ba: Option<(f64, u32, V3)> = None;
            for (i, &(a, b)) in segs.iter().enumerate() {
                let seg = sub(b, a);
                let sl = norm(seg);
                if sl <= 1e-300 || dot(seg, tang).abs() < min_abs_cos * sl {
                    continue;
                }
                let q = closest_on_segment(p, a, b);
                let d = dist2(p, q);
                if d > max_d2 {
                    continue;
                }
                if ba.is_none_or(|(bd, bi, _)| d < bd || (d == bd && (i as u32) < bi)) {
                    ba = Some((d, i as u32, q));
                }
            }
            assert_eq!(ha.map(|x| x.prim), ba.map(|x| x.1), "case {case} q {q_idx}: closest_segment_aligned prim");
            if let (Some(hh), Some((bd, _, bq))) = (ha, ba) {
                assert!(rel_close(hh.dist2, bd), "case {case} q {q_idx}: aligned dist2");
                assert!(dist(hh.point, bq) < 1e-12, "case {case} q {q_idx}: aligned point");
            }
        }

        // Targeted queries right next to each segment midpoint
        for (i, &(a, b)) in segs.iter().enumerate() {
            let dir = normalize(sub(b, a));
            let mid = scale(add(a, b), 0.5);
            let p = add(mid, [0.002, -0.001, 0.0015]);
            let ha = sb.closest_segment_aligned(p, dir, 0.95, 0.25);
            let mut ba: Option<(f64, u32)> = None;
            for (j, &(sa, sb_pt)) in segs.iter().enumerate() {
                let s = sub(sb_pt, sa);
                let sl = norm(s);
                if sl <= 1e-300 || dot(s, dir).abs() < 0.95 * sl {
                    continue;
                }
                let d = dist2(p, closest_on_segment(p, sa, sb_pt));
                if d <= 0.25 && ba.is_none_or(|(bd, bj)| d < bd || (d == bd && (j as u32) < bj)) {
                    ba = Some((d, j as u32));
                }
            }
            assert_eq!(ha.map(|x| x.prim), ba.map(|x| x.1), "case {case} seg {i}: targeted aligned");
            assert!(rel_close(ha.unwrap().dist2, ba.unwrap().0), "case {case} seg {i}: targeted aligned dist2");
        }

        // query_box on segments
        let mut out = Vec::new();
        for b_idx in 0..10 {
            let lo = [rng.range(-3.0, 1.0), rng.range(-3.0, 1.0), rng.range(-3.0, 1.0)];
            let hi = add(lo, [rng.range(0.3, 2.0), rng.range(0.3, 2.0), rng.range(0.3, 2.0)]);
            sb.query_box(lo, hi, &mut out);
            let mut brute = Vec::new();
            for (i, &(a, b)) in segs.iter().enumerate() {
                let plo = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
                let phi = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];
                if (0..3).all(|k| plo[k] <= hi[k] && phi[k] >= lo[k]) {
                    brute.push(i as u32);
                }
            }
            assert_eq!(out, brute, "case {case} seg box {b_idx}");
        }
    }
}

#[test]
fn caller_remesh_guarded_uses_oriented_and_segment_aligned_bvh() {
    // Subdivide a cube (> LEAF faces and > LEAF crease segments) and shuffle faces.
    let (sub, _) = remesh_isotropic(
        &cube(),
        &IsotropicParams { target_edge: 0.25, iterations: 3, ..Default::default() },
        None,
    )
    .unwrap();
    assert!(sub.n_faces() > 80);
    let m = shuffle_faces(&sub, 42);
    let p = IsotropicParams {
        target_edge: 0.2,
        iterations: 5,
        guarded: true,
        ..Default::default()
    };
    let (out, stats) = remesh_isotropic(&m, &p, None).unwrap();
    assert!(stats.feature_edges_out >= 12);
    let d = distance(&m, &out);
    assert!(d.hausdorff < 0.05, "guarded remesh drifted off surface: hausdorff={}", d.hausdorff);
}

#[test]
fn caller_metrics_and_bench_score_id_safe() {
    let m = icosphere(1.0, 2); // 320 faces > LEAF
    let shuf = shuffle_faces(&m, 101);
    let d = distance(&m, &shuf);
    assert!(d.hausdorff < 1e-12);
    let dd = dense_distance(&m, &shuf, 4000);
    assert!(dd.hausdorff < 1e-12);

    let bp = BenchParams { samples: 2000, ..Default::default() };
    let sc = bench_score(&m, &shuf, None, &bp).unwrap();
    assert!(sc.truth_to_candidate.mean_vis < 1e-10, "t2c mean={}", sc.truth_to_candidate.mean_vis);
    assert!(sc.candidate_to_truth.mean_vis < 1e-10, "c2t mean={}", sc.candidate_to_truth.mean_vis);
    assert!(sc.metrics.normal_dev_vis_p95_deg < 1e-3, "normal_dev p95={}", sc.metrics.normal_dev_vis_p95_deg);
    assert!(sc.metrics.bake_wrong_share < 1e-6, "wrong sheet={}", sc.metrics.bake_wrong_share);
}

#[test]
fn caller_visibility_double_shell_id_safe() {
    let outer = icosphere(1.0, 2); // 320 faces
    let inner = icosphere(0.85, 2); // 320 faces
    let n_out = outer.n_faces();
    let mut pos = outer.positions.clone();
    let off = pos.len() as u32;
    pos.extend_from_slice(&inner.positions);
    let mut tris = outer.triangles.clone();
    let mut is_inner = vec![false; n_out];
    for t in &inner.triangles {
        tris.push([t[0] + off, t[1] + off, t[2] + off]);
        is_inner.push(true);
    }
    // Shuffle faces together with their inner/outer labels
    let mut order: Vec<usize> = (0..tris.len()).collect();
    Rng::new(77).shuffle(&mut order);
    let shuf_tris: Vec<[u32; 3]> = order.iter().map(|&i| tris[i]).collect();
    let shuf_inner: Vec<bool> = order.iter().map(|&i| is_inner[i]).collect();
    let mesh = TriMesh::new(pos, shuf_tris);

    let vis = face_visibility(&mesh, &VisParams { dirs: 64, ..Default::default() }).unwrap();
    for (f, &score) in vis.score.iter().enumerate() {
        if shuf_inner[f] {
            assert_eq!(score, 0.0, "inner face {f} leaked visibility: {score}");
        } else {
            assert!(score > 0.2, "outer face {f} should be visible: {score}");
        }
    }
}

#[test]
fn caller_clean_owned_and_attrs_clean_id_safe() {
    // Double shell icosphere with 2 holes on outer shell + UV seam + 2 materials (> LEAF faces)
    let outer = icosphere(1.0, 2);
    let inner = icosphere(0.9, 2);
    let mut pos = outer.positions.clone();
    let off = pos.len() as u32;
    pos.extend_from_slice(&inner.positions);
    let mut tris: Vec<[u32; 3]> = outer.triangles.iter().skip(2).copied().collect();
    let n_out = tris.len();
    for t in &inner.triangles {
        tris.push([t[0] + off, t[1] + off, t[2] + off]);
    }
    let mesh = TriMesh::new(pos, tris);

    // FYM-K1 (changed on purpose): the inner sphere is a deliberate inner part, kept by default since FYM-K1; this
    // test needs the inner shell dropped, so it pins the aggressive `inner_parts: drop`.
    let p = CleanParams { inner_parts: "drop".into(), ..Default::default() };
    let (c_ref, r_ref) = clean(&mesh, &p, &|_| {});
    let (c_own, r_own) = clean_owned(mesh.clone(), &p, &|_| {});
    assert_eq!(c_ref.positions, c_own.positions, "clean_owned positions differ from clean");
    assert_eq!(c_ref.triangles, c_own.triangles, "clean_owned triangles differ from clean");
    assert_eq!(r_ref.tris_out, r_own.tris_out);
    assert_eq!(r_ref.boundary_edges_final, r_own.boundary_edges_final);
    assert!(c_own.n_faces() <= n_out + 10, "inner shell must be dropped");

    // Attribute carry-through across clean_pass BVH take-over + into_parts()
    let nf = mesh.n_faces();
    let mut uv0 = Vec::with_capacity(nf * 3);
    let mut normal = Vec::with_capacity(nf * 3);
    let mut material = Vec::with_capacity(nf);
    for f in 0..nf {
        let is_outer = f < n_out;
        let base_u = if is_outer { 0.1f32 } else { 0.8f32 };
        let fnrm = mesh.face_normal(f);
        let n32 = [fnrm[0] as f32, fnrm[1] as f32, fnrm[2] as f32];
        for c in 0..3 {
            uv0.push([base_u + 0.01 * c as f32, (f % 17) as f32 * 0.05]);
            normal.push(n32);
        }
        material.push(if is_outer { 0 } else { 1 });
    }
    let w = WedgeAttrs {
        uv0,
        normal,
        color0: Vec::new(),
        material,
        materials: vec![
            MatRef { name: Some("outer".into()), base_color: Some([0.2, 0.7, 0.3, 1.0]) },
            MatRef { name: Some("inner".into()), base_color: Some([0.9, 0.1, 0.1, 1.0]) },
        ],
        notes: Vec::new(),
        ..Default::default()
    };
    let (c_att, _, w_out) = fymesher_core::attrs::clean::clean_attrs(&mesh, &w, &p, &|_| {}).unwrap();
    assert_eq!(c_att.positions, c_ref.positions);
    assert_eq!(c_att.triangles, c_ref.triangles);
    assert_eq!(w_out.material.len(), c_att.n_faces());
    // Every surviving face must carry the outer material (0), never inner material (1)
    assert!(
        w_out.material.iter().all(|&m_id| m_id == 0),
        "inner-shell material leaked through clean_attrs"
    );
}

#[test]
fn caller_close_and_voxel_id_safe() {
    // 1. close_handles on a torus-like ring (shuffled faces > LEAF)
    let (nu, nv) = (24usize, 12usize);
    let mut pos = Vec::with_capacity(nu * nv);
    let mut tris = Vec::with_capacity(nu * nv * 2);
    let (r_maj, r_min) = (1.0f64, 0.22f64);
    for i in 0..nu {
        let u = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
        for j in 0..nv {
            let v = 2.0 * std::f64::consts::PI * j as f64 / nv as f64;
            let rr = r_maj + r_min * v.cos();
            pos.push([rr * u.cos(), rr * u.sin(), r_min * v.sin()]);
        }
    }
    for i in 0..nu {
        let ni = (i + 1) % nu;
        for j in 0..nv {
            let nj = (j + 1) % nv;
            let a = (i * nv + j) as u32;
            let b = (ni * nv + j) as u32;
            let c = (ni * nv + nj) as u32;
            let d = (i * nv + nj) as u32;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    let torus = shuffle_faces(&TriMesh::new(pos, tris), 91);
    // mode "always": the closed torus alone would not fire the chi trigger, but the projection stage
    // (bvh.closest + m.face_normal(h.prim)) is what this caller test exercises
    let (closed, st) = close_handles(&torus, &CloseParams { mode: "always".into(), ..Default::default() });
    assert!(st.triggered, "close_handles must run in mode always");
    assert!(closed.n_faces() > 0);
    assert!(st.projected_share > 0.3, "close_handles projected_share={}", st.projected_share);

    // 2. voxel_remesh (sharp + project exercise bvh.closest + input_normal(h.prim))
    let ico = shuffle_faces(&icosphere(1.0, 2), 92);
    let vp = VoxelParams {
        resolution: Resolution::Cell(0.2),
        sharp: true,
        project: true,
        ..Default::default()
    };
    let (vm, vrep) = voxel_remesh(&ico, &vp).unwrap();
    assert!(vm.n_faces() > 50);
    assert!(vrep.projected > 0, "expected voxel projection to move vertices");
    let d = distance(&ico, &vm);
    assert!(d.hausdorff < 0.15, "voxel_remesh drifted: hausdorff={}", d.hausdorff);
}

#[test]
fn caller_quad_features_and_field_id_safe() {
    let ico = shuffle_faces(&icosphere(1.0, 2), 303); // 320 faces > LEAF
    let bvh = Bvh::from_mesh(&ico);

    // quad::extract::surface_normal must return exact face normal for every centroid
    for f in 0..ico.n_faces() {
        let (a, b, c) = ico.tri(f);
        let cen = scale(add(add(a, b), c), 1.0 / 3.0);
        let (pt, nrm) = surface_normal(&ico, &bvh, cen);
        assert!(dist(pt, cen) < 1e-12);
        assert!(dot(nrm, ico.face_normal(f)) > 0.999999, "surface_normal wrong face at {f}");
    }

    // quad::sizing::density thinness uses bvh.first_hit -> work.face_normal(h.prim)
    let thin_ico = TriMesh::new(
        ico.positions.iter().map(|p| [p[0], p[1], p[2] * 0.08]).collect(),
        ico.triangles.clone(),
    );
    let thin_bvh = Bvh::from_mesh(&thin_ico);
    let snap = vec![Snap::None; thin_ico.n_verts()];
    // sizing is off by default (M3 rework-1): turn it on, or density() returns early with thin_vertices = 0
    let sp = SizingParams { enabled: true, ..Default::default() };
    let (_, sst) = density(&thin_ico, &thin_bvh, &snap, 0.5, &sp);
    assert!(sst.enabled, "sizing::density must run enabled");
    assert!(sst.thin_vertices > 20, "sizing::density missed thin wall: {}", sst.thin_vertices);

    // quad::flipped_against & quad::cleanup::untangle_against
    let pm_ok = PolyMesh::from_tri(&ico);
    assert_eq!(flipped_against(&pm_ok, &bvh, &ico), 0);
    let mut pm_rev = pm_ok.clone();
    for f in &mut pm_rev.faces {
        f.reverse();
    }
    assert_eq!(flipped_against(&pm_rev, &bvh, &ico), ico.n_faces());
    let (before, _) = untangle_against(&mut pm_ok.clone(), &bvh, &ico, 1);
    assert_eq!(before, 0);

    // quad::refit::refit_creases (both triangle BVH and segment BVH)
    let (sub_cube, _) = remesh_isotropic(
        &cube(),
        &IsotropicParams { target_edge: 0.35, iterations: 2, ..Default::default() },
        None,
    )
    .unwrap();
    let mut pm_cube = PolyMesh::from_tri(&shuffle_faces(&sub_cube, 304));
    let samples = sample_surface(&sub_cube, 600, 11);
    let creases = vec![([0.5, 0.5, 0.0], [0.0, 0.0, 1.0]); 16];
    let rstat = refit_creases(&mut pm_cube, &samples, &creases, &RefitParams { rounds: 1, ..Default::default() });
    assert!(rstat.used_last > 100);

    // quad::guided: PathIndex, alignment, field_alignment, mirror_check
    let n_pts = 32usize;
    let pts: Vec<V3> = (0..n_pts)
        .map(|i| {
            let th = 2.0 * std::f64::consts::PI * i as f64 / n_pts as f64;
            [th.cos(), th.sin(), 0.0]
        })
        .collect();
    let gpath = GPath {
        id: "eq".into(),
        kind: PathKind::Flow,
        closed: true,
        weight: 1.0,
        pts: pts.clone(),
        tangents: Vec::new(),
    };
    let pi = PathIndex::new(&gpath);
    for (i, s) in pi.segs.iter().enumerate() {
        let m = scale(add(s.0, s.1), 0.5);
        let (q, d, t) = pi.closest(m);
        assert!(d < 1e-12 && dist(q, m) < 1e-12);
        let expected_t = pi.cum[i] + 0.5 * dist(s.0, s.1);
        assert!((t - expected_t).abs() < 1e-10, "PathIndex arc length mismatch at seg {i}: {t} vs {expected_t}");
        let (tg, td) = pi.tangent(m);
        assert!(td < 1e-12 && dot(tg, normalize(sub(s.1, s.0))) > 0.999999);
    }
    let tri_face: Vec<u32> = (0..ico.n_faces() as u32).collect();
    let ac = alignment(&pm_ok, &bvh, &tri_face, &gpath);
    assert_eq!(ac.samples, n_pts);
    let dirs: Vec<V3> = (0..ico.n_faces())
        .map(|f| {
            let n = ico.face_normal(f);
            normalize(cross(n, [0.0, 0.0, 1.0]))
        })
        .collect();
    let fa = field_alignment(&ico, &bvh, &dirs, &gpath);
    assert_eq!(fa.samples, n_pts);
    assert!(fa.mean_deg < 2.0, "field_alignment should align with equator: {}", fa.mean_deg);

    // mirror_check on symmetric cube (> LEAF vertices -> segs > LEAF)
    let pm_sym = PolyMesh::from_tri(&icosphere(1.0, 1)); // 42 verts > LEAF
    let mc = mirror_check(&pm_sym, &Plane { axis: 0, offset: 0.0 }, 1e-6);
    assert_eq!(mc.faces_matched, pm_sym.faces.len());

    // features::detect_features_voting with a Feature stroke (stroke_edges uses bvh.closest -> m.triangles[h.prim])
    let guides = Guides {
        version: 1,
        strokes: vec![
            Stroke {
                id: "feat_eq".into(),
                kind: StrokeKind::Feature,
                points: pts.iter().take(6).copied().collect(),
                closed: false,
                weight: 1.0,
                source: Default::default(),
            },
            Stroke {
                id: "flow_eq".into(),
                kind: StrokeKind::Flow,
                points: pts.iter().take(6).copied().collect(),
                closed: false,
                weight: 1.0,
                source: Default::default(),
            },
        ],
        poles: vec![Pole { position: [0.0, 0.0, 1.0], valence: 5, source: Default::default() }],
        ..Default::default()
    };
    let fs = detect_features_voting(&ico, &VotingParams::default(), Some(&guides));
    assert!(!fs.edges.is_empty(), "feature stroke must snap edges onto shuffled icosphere");

    // field::build_constraints & field::apply_poles (both use bvh.closest -> hit.prim)
    let et = EdgeTable::build(&ico.triangles);
    let fr = frames(&ico, &et);
    let fp = FieldParams::default();
    let mut con = build_constraints(&ico, &et, &fr, &fs, Some(&guides), &fp);
    assert!(con.stroke_faces > 0, "flow stroke must constrain faces on shuffled icosphere");
    let (z1, _) = solve(&fr, &con, &fp).unwrap();
    let (applied, skipped) = apply_poles(&ico, &fr, &mut con, &z1, &guides.poles);
    assert!(applied + skipped.len() == 1, "pole must resolve to a valid vertex");
}
