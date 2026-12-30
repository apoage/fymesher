//! FYM-T17: pins for `clean` internals that REV-FYM-M1b found unpinned (partner repair, centroid/normal arithmetic).
use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::{topology_report, TriMesh};
use std::collections::HashMap;

/// Boundary surface of a voxel set on a non-uniform grid (xs/ys/zs = cell boundaries), outward-oriented, shared
/// vertices. `solid(i,j,k)` says whether cell (i,j,k) is filled.
fn voxel_surface(xs: &[f64], ys: &[f64], zs: &[f64], solid: &dyn Fn(i64, i64, i64) -> bool) -> TriMesh {
    let (nx, ny, nz) = (xs.len() as i64 - 1, ys.len() as i64 - 1, zs.len() as i64 - 1);
    let s = |i: i64, j: i64, k: i64| i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && solid(i, j, k);
    let mut vid: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tri: Vec<[u32; 3]> = Vec::new();
    let mut v = |a: i64, b: i64, c: i64| -> u32 {
        *vid.entry((a, b, c)).or_insert_with(|| {
            pos.push([xs[a as usize], ys[b as usize], zs[c as usize]]);
            pos.len() as u32 - 1
        })
    };
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                if !s(i, j, k) {
                    continue;
                }
                // (axis, sign, neighbour)
                for (ax, sg) in [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)] {
                    let mut d = [0i64; 3];
                    d[ax] = sg;
                    if s(i + d[0], j + d[1], k + d[2]) {
                        continue;
                    }
                    let base = [i, j, k];
                    let off = if sg > 0 { 1 } else { 0 };
                    let (u, w) = ((ax + 1) % 3, (ax + 2) % 3);
                    let mut corner = |du: i64, dw: i64| {
                        let mut c = base;
                        c[ax] += off;
                        c[u] += du;
                        c[w] += dw;
                        v(c[0], c[1], c[2])
                    };
                    let (a, b, c, e) = (corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1));
                    // (u,w,ax) is right-handed: u x w = +ax
                    if sg > 0 {
                        tri.push([a, b, c]);
                        tri.push([a, c, e]);
                    } else {
                        tri.push([a, c, b]);
                        tri.push([a, e, c]);
                    }
                }
            }
        }
    }
    TriMesh::new(pos, tri)
}

fn slotted_block(slot_w: f64) -> TriMesh {
    // 4x4x4 block, with a blind slot of width `slot_w` in x, y-extent 2, depth 3 of 4 from the top (+z).
    let xs = [0.0, 1.5, 1.5 + slot_w, 3.0 + slot_w];
    let ys = [0.0, 1.0, 3.0, 4.0];
    let zs = [0.0, 1.0, 4.0];
    voxel_surface(&xs, &ys, &zs, &|i, j, k| !(i == 1 && j == 1 && k == 1))
}

fn run(m: &TriMesh) -> (TriMesh, fymesher_core::clean::CleanReport) {
    clean(m, &CleanParams::default(), &|_| {})
}

fn assert_closed(m: &TriMesh, what: &str) {
    let r = topology_report(m);
    assert!(r.closed_manifold, "{what}: {r:?}");
    assert_eq!(r.components, 1, "{what}: {r:?}");
    // outward orientation: a normal-sign mutant flips every face and gives a negative volume (FYM-T17 S1)
    let vol: f64 = m
        .triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum();
    assert!(vol > 0.0, "{what}: signed volume {vol} must be positive (outward-oriented)");
}

/// S1: slots narrower than `slab_max` (0.03) leave deep wall faces that k3 cannot see but the partner rule adds
/// (facing wall within the slab). The partner block runs and adds faces; the result is the closed 92-face input.
#[test]
fn partner_repair_runs_on_narrow_slot() {
    for (w, partner0, k3_0) in [(0.01, vec![2, 0], vec![2, 3, 0]), (0.02, vec![1, 0], vec![3, 2, 2, 0])] {
        let m = slotted_block(w);
        assert!(topology_report(&m).closed_manifold);
        assert_eq!(m.n_faces(), 92);
        let (o, rep) = run(&m);
        assert_closed(&o, "slotted block");
        assert_eq!(o.n_faces(), 92, "w={w}");
        let p = &rep.passes[0];
        assert!(p.partner_added_per_round.iter().sum::<usize>() > 0, "w={w}: partner must add faces: {:?}", p.partner_added_per_round);
        assert_eq!(p.partner_added_per_round, partner0, "w={w}");
        // S2: per-pass counters depend on face centroid/normal arithmetic (ray origins/directions)
        assert_eq!(p.k3_added_per_round, k3_0, "w={w}");
    }
}

/// Wide slot (0.05 > slab_max): k3 alone recovers everything, the partner rule never runs (front empty).
#[test]
fn wide_slot_is_k3_only() {
    let (o, rep) = run(&slotted_block(0.05));
    assert_closed(&o, "wide slot");
    assert_eq!(o.n_faces(), 92);
    let p = &rep.passes[0];
    assert!(p.partner_added_per_round.is_empty());
    assert_eq!(p.k3_added_per_round, vec![2, 1, 1, 1, 2]);
}

/// Slot whose left wall is only `wall` thick (< slab_max): the outer skin sits right behind the slot wall.
fn thin_wall_slot(wall: f64, slot_w: f64) -> TriMesh {
    let xs = [0.0, wall, wall + slot_w, 3.0];
    let ys = [0.0, 1.0, 3.0, 4.0];
    let zs = [0.0, 1.0, 4.0];
    voxel_surface(&xs, &ys, &zs, &|i, j, k| !(i == 1 && j == 1 && k == 1))
}

/// S1 (guard side): the facing wall `h` is itself dropped but has a kept skin 0.02 behind it, so the partner
/// guard (ray from h's OWN centroid backwards) must reject the candidate. A guard that uses another face's
/// centroid (mutant MD) would add it. Outcome stays the closed 92-face block: patches close the slot floor.
#[test]
fn partner_guard_rejects_hidden_inner_skin() {
    let m = thin_wall_slot(0.02, 0.015);
    let (o, rep) = run(&m);
    assert_closed(&o, "thin-wall slot");
    assert_eq!(o.n_faces(), 92);
    let p = &rep.passes[0];
    assert_eq!(p.partner_added_per_round, vec![0]);
    assert_eq!(p.k3_added_per_round, vec![3, 0]);
    assert_eq!(p.patch_faces, 7);
}
