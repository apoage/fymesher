//! FYM-G9v: property-style contract test for `close::close_handles` on generated closed, open, and high-genus meshes:
//! (1) the output is watertight and manifold (`closed_manifold`, `HalfEdgeMesh::from_mesh` Ok, `io::validate` Ok),
//! (2) no exterior face of the input moves more than the documented projection tolerance (`project_cells * cell`),
//! (3) idempotent on closed inputs (and on the closed result of a prior `close_handles` call).
use fymesher_core::bvh::Bvh;
use fymesher_core::close::{close_handles, CloseParams};
use fymesher_core::halfedge::{topology_report, HalfEdgeMesh};
use fymesher_core::io::validate;
use fymesher_core::math::{add, scale};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::TriMesh;
use std::collections::HashMap;

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn usize(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 33) as usize) % n
    }
}

fn assert_bit_identical(a: &TriMesh, b: &TriMesh, label: &str) {
    assert_eq!(a.triangles, b.triangles, "{label}: triangles differ");
    assert_eq!(a.positions.len(), b.positions.len(), "{label}: vertex count differs");
    for (i, (p, q)) in a.positions.iter().zip(&b.positions).enumerate() {
        for k in 0..3 {
            assert_eq!(p[k].to_bits(), q[k].to_bits(), "{label}: vertex {i} axis {k} differs ({} vs {})", p[k], q[k]);
        }
    }
}

fn assert_watertight_manifold(m: &TriMesh, label: &str) {
    let r = topology_report(m);
    assert!(r.closed_manifold, "{label}: not closed manifold: {r:?}");
    assert_eq!(r.boundary_edges, 0, "{label}: boundary edges: {r:?}");
    assert_eq!(r.nonmanifold_edges, 0, "{label}: nonmanifold edges: {r:?}");
    assert_eq!(r.inconsistent_edges, 0, "{label}: inconsistent edges: {r:?}");
    assert_eq!(r.degenerate_faces, 0, "{label}: degenerate faces: {r:?}");
    assert_eq!(r.isolated_vertices, 0, "{label}: isolated vertices: {r:?}");
    assert!(HalfEdgeMesh::from_mesh(m).is_ok(), "{label}: HalfEdgeMesh::from_mesh failed");
    assert!(validate(m).is_ok(), "{label}: io::validate failed");
}

fn perturbed_sphere(rng: &mut Lcg, subdiv: u32) -> TriMesh {
    let mut m = icosphere(1.0, subdiv);
    let sx = 0.8 + 0.5 * rng.f01();
    let sy = 0.8 + 0.5 * rng.f01();
    let sz = 0.8 + 0.5 * rng.f01();
    let ax = rng.f01() * std::f64::consts::TAU;
    let ay = rng.f01() * std::f64::consts::TAU;
    let bump = 0.08 * rng.f01();
    for p in &mut m.positions {
        let r = 1.0 + bump * (2.0 * p[0] + ax).sin() * (2.0 * p[1] + ay).cos();
        *p = [p[0] * sx * r, p[1] * sy * r, p[2] * sz * r];
    }
    m
}

fn face_centroid_dists(input: &TriMesh, target: &TriMesh, skip: &dyn Fn(usize) -> bool) -> (f64, f64) {
    let bvh = Bvh::from_mesh(target);
    let mut worst = 0.0f64;
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for f in 0..input.n_faces() {
        if skip(f) {
            continue;
        }
        let (a, b, c) = input.tri(f);
        let centroid = scale(add(add(a, b), c), 1.0 / 3.0);
        let h = bvh.closest(centroid).expect("non-empty target mesh");
        let d = h.dist2.sqrt();
        worst = worst.max(d);
        sum += d;
        n += 1;
    }
    (worst, if n > 0 { sum / n as f64 } else { 0.0 })
}

/// Voxel slab (0.6 x 0.24 x 0.6) with `n_holes` narrow through-holes along y (genus = n_holes).
fn holed_slab(n_holes: usize) -> (TriMesh, f64) {
    let cell = 0.02;
    let (nx, ny, nz) = (30usize, 12usize, 30usize);
    let pad = 2usize;
    let d = [nx + 2 * pad, ny + 2 * pad, nz + 2 * pad];
    let idx = |x: usize, y: usize, z: usize| (z * d[1] + y) * d[0] + x;
    let mut solid = vec![false; d[0] * d[1] * d[2]];
    for z in pad..pad + nz {
        for y in pad..pad + ny {
            for x in pad..pad + nx {
                let hole = (0..n_holes).any(|k| {
                    let x0 = pad + 4 + 5 * k;
                    x == x0 && (pad + 10..pad + 16).contains(&z)
                });
                if !hole {
                    solid[idx(x, y, z)] = true;
                }
            }
        }
    }
    let mut vid: HashMap<[usize; 3], u32> = HashMap::new();
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut vert = |c: [usize; 3], pos: &mut Vec<[f64; 3]>| -> u32 {
        *vid.entry(c).or_insert_with(|| {
            pos.push([c[0] as f64 * cell, c[1] as f64 * cell, c[2] as f64 * cell]);
            (pos.len() - 1) as u32
        })
    };
    for z in 0..d[2] {
        for y in 0..d[1] {
            for x in 0..d[0] {
                if !solid[idx(x, y, z)] {
                    continue;
                }
                for axis in 0..3 {
                    for dir in [0usize, 1] {
                        let mut c = [x, y, z];
                        let outside = if dir == 0 {
                            c[axis] == 0 || {
                                c[axis] -= 1;
                                !solid[idx(c[0], c[1], c[2])]
                            }
                        } else {
                            c[axis] + 1 >= d[axis] || {
                                c[axis] += 1;
                                !solid[idx(c[0], c[1], c[2])]
                            }
                        };
                        if !outside {
                            continue;
                        }
                        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                        let mut base = [x, y, z];
                        base[axis] += dir;
                        let corner = |du: usize, dv: usize| {
                            let mut k = base;
                            k[u] += du;
                            k[v] += dv;
                            k
                        };
                        let ids: Vec<u32> = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)]
                            .iter()
                            .map(|&k| vert(k, &mut pos))
                            .collect();
                        if dir == 1 {
                            tris.push([ids[0], ids[1], ids[2]]);
                            tris.push([ids[0], ids[2], ids[3]]);
                        } else {
                            tris.push([ids[0], ids[2], ids[1]]);
                            tris.push([ids[0], ids[3], ids[2]]);
                        }
                    }
                }
            }
        }
    }
    (TriMesh::new(pos, tris), cell)
}

#[test]
fn close_contract_watertight_bounded_move_and_idempotent_on_generated_meshes() {
    let mut rng = Lcg(0xC105_E690_1234_5678);

    // (A) Closed low-genus inputs: idempotent (must not trigger, byte-identical output, still watertight manifold)
    let closed_cases = [
        ("cube", cube()),
        ("ico1", icosphere(1.0, 1)),
        ("ico2", icosphere(2.0, 2)),
        ("perturbed_0", perturbed_sphere(&mut rng, 1)),
        ("perturbed_1", perturbed_sphere(&mut rng, 2)),
        ("perturbed_2", perturbed_sphere(&mut rng, 2)),
    ];
    for (name, m) in &closed_cases {
        let (cm, st) = close_handles(m, &CloseParams::default());
        assert!(!st.triggered, "{name}: closed genus-0 mesh should not trigger close_handles");
        assert_bit_identical(m, &cm, name);
        assert_watertight_manifold(&cm, name);
    }

    // (B) Open generated meshes (small holes removed from perturbed spheres): close_handles triggers, produces a
    // watertight manifold, moves no input face beyond the documented projection tolerance (`project_cells * cell`),
    // and is idempotent when invoked a second time on the closed result.
    let p_open = CloseParams { cell_rel: 0.04, ..CloseParams::default() };
    for case in 0..6 {
        let mut m = perturbed_sphere(&mut rng, 2);
        // remove 1 or 2 triangles to create small open boundary hole(s)
        let n_drop = 1 + (case % 2);
        for _ in 0..n_drop {
            let f = rng.usize(m.n_faces());
            m.triangles.swap_remove(f);
        }
        assert!(topology_report(&m).boundary_edges > 0, "open_{case}: fixture must be open");
        let (cm, st) = close_handles(&m, &p_open);
        assert!(st.triggered, "open_{case}: must trigger on open mesh");
        assert_eq!(st.boundary_edges_out, 0, "open_{case}: {st:?}");
        assert_watertight_manifold(&cm, &format!("open_{case}"));
        let tol = p_open.project_cells * st.cell;
        let (worst, mean) = face_centroid_dists(&m, &cm, &|_| false);
        assert!(
            worst <= tol,
            "open_{case}: input face moved {worst:.6} > documented tolerance {tol:.6} (project_cells={} * cell={:.6})",
            p_open.project_cells,
            st.cell
        );
        // projection snaps vertices onto the input surface, so mean face displacement stays far below half a cell
        assert!(
            mean <= 0.25 * st.cell,
            "open_{case}: mean input face displacement {mean:.6} > 0.25 * cell ({:.6}); projection broken?",
            0.25 * st.cell
        );
        assert!(st.projected_share > 0.5, "open_{case}: projected_share too low: {}", st.projected_share);
        // idempotent on the closed output
        let (cm2, st2) = close_handles(&cm, &p_open);
        assert!(!st2.triggered, "open_{case}: second call on closed output must not trigger: {st2:?}");
        assert_bit_identical(&cm, &cm2, &format!("open_{case} second call"));
    }

    // (C) High-genus holed slabs (4 and 5 narrow through-holes): triggers via chi_trigger, closes handles to genus 0,
    // watertight manifold, exterior faces stay within documented tolerance, and second call is idempotent.
    for n_holes in [4usize, 5] {
        let (m, cell) = holed_slab(n_holes);
        let diag = m.bbox_diag();
        let p = CloseParams { cell_rel: cell / diag, ..CloseParams::default() };
        let (cm, st) = close_handles(&m, &p);
        assert!(st.triggered, "slab_{n_holes}: must trigger on genus-{n_holes} slab");
        assert_eq!(st.chi_out, 2, "slab_{n_holes}: expected genus-0 closed result, got {st:?}");
        assert_watertight_manifold(&cm, &format!("slab_{n_holes}"));
        let (lo, hi) = m.bbox();
        let tol = p.project_cells * st.cell;
        // faces lying on the outer bounding box of the slab (not inside the narrow filled through-holes)
        let (worst_outer, mean_outer) = face_centroid_dists(&m, &cm, &|f| {
            let (a, b, c) = m.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            let on_box = (0..3).any(|k| (cen[k] - lo[k]).abs() < 1e-6 || (cen[k] - hi[k]).abs() < 1e-6);
            !on_box
        });
        assert!(
            worst_outer <= tol,
            "slab_{n_holes}: outer face moved {worst_outer:.6} > documented tolerance {tol:.6}"
        );
        assert!(
            mean_outer <= 0.25 * st.cell,
            "slab_{n_holes}: mean outer face displacement {mean_outer:.6} > 0.25 * cell"
        );
        assert!(st.projected_share > 0.5, "slab_{n_holes}: projected_share too low: {}", st.projected_share);
        let (cm2, st2) = close_handles(&cm, &p);
        assert!(!st2.triggered, "slab_{n_holes}: second call must not trigger: {st2:?}");
        assert_bit_identical(&cm, &cm2, &format!("slab_{n_holes} second call"));
    }
}
