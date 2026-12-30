//! FYM-T5: `clean` on classic broken inputs: open cube, double shell, non-manifold edge,
//! duplicate / degenerate faces, confetti. Each result must be a clean closed manifold of the right size.
use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::{topology_report, TriMesh};

fn run(m: &TriMesh) -> (TriMesh, fymesher_core::clean::CleanReport) {
    clean(m, &CleanParams::default(), &|_| {})
}

fn assert_closed(m: &TriMesh, what: &str) {
    let r = topology_report(m);
    assert!(r.closed_manifold, "{what}: {r:?}");
    assert_eq!(r.components, 1, "{what}: {r:?}");
    assert_eq!(r.isolated_vertices, 0, "{what}: {r:?}");
}

fn append(a: &mut TriMesh, b: &TriMesh) {
    let off = a.n_verts() as u32;
    a.positions.extend_from_slice(&b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn closed_input_is_kept_intact() {
    for m in [cube(), icosphere(1.0, 2)] {
        let (o, rep) = run(&m);
        assert_closed(&o, "closed");
        assert_eq!(o.n_faces(), m.n_faces());
        assert!(rel(o.area(), m.area()) < 1e-9);
        assert_eq!(rep.tris_out, m.n_faces());
    }
}

#[test]
fn open_cube_is_sealed() {
    // drop the two +z triangles: a square hole
    let mut m = cube();
    m.triangles.retain(|t| !(t[0] == 4 && (t[1] == 5 || t[1] == 6)));
    assert_eq!(m.n_faces(), 10);
    assert_eq!(topology_report(&m).boundary_edges, 4);
    let (o, rep) = run(&m);
    assert_closed(&o, "open cube");
    assert_eq!(rep.boundary_edges_final, 0);
    assert!(o.n_faces() >= 12, "hole must be filled, got {} faces", o.n_faces());
    assert!(rel(o.area(), 6.0) < 0.02, "area {}", o.area());
}

#[test]
fn double_shell_keeps_one_shell() {
    // inner sphere inside outer sphere, same orientation: the inner shell is invisible from outside
    let outer = icosphere(1.0, 2);
    let mut m = outer.clone();
    append(&mut m, &icosphere(0.6, 2));
    assert_eq!(topology_report(&m).components, 2);
    // FYM-K1 (changed on purpose): a nested closed shell is a deliberate inner part and is KEPT by default since
    // FYM-K1; dropping it is the aggressive `inner_parts: drop`, which this test pins.
    let p = CleanParams { inner_parts: "drop".into(), ..Default::default() };
    let (o, _) = clean(&m, &p, &|_| {});
    assert_closed(&o, "double shell");
    assert_eq!(o.n_faces(), outer.n_faces());
    assert!(rel(o.area(), outer.area()) < 1e-9, "outer shell kept");
    let (lo, hi) = o.bbox();
    assert!(hi[0] - lo[0] > 1.9, "kept the outer, not the inner, shell");
}

#[test]
fn nonmanifold_edge_is_resolved() {
    // a zero-thickness fin glued to a cube edge: 3 faces on one edge
    let mut m = cube();
    m.positions.push([0.0, -1.5, -1.5]);
    m.triangles.push([1, 0, 8]);
    assert_eq!(topology_report(&m).nonmanifold_edges, 1);
    let (o, _) = run(&m);
    let r = topology_report(&o);
    assert_eq!(r.nonmanifold_edges, 0, "{r:?}");
    assert_eq!(r.inconsistent_edges, 0, "{r:?}");
    assert!(r.closed_manifold, "{r:?}");
    // the fin is visible from outside, so it is kept: the extra face is detached from the shared edge and the
    // resulting hole sealed (a spike over the cube edge). Contract = closed manifold, all 8 cube corners kept.
    let cube_pos = cube().positions;
    assert!(cube_pos.iter().all(|p| o.positions.contains(p)), "cube corners preserved");
    assert!(o.n_faces() >= 12);
}

#[test]
fn duplicate_and_degenerate_faces_are_dropped() {
    let base = icosphere(1.0, 1);
    let mut m = base.clone();
    let dup: Vec<[u32; 3]> = base.triangles[..5].to_vec();
    m.triangles.extend(dup.iter().copied()); // exact duplicates
    m.triangles.extend(dup.iter().map(|t| [t[1], t[2], t[0]])); // rotated duplicates
    m.triangles.push([3, 3, 4]); // index-degenerate
    m.positions.push(m.positions[0]); // coincident vertex (welds onto 0)
    let nv = m.positions.len() as u32 - 1;
    m.triangles.push([0, nv, 5]); // degenerate after weld
    m.triangles.push([0, 1, 1]);
    let (o, rep) = run(&m);
    assert_closed(&o, "dup/degenerate");
    assert_eq!(o.n_faces(), base.n_faces());
    assert!(rel(o.area(), base.area()) < 1e-9);
    assert!(rep.passes[0].degenerate >= 3, "degenerate counted: {}", rep.passes[0].degenerate);
    assert!(rep.passes[0].duplicate >= 5, "duplicates counted: {}", rep.passes[0].duplicate);
}

#[test]
fn confetti_is_removed() {
    // sphere + 200 tiny disjoint floating triangles (some outside, some inside)
    let base = icosphere(1.0, 2);
    let mut m = base.clone();
    let mut s = 12345u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    for _ in 0..200 {
        let c = [rnd() * 6.0, rnd() * 6.0, rnd() * 6.0];
        let b = m.n_verts() as u32;
        m.positions.push(c);
        m.positions.push([c[0] + 0.01, c[1], c[2]]);
        m.positions.push([c[0], c[1] + 0.01, c[2] + 0.005]);
        m.triangles.push([b, b + 1, b + 2]);
    }
    let (o, _) = run(&m);
    assert_closed(&o, "confetti");
    assert_eq!(o.n_faces(), base.n_faces());
    assert!(rel(o.area(), base.area()) < 1e-9);
}

#[test]
fn unwelded_triangle_soup_welds_back() {
    // every triangle with its own 3 vertices (typical raw export)
    let base = icosphere(1.0, 2);
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for t in &base.triangles {
        let b = pos.len() as u32;
        for &v in t {
            pos.push(base.positions[v as usize]);
        }
        tri.push([b, b + 1, b + 2]);
    }
    let (o, rep) = run(&TriMesh::new(pos, tri));
    assert_closed(&o, "soup");
    assert_eq!((o.n_verts(), o.n_faces()), (base.n_verts(), base.n_faces()));
    assert_eq!(rep.welded_verts, base.n_verts());
}

#[test]
fn weld_tolerance_is_pinned() {
    // Base positions snapped to multiples of the default weld cell, so +-2e-7 jitter (0.2 cell) can never cross a
    // cell boundary, while a 1e-4 offset (100 cells) always does. Kills weld default 1e-6 -> 1e-12 and -> 1e-2.
    let snap = |x: f64| (x / 1e-6).round() * 1e-6;
    let mut base = icosphere(1.0, 2);
    for p in &mut base.positions {
        *p = p.map(snap);
    }
    let soup = |f: &dyn Fn(usize, usize, usize) -> f64| {
        let mut pos = Vec::new();
        let mut tri = Vec::new();
        for (ti, t) in base.triangles.iter().enumerate() {
            let b = pos.len() as u32;
            for (c, &v) in t.iter().enumerate() {
                let mut p = base.positions[v as usize];
                for (k, pk) in p.iter_mut().enumerate() {
                    *pk += f(ti, c, k);
                }
                pos.push(p);
            }
            tri.push([b, b + 1, b + 2]);
        }
        TriMesh::new(pos, tri)
    };
    // (a) jitter +-2e-7 welds back (deterministic sign pattern, both signs hit every vertex across its triangles)
    let jit = soup(&|ti, c, k| if (ti * 7 + c * 3 + k) % 2 == 0 { 2e-7 } else { -2e-7 });
    let (o, rep) = run(&jit);
    assert_closed(&o, "jittered soup");
    assert_eq!((o.n_verts(), o.n_faces()), (base.n_verts(), base.n_faces()));
    assert_eq!(rep.welded_verts, base.n_verts());
    // (b) alternate triangles offset by 1e-4 along x: shared vertices must NOT weld
    let off = soup(&|ti, _, k| if k == 0 && ti % 2 == 1 { 1e-4 } else { 0.0 });
    let (_, rep) = run(&off); // default params
    assert!(rep.welded_verts > base.n_verts(), "1e-4 offset must not weld: {} verts vs base {}", rep.welded_verts, base.n_verts());
}

#[test]
fn empty_and_tiny_inputs_do_not_panic() {
    let (o, _) = run(&TriMesh::default());
    assert_eq!(o.n_faces(), 0);
    let one = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let _ = run(&one); // result unspecified; must return
    let nan = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![]);
    let (o, _) = run(&nan);
    assert_eq!(o.n_faces(), 0);
}
