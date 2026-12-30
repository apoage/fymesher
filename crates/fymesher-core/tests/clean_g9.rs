//! FYM-G9 (N2 of REV-FYM-T5b): the weld pin of clean_edge_cases.rs is a band; weld 1e-3 and 1e-4 survived it.
//! Decision: tighten the TEST to the real behaviour (the weld itself is correct: cell = round(x / w), no defect
//! hidden). The exact expected count is derived from the topology (distinct (vertex, parity) pairs), not a magic number.
use fymesher_core::clean::{clean, CleanParams, CleanReport};
use fymesher_core::halfedge::{topology_report, HalfEdgeMesh};
use fymesher_core::io::{save_glb, validate};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::TriMesh;
use std::collections::HashSet;

fn soup(base: &TriMesh, f: &dyn Fn(usize, usize) -> f64) -> TriMesh {
    let (mut pos, mut tri) = (Vec::new(), Vec::new());
    for (ti, t) in base.triangles.iter().enumerate() {
        let b = pos.len() as u32;
        for &v in t {
            let mut p = base.positions[v as usize];
            p[0] += f(ti, 0);
            pos.push(p);
        }
        tri.push([b, b + 1, b + 2]);
    }
    TriMesh::new(pos, tri)
}

#[test]
fn weld_tolerance_exact_count_kills_the_n2_survivors() {
    let snap = |x: f64| (x / 1e-6).round() * 1e-6;
    let mut base = icosphere(1.0, 2);
    for p in &mut base.positions {
        *p = p.map(snap);
    }
    // Expected welded count when odd triangles are displaced by more than one default cell: a vertex shared by
    // even and odd triangles splits in two; one used by one parity only stays one.
    let mut pairs = HashSet::new();
    for (ti, t) in base.triangles.iter().enumerate() {
        for &v in t {
            pairs.insert((v, ti % 2));
        }
    }
    let expect = pairs.len();
    assert!(expect > base.n_verts(), "fixture must have split vertices: {expect} vs {}", base.n_verts());
    // 1e-4 = 100 default cells; 3e-5 = 30 cells and a non-multiple of 1e-4, so w = 1e-4 / 1e-3 / 1e-2 cannot reproduce it
    for off in [1e-4, 3e-5, 2e-5] {
        let m = soup(&base, &|ti, k| if k == 0 && ti % 2 == 1 { off } else { 0.0 });
        let (_, rep) = clean(&m, &CleanParams::default(), &|_| {});
        assert_eq!(rep.welded_verts, expect, "offset {off}: default weld must keep the two copies apart exactly");
    }
    // red-first evidence in the test itself: the N2 survivors (weld 1e-3 / 1e-4 / 2e-4) now produce a different count
    for w in [1e-4, 2e-4, 1e-3] {
        let m = soup(&base, &|ti, k| if k == 0 && ti % 2 == 1 { 3e-5 } else { 0.0 });
        let p = CleanParams { weld: w, ..CleanParams::default() };
        let (_, rep) = clean(&m, &p, &|_| {});
        assert_ne!(rep.welded_verts, expect, "weld {w} must be told apart from the default");
    }
    // and jitter well inside one cell (<= 0.2 cell) welds back to exactly the base vertex count
    let jit = soup(&base, &|ti, k| if k == 0 { if ti % 2 == 0 { 2e-7 } else { -2e-7 } } else { 0.0 });
    let (_, rep) = clean(&jit, &CleanParams::default(), &|_| {});
    assert_eq!(rep.welded_verts, base.n_verts());
}

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn torus(nu: usize, nv: usize, r_maj: f64, r_min: f64) -> TriMesh {
    let mut pos = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let u = i as f64 / nu as f64 * std::f64::consts::TAU;
            let v = j as f64 / nv as f64 * std::f64::consts::TAU;
            pos.push([(r_maj + r_min * v.cos()) * u.cos(), (r_maj + r_min * v.cos()) * u.sin(), r_min * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut tri = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            tri.push([a, b, c]);
            tri.push([a, c, d]);
        }
    }
    TriMesh::new(pos, tri)
}

fn append_mesh(a: &mut TriMesh, b: &TriMesh, shift: [f64; 3]) {
    let off = a.n_verts() as u32;
    a.positions.extend(b.positions.iter().map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]));
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

fn bumpy_sphere(rng: &mut Lcg, subdiv: u32) -> TriMesh {
    let mut m = icosphere(1.0, subdiv);
    let sx = 0.8 + 0.6 * rng.f01();
    let sy = 0.8 + 0.6 * rng.f01();
    let sz = 0.8 + 0.6 * rng.f01();
    let ph = rng.f01() * std::f64::consts::TAU;
    for p in &mut m.positions {
        let r = 1.0 + 0.12 * (2.0 * p[0] + ph).sin() * (2.0 * p[2] - ph).cos();
        *p = [p[0] * sx * r, p[1] * sy * r, p[2] * sz * r];
    }
    m
}

fn assert_clean_validity(out: &TriMesh, rep: &CleanReport, label: &str) {
    let r = topology_report(out);
    assert_eq!(r.nonmanifold_edges, 0, "{label}: nonmanifold edges: {r:?}");
    assert_eq!(r.inconsistent_edges, 0, "{label}: inconsistent edges: {r:?}");
    assert_eq!(r.degenerate_faces, 0, "{label}: degenerate faces: {r:?}");
    assert_eq!(r.isolated_vertices, 0, "{label}: isolated vertices: {r:?}");
    assert_eq!(r.faces, rep.tris_out, "{label}: report tris_out disagrees with mesh");
    assert_eq!(r.boundary_edges, rep.boundary_edges_final, "{label}: report boundary_edges_final disagrees with mesh");
    let last = rep.passes.last().expect("at least one pass");
    assert_eq!(last.tris_out, out.n_faces(), "{label}: last pass tris_out mismatch");
    assert_eq!(last.boundary_edges_final, r.boundary_edges, "{label}: last pass boundary mismatch");
    assert!(HalfEdgeMesh::from_mesh(out).is_ok(), "{label}: HalfEdgeMesh::from_mesh failed");
    if out.n_faces() > 0 {
        assert!(validate(out).is_ok(), "{label}: io::validate failed");
    }
}

fn assert_byte_identical(a: &TriMesh, b: &TriMesh, tmp: &std::path::Path, label: &str) {
    assert_eq!(a.triangles, b.triangles, "{label}: triangles differ on second clean");
    assert_eq!(a.positions.len(), b.positions.len(), "{label}: vertex count differs on second clean");
    for (i, (p, q)) in a.positions.iter().zip(&b.positions).enumerate() {
        for k in 0..3 {
            assert_eq!(
                p[k].to_bits(),
                q[k].to_bits(),
                "{label}: vertex {i} axis {k} bit mismatch ({} vs {})",
                p[k],
                q[k]
            );
        }
    }
    let p1 = tmp.join("a.glb");
    let p2 = tmp.join("b.glb");
    save_glb(&p1, a).unwrap();
    save_glb(&p2, b).unwrap();
    assert_eq!(
        std::fs::read(&p1).unwrap(),
        std::fs::read(&p2).unwrap(),
        "{label}: serialized GLB bytes differ between clean(x) and clean(clean(x))"
    );
}

#[test]
fn clean_contract_idempotent_valid_and_monotone_on_generated_meshes() {
    let tmp = std::env::temp_dir().join(format!("fym_clean_g9_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let mut rng = Lcg(0xC1EA_4690_ABCD_EF01);
    let p = CleanParams::default();

    // (A) Valid closed manifold inputs: output valid, face count never increases, clean(clean(x)) == clean(x) byte-identical.
    let mut flipped = bumpy_sphere(&mut rng, 1);
    for t in &mut flipped.triangles {
        t.swap(1, 2);
    }
    let mut two_spheres = icosphere(0.8, 1);
    append_mesh(&mut two_spheres, &icosphere(0.7, 1), [3.0, 0.0, 0.0]);
    let closed_cases: Vec<(&str, TriMesh)> = vec![
        ("cube", cube()),
        ("ico1", icosphere(1.0, 1)),
        ("ico2", icosphere(1.5, 2)),
        ("bumpy1", bumpy_sphere(&mut rng, 1)),
        ("bumpy2", bumpy_sphere(&mut rng, 2)),
        ("torus", torus(10, 8, 2.0, 0.6)),
        ("flipped_bumpy", flipped),
        ("two_spheres", two_spheres),
    ];
    for (name, m) in &closed_cases {
        assert!(topology_report(m).closed_manifold, "{name}: fixture must be valid closed manifold");
        let (out1, rep1) = clean(m, &p, &|_| {});
        assert_clean_validity(&out1, &rep1, name);
        assert!(out1.n_faces() > 0, "{name}: valid closed mesh must not vanish");
        assert!(
            out1.n_faces() <= m.n_faces(),
            "{name}: face count increased on valid closed input ({} -> {})",
            m.n_faces(),
            out1.n_faces()
        );
        let (out2, rep2) = clean(&out1, &p, &|_| {});
        assert_clean_validity(&out2, &rep2, &format!("{name} (pass 2)"));
        assert_byte_identical(&out1, &out2, &tmp, name);
    }

    // (B) Dirty / broken inputs: output passes validity report and clean(clean(x)) == clean(x) byte-identical.
    let mut open_cube = cube();
    open_cube.triangles.truncate(10);
    let mut open_ico = icosphere(1.0, 2);
    open_ico.triangles.truncate(open_ico.n_faces() - 3);
    let mut dbl = bumpy_sphere(&mut rng, 2);
    append_mesh(&mut dbl, &icosphere(0.55, 1), [0.0, 0.0, 0.0]);
    let mut confetti = icosphere(1.0, 1);
    for _ in 0..30 {
        let c = [(rng.f01() - 0.5) * 5.0, (rng.f01() - 0.5) * 5.0, (rng.f01() - 0.5) * 5.0];
        let b = confetti.n_verts() as u32;
        confetti.positions.extend_from_slice(&[c, [c[0] + 0.02, c[1], c[2]], [c[0], c[1] + 0.02, c[2] + 0.01]]);
        confetti.triangles.push([b, b + 1, b + 2]);
    }
    let mut dups = icosphere(1.0, 1);
    let extra: Vec<[u32; 3]> = dups.triangles[..4].to_vec();
    dups.triangles.extend(extra.iter().map(|t| [t[1], t[2], t[0]]));
    dups.triangles.extend(extra.iter().map(|t| [t[0], t[2], t[1]]));
    dups.triangles.push([0, 0, 1]);
    let mut fin = cube();
    fin.positions.push([0.0, -1.4, -1.4]);
    fin.triangles.push([1, 0, 8]);
    let jitter_soup = soup(&bumpy_sphere(&mut rng, 1), &|ti, k| if k == 0 && ti.is_multiple_of(2) { 1e-7 } else { 0.0 });
    let mut combined = bumpy_sphere(&mut rng, 2);
    combined.triangles.truncate(combined.n_faces() - 2);
    append_mesh(&mut combined, &icosphere(0.5, 1), [0.0, 0.0, 0.0]);
    combined.triangles.push([0, 0, 2]);
    combined.triangles.push(combined.triangles[0]);

    let dirty_cases: Vec<(&str, TriMesh)> = vec![
        ("open_cube", open_cube),
        ("open_ico", open_ico),
        ("double_shell", dbl),
        ("confetti", confetti),
        ("dups_and_degen", dups),
        ("nonmanifold_fin", fin),
        ("jitter_soup", jitter_soup),
        ("combined_dirty", combined),
    ];
    for (name, m) in &dirty_cases {
        let (out1, rep1) = clean(m, &p, &|_| {});
        assert_clean_validity(&out1, &rep1, name);
        let (out2, rep2) = clean(&out1, &p, &|_| {});
        assert_clean_validity(&out2, &rep2, &format!("{name} (pass 2)"));
        assert_byte_identical(&out1, &out2, &tmp, name);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

// ---- FYM-T40 (mutant G5 of GLM-R10b): the orientation-fix pass was never exercised by the generated inputs ------------

/// A closed sphere is oriented by visibility before `fix_orientation` runs, so the pass only acts where both sides are
/// visible: an open generated sheet with isolated reversed triangles. With the pass on, clean keeps every face, flips
/// exactly the reversed ones and the result is consistently oriented (all normals on one side, no inconsistent edge);
/// with `fix_orientation: false` the reversed triangles are dropped instead. Removing the pass makes the first
/// assertions red.
#[test]
fn clean_restores_consistent_orientation_of_generated_sheets_with_reversed_triangles() {
    let mut rng = Lcg(0x0F11_9E57_0000_0007);
    for (n, n_rev) in [(6usize, 2usize), (8, 3), (10, 4)] {
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        let mut pos = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                pos.push([i as f64, j as f64, 0.0]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..n {
            for i in 0..n {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        // reverse interior triangles that share no vertex with each other (so each is an isolated flipped face)
        let mut reversed: Vec<usize> = Vec::new();
        let mut used = HashSet::new();
        while reversed.len() < n_rev {
            let f = (rng.next_u64() % tris.len() as u64) as usize;
            let t = tris[f];
            let interior = t.iter().all(|&v| {
                let (i, j) = (v as usize % (n + 1), v as usize / (n + 1));
                i > 0 && j > 0 && i < n && j < n
            });
            if interior && t.iter().all(|v| !used.contains(v)) {
                // also keep clear of the neighbours' vertices: mark the whole 1-ring
                for g in &tris {
                    if g.iter().any(|v| t.contains(v)) {
                        used.extend(g.iter().copied());
                    }
                }
                reversed.push(f);
            }
        }
        for &f in &reversed {
            tris[f].swap(1, 2);
        }
        let sheet = TriMesh::new(pos, tris);
        assert!(topology_report(&sheet).inconsistent_edges >= 3 * n_rev, "n={n}: fixture must have inconsistent edges");

        let on = CleanParams { seal: false, passes: 1, ..CleanParams::default() };
        let (out, rep) = clean(&sheet, &on, &|_| {});
        assert_eq!(rep.passes[0].orientation_flipped_tris, n_rev, "n={n}: exactly the reversed triangles are flipped");
        assert_eq!(rep.passes[0].inconsistent_dropped_tris, 0, "n={n}");
        assert_eq!(out.n_faces(), sheet.n_faces(), "n={n}: no face may be lost");
        assert_clean_validity(&out, &rep, &format!("sheet n={n}")); // inconsistent_edges == 0
        let up = |t: &[u32; 3]| {
            let (a, b, c) = (out.positions[t[0] as usize], out.positions[t[1] as usize], out.positions[t[2] as usize]);
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0.0
        };
        let ups = out.triangles.iter().filter(|t| up(t)).count();
        assert!(ups == 0 || ups == out.n_faces(), "n={n}: normals must all face the same side ({ups} of {})", out.n_faces());

        let off = CleanParams { fix_orientation: false, ..on.clone() };
        let (o2, r2) = clean(&sheet, &off, &|_| {});
        assert_eq!(r2.passes[0].orientation_flipped_tris, 0, "n={n}");
        assert!(o2.n_faces() < sheet.n_faces(), "n={n}: without the pass the inconsistent triangles are dropped");
    }
}

// ------------------------------------------------------------------------------------------------ FYM-STR7
/// Moebius strip whose seam lies between a LONG first segment and a SHORT last one: the strip cannot be oriented, one
/// of the two seam faces must go, and it has to be the smaller one.
#[test]
fn str6_m8_clean_orientation_drops_the_smaller_inconsistent_face() {
    let n = 24usize;
    // parameter of each cross section: segment 0 is 3 times as long as the others
    let len: Vec<f64> = (0..n).map(|i| if i == 0 { 3.0 } else if i == n - 1 { 0.4 } else { 1.0 }).collect();
    let total: f64 = len.iter().sum();
    let mut u = 0.0;
    let mut pos = Vec::new();
    for l in &len {
        let a = u / total * std::f64::consts::TAU;
        for w in [-0.3, 0.3] {
            let r = 2.0 + w * (a / 2.0).cos();
            pos.push([r * a.cos(), r * a.sin(), w * (a / 2.0).sin()]);
        }
        u += l;
    }
    let mut tris = Vec::new();
    for i in 0..n {
        let (a, b) = (2 * i as u32, 2 * i as u32 + 1);
        let (c, d) = if i + 1 < n { (a + 2, b + 2) } else { (1, 0) };
        tris.push([a, c, d]);
        tris.push([a, d, b]);
    }
    let strip = TriMesh::new(pos, tris);
    let area = |p: [[f64; 3]; 3]| {
        let (u, v): (Vec<f64>, Vec<f64>) = (0..3).map(|k| (p[1][k] - p[0][k], p[2][k] - p[0][k])).unzip();
        let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        0.5 * c.iter().map(|x| x * x).sum::<f64>().sqrt()
    };
    let pts = |m: &TriMesh, f: usize| m.triangles[f].map(|v| m.positions[v as usize]);
    let p = CleanParams { seal: false, passes: 1, ..CleanParams::default() };
    let (out, rep) = clean(&strip, &p, &|_| {});
    let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("str7_moebius.obj");
    fymesher_core::io::save(&file, &out).unwrap();
    let out = fymesher_core::io::load(&file).unwrap();
    assert!(rep.passes[0].inconsistent_dropped_tris > 0, "fixture: something must be dropped");
    assert_eq!(topology_report(&out).inconsistent_edges, 0);
    let kept = |f: usize| {
        let want = pts(&strip, f);
        (0..out.n_faces()).any(|g| want.iter().all(|w| pts(&out, g).iter().any(|q| (0..3).all(|k| (q[k] - w[k]).abs() < 1e-5))))
    };
    let largest = (0..strip.n_faces()).map(|f| area(pts(&strip, f))).fold(0.0, f64::max);
    for f in 0..strip.n_faces() {
        if area(pts(&strip, f)) > 0.9 * largest {
            assert!(kept(f), "large face {f} was dropped instead of its small neighbour");
        }
    }
    assert!((0..strip.n_faces()).any(|f| !kept(f) && area(pts(&strip, f)) < 0.2 * largest), "the small seam face is the one to go");
}
