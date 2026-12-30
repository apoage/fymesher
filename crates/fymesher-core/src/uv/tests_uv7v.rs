//! FYM-UV7v (validation lane) attacks on the FYM-UV7 wrap steps, each with the exact guarantee on the output:
//! singular-edge pairing on edges of 3, 4 and 5 faces and on two coincident sheets with irregular face ids; a large
//! deliberate handle (torus, mug) is not noise; a genus-50 noise scan stays bounded in time; tiny islands next to
//! tiny islands; the cap returns the default itself and never more islands than the default; determinism over 1 / 4 /
//! 16 threads; `wrapped_area_share` within [0, 1] and `tiny_islands` equal to a recount of the atlas.
use super::tests::cylinder;
use super::tests_uv6::{assert_exact, islands};
use super::tests_uv7::{noisy_sphere_with_handles, truncated_cube, uv6};
use super::*;
use crate::primitives;

fn wrap_on() -> UvParams {
    let mut p = UvParams::default();
    p.wrap.on = true;
    p
}

/// The spine of a book: `n` triangular pages around the edge (0, 0, 0) - (0, 0, 1), page i at angle `deg[i]`
/// (degrees, in the xy plane), pages wound so that consecutive pages run along the spine in opposite directions
/// (what a pairing needs). Returns the mesh and, per page, the corner k of its spine half-edge.
fn book(deg: &[f64]) -> (TriMesh, Vec<usize>) {
    let mut pos = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut tris = Vec::new();
    let mut spine_k = Vec::new();
    for (i, &d) in deg.iter().enumerate() {
        let (c, s) = (d.to_radians().cos(), d.to_radians().sin());
        pos.push([c, s, 0.4 + 0.01 * i as f64]);
        let v = (pos.len() - 1) as u32;
        if i % 2 == 0 {
            tris.push([0, 1, v]); // spine edge (0 -> 1) is corner k = 0
            spine_k.push(0);
        } else {
            tris.push([1, 0, v]); // spine edge (1 -> 0) is corner k = 0
            spine_k.push(0);
        }
    }
    (TriMesh::new(pos, tris), spine_k)
}

/// The partner of page `i` along the spine after pairing (NONE = none).
fn spine_partner(t: &Topo, i: usize) -> u32 {
    t.adj[i][0]
}

#[test]
fn uv7v_pair_singular_on_edges_of_3_4_and_5_faces() {
    // 3 pages at 120 degrees: every pair is equally flat (dot 0.5 for the wound pairs), ids decide: one pair, one
    // page without a partner
    let (m, _) = book(&[0.0, 120.0, 240.0]);
    let mut t = Topo::build(&m);
    assert_eq!((t.adj[0][0], t.adj[1][0], t.adj[2][0]), (NONE, NONE, NONE), "no pairing by the manifold rules");
    let made = t.pair_singular();
    assert_eq!(made, 1, "{made}");
    let partners = (0..3).map(|i| spine_partner(&t, i)).collect::<Vec<_>>();
    assert!(partners.contains(&NONE), "one page stays alone: {partners:?}");
    let paired: Vec<usize> = (0..3).filter(|&i| partners[i] != NONE).collect();
    assert_eq!(paired.len(), 2, "{partners:?}");
    assert_eq!(partners[paired[0]] as usize, paired[1]);
    assert_eq!(partners[paired[1]] as usize, paired[0], "symmetric");
    // second call changes nothing
    assert_eq!(t.pair_singular(), 0);

    // 4 pages: pages 0 and 3 lie (nearly) in one plane, pages 1 and 2 in another (a folded sheet stored twice):
    // flattest continuation first pairs each sheet with itself, never across
    let (m, _) = book(&[0.0, 10.0, 180.0, 190.0]);
    let mut t = Topo::build(&m);
    assert_eq!(t.pair_singular(), 2);
    assert_eq!((spine_partner(&t, 0), spine_partner(&t, 3)), (3, 0), "sheet A = pages 0 + 3");
    assert_eq!((spine_partner(&t, 1), spine_partner(&t, 2)), (2, 1), "sheet B = pages 1 + 2");

    // 5 pages: two flat pairs and one page alone
    let (m, _) = book(&[0.0, 10.0, 180.0, 190.0, 90.0]);
    let mut t = Topo::build(&m);
    assert_eq!(t.pair_singular(), 2);
    assert_eq!((spine_partner(&t, 0), spine_partner(&t, 3)), (3, 0));
    assert_eq!((spine_partner(&t, 1), spine_partner(&t, 2)), (2, 1));
    assert_eq!(spine_partner(&t, 4), NONE);

    // 5 pages all pairwise at 72 degrees (a fan of a folded strip): two pairs by flatness, one alone, every
    // half-edge used at most once
    let (m, _) = book(&[0.0, 72.0, 144.0, 216.0, 288.0]);
    let mut t = Topo::build(&m);
    assert_eq!(t.pair_singular(), 2);
    let mut used = [false; 5];
    for i in 0..5 {
        let g = spine_partner(&t, i);
        if g != NONE && (i as u32) < g {
            assert!(!used[i] && !used[g as usize], "half-edge used twice");
            used[i] = true;
            used[g as usize] = true;
            assert_eq!(spine_partner(&t, g as usize), i as u32);
            // opposite directions along the spine
            assert_eq!(t.vid[i][0], t.vid[g as usize][1]);
            assert_eq!(t.vid[i][1], t.vid[g as usize][0]);
        }
    }
    assert_eq!(used.iter().filter(|&&u| u).count(), 4);
    assert_eq!(spine_partner(&t, 2), NONE, "the middle page stays alone");
    // two pages wound the same way along the spine (inconsistent orientation) are never paired
    let m = TriMesh::new(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.4], [0.0, 1.0, 0.4]], vec![[0, 1, 2], [0, 1, 3]]);
    let mut t = Topo::build(&m);
    assert_eq!(t.pair_singular(), 0, "same direction: no pair");
    assert_eq!((spine_partner(&t, 0), spine_partner(&t, 1)), (NONE, NONE));
    // the flattest continuation is a page wound the SAME way (pages 0 and 1 nearly coplanar, both 0 -> 1 along the
    // spine): the direction rule still wins, so the only opposite-direction pair is made (0 + 2) and page 1 is alone
    let m = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.4], [0.9848, 0.1736, 0.4], [-0.5, 0.866, 0.5]],
        vec![[0, 1, 2], [0, 1, 3], [1, 0, 4]],
    );
    let mut t = Topo::build(&m);
    assert_eq!(t.pair_singular(), 1);
    assert_eq!((spine_partner(&t, 0), spine_partner(&t, 1), spine_partner(&t, 2)), (2, NONE, 0), "opposite directions only");
}

/// A flat grid (`n` x `n`) stored twice: the duplicate of face f is face `perm[f]` of the second copy, so the face
/// ids of the two sheets interleave irregularly (as in real game exports with duplicated triangles).
fn duplicated_grid_irregular(n: u32, shuffle: bool) -> (TriMesh, Vec<u32>) {
    let g = primitives::grid(n);
    let nf = g.triangles.len();
    // deterministic permutation of the second copy's ids
    let mut perm: Vec<usize> = (0..nf).collect();
    if shuffle {
        let mut x = 12345u64;
        for i in (1..nf).rev() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = ((x >> 33) as usize) % (i + 1);
            perm.swap(i, j);
        }
    }
    let mut tris = g.triangles.clone();
    for &p in &perm {
        tris.push(g.triangles[p]);
    }
    let mut dup = vec![0u32; nf];
    for (f, &p) in perm.iter().enumerate() {
        dup[p] = (nf + f) as u32;
    }
    (TriMesh::new(g.positions.clone(), tris), dup)
}

/// No chart of the written atlas holds two coincident faces (a chart that spans both sheets would overlap itself in
/// UV); the exact guarantee holds on both the regular and the irregular ordering.
#[test]
fn uv7v_coincident_sheets_never_share_a_chart_even_with_irregular_face_ids() {
    for shuffle in [false, true] {
        let (m, dup) = duplicated_grid_irregular(12, shuffle);
        let mut p = wrap_on();
        p.wrap.cap_default = false;
        let o = unwrap(&m, &p).unwrap();
        assert_exact(&m, &o, "sheets uv7v");
        let w = o.report.wrap.clone().expect("wrap report");
        assert!(w.singular_pairs > 0, "{w:?}");
        let mut spanning = 0;
        for (f, &d) in dup.iter().enumerate() {
            if o.chart_of_face[f] == o.chart_of_face[d as usize] {
                spanning += 1;
            }
        }
        let n_isl = islands(&m, &o);
        eprintln!("shuffle={shuffle}: charts {} islands(manifold adjacency) {n_isl} spanning pairs {spanning} wrapped {} fallback {}", o.report.charts, w.wrapped_area_share, w.fallback_faces);
        assert_eq!(spanning, 0, "shuffle={shuffle}: a chart holds both sheets of {spanning} face pairs");
        // (the `islands` helper joins faces over manifold adjacency only, which duplicated faces do not have: count charts)
        assert!(o.report.charts <= 4, "shuffle={shuffle}: {} charts, {w:?}", o.report.charts);
        assert!(w.fallback_faces == 0, "both sheets wrapped: {w:?}");
        // the default is not touched by the pairing
        let d = unwrap(&m, &UvParams::default()).unwrap();
        assert!(d.report.wrap.is_none());
    }
}

/// A torus of major radius `R` and tube radius `r` (genus 1).
fn torus(n: u32, m: u32, big_r: f64, r: f64) -> TriMesh {
    let mut pos = Vec::new();
    for i in 0..n {
        let a = std::f64::consts::TAU * i as f64 / n as f64;
        for j in 0..m {
            let b = std::f64::consts::TAU * j as f64 / m as f64;
            pos.push([(big_r + r * b.cos()) * a.cos(), (big_r + r * b.cos()) * a.sin(), r * b.sin()]);
        }
    }
    let id = |i: u32, j: u32| i * m + (j % m);
    let mut tris = Vec::new();
    for i in 0..n {
        for j in 0..m {
            let i1 = (i + 1) % n;
            tris.push([id(i, j), id(i1, j), id(i1, j + 1)]);
            tris.push([id(i, j), id(i1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(pos, tris)
}

/// A mug: a cylinder body closed at the bottom, open at the top, with one square tube as the handle (genus 1). The
/// tube's end rings are the openings' own vertices; its winding is the body's (the mesh is consistently oriented, so
/// the unwrapper's adjacency joins the handle to the body).
fn mug() -> TriMesh {
    let n = 32u32;
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let rows = 8u32;
    for r in 0..=rows {
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            pos.push([a.cos(), a.sin(), 2.0 * r as f64 / rows as f64]);
        }
    }
    let id = |r: u32, i: u32| r * n + (i % n);
    let mut tris = Vec::new();
    for r in 0..rows {
        for i in 0..n {
            // two quads of the side (segment 0, rows 2-3 and 5-6) are the handle's openings
            if i == 0 && (r == 2 || r == 5) {
                continue;
            }
            tris.push([id(r, i), id(r, i + 1), id(r + 1, i + 1)]);
            tris.push([id(r, i), id(r + 1, i + 1), id(r + 1, i)]);
        }
    }
    let c0 = pos.len() as u32;
    pos.push([0.0, 0.0, 0.0]);
    for i in 0..n {
        tris.push([c0, id(0, i + 1), id(0, i)]);
    }
    // handle: a square tube of `k` segments from opening A (rows 2-3) out and back to opening B (rows 5-6). Ring s
    // joins corner c of A to corner (3 - c) of B (the tube turns around: left stays left, bottom becomes top) at
    // parameter t = s / k, pushed radially outward by 0.9 sin(pi t) (0 at both ends, so the end rings ARE the
    // openings' vertices, seen counter-clockwise from outside at both ends)
    let k = 10u32;
    let a: [[f64; 3]; 4] = [pos[id(2, 0) as usize], pos[id(2, 1) as usize], pos[id(3, 1) as usize], pos[id(3, 0) as usize]];
    let b: [[f64; 3]; 4] = [pos[id(6, 0) as usize], pos[id(6, 1) as usize], pos[id(5, 1) as usize], pos[id(5, 0) as usize]];
    let a_id = [id(2, 0), id(2, 1), id(3, 1), id(3, 0)];
    let b_id = [id(6, 0), id(6, 1), id(5, 1), id(5, 0)];
    let mut ring: Vec<[u32; 4]> = vec![a_id];
    for s in 1..k {
        let t = s as f64 / k as f64;
        let f = 1.0 + 0.9 * (std::f64::consts::PI * t).sin();
        let mut r = [0u32; 4];
        for c in 0..4 {
            let q = std::array::from_fn::<f64, 3, _>(|d| a[c][d] + (b[c][d] - a[c][d]) * t);
            r[c] = pos.len() as u32;
            pos.push([q[0] * f, q[1] * f, q[2]]);
        }
        ring.push(r);
    }
    ring.push(b_id);
    for s in 0..k as usize {
        for c in 0..4 {
            let c1 = (c + 1) % 4;
            tris.push([ring[s][c], ring[s][c1], ring[s + 1][c1]]);
            tris.push([ring[s][c], ring[s + 1][c1], ring[s + 1][c]]);
        }
    }
    TriMesh::new(pos, tris)
}

fn genus_of(m: &TriMesh) -> i64 {
    let mut e: Vec<(u32, u32)> = m.triangles.iter().flat_map(|t| (0..3).map(move |k| (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3])))).collect();
    e.sort_unstable();
    e.dedup();
    let chi = m.positions.len() as i64 - e.len() as i64 + m.triangles.len() as i64;
    (2 - chi) / 2
}

#[test]
fn uv7v_one_large_deliberate_handle_is_not_noise() {
    // torus: the handle is the model, the noise ball (5 % of the diagonal) cannot hold it
    let m = torus(48, 16, 2.0, 0.5);
    assert_eq!(genus_of(&m), 1);
    let o = unwrap(&m, &wrap_on()).unwrap();
    assert_exact(&m, &o, "torus uv7v");
    let w = o.report.wrap.clone().expect("wrap report");
    assert_eq!((w.handles, w.handle_faces), (0, 0), "{w:?}");
    assert!(w.wrapped_area_share >= 0.99, "the torus is wrapped: {w:?}");
    assert!(!w.kept_default, "{w:?}");
    // mug: body + handle, genus 1
    let m = mug();
    assert_eq!(genus_of(&m), 1, "fixture");
    let o = unwrap(&m, &wrap_on()).unwrap();
    assert_exact(&m, &o, "mug uv7v");
    let w = o.report.wrap.clone().expect("wrap report");
    assert_eq!((w.handles, w.handle_faces), (0, 0), "{w:?}");
    // and the small handles of a scan are still found next to it (sanity of the fixture family)
    let s = noisy_sphere_with_handles(4);
    let o = unwrap(&s, &wrap_on()).unwrap();
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(w.handles >= 3, "{w:?}");
}

#[test]
fn uv7v_genus_50_noise_scan_is_bounded_in_time() {
    let m = noisy_sphere_with_handles(50);
    let g = genus_of(&m);
    assert!(g >= 30, "fixture genus {g}");
    let t0 = std::time::Instant::now();
    let o = unwrap(&m, &wrap_on()).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    assert_exact(&m, &o, "genus50 uv7v");
    let w = o.report.wrap.clone().expect("wrap report");
    eprintln!("genus {g}: handles {} faces {} wrapped {} charts {} in {secs:.1} s", w.handles, w.handle_faces, w.wrapped_area_share, o.report.charts);
    // the genus-12 fixture takes well under a second in release; a bound far above any linear scaling with genus
    assert!(secs < 120.0, "{secs:.1} s for {} faces", m.n_faces());
    assert!(w.handles >= (g / 2) as usize, "most handles found: {w:?}");
    // no more islands than the default (cap_default)
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert!(islands(&m, &o) <= islands(&m, &d), "{} vs {}", islands(&m, &o), islands(&m, &d));
}

/// A tetrahedron's four faces (all edges 70.5 degrees) and a long thin pyramid: every island is tiny and every
/// neighbour of a tiny island is tiny too; nothing may be attached to another tiny island, the guarantee holds, and
/// the reported tiny count equals a recount.
#[test]
fn uv7v_tiny_islands_whose_only_neighbours_are_tiny() {
    let mut p = wrap_on();
    p.wrap.cap_default = false;
    p.wrap.merge = false;
    let tet = TriMesh::new(vec![[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]], vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
    let o = unwrap(&tet, &p).unwrap();
    assert_exact(&tet, &o, "tet uv7v");
    let w = o.report.wrap.clone().expect("wrap report");
    let recount = o.chart_of_face.iter().copied().fold(std::collections::BTreeMap::<u32, usize>::new(), |mut a, c| {
        *a.entry(c).or_default() += 1;
        a
    }).values().filter(|&&n| n <= 2).count();
    assert_eq!(w.tiny_islands, recount, "{w:?}");
    // nothing is absorbed into another tiny island (every neighbour of a tiny island is tiny here), and the
    // guarantee holds on what is left (the default pipeline's charts for the four faces)
    assert_eq!(w.tiny_merged, 0, "{w:?}");
    assert_eq!(w.tiny_islands, o.report.charts, "every chart is tiny: {w:?}");
    assert!(o.report.charts >= 1 && o.report.charts <= 4);
    // a single triangle attached to a one-triangle island next to a large chart: the triangle goes to the large
    // chart (never to the tiny one) and the tiny one follows into the same chart or stays, never half-way
    let mut p2 = p.clone();
    p2.wrap.feature_deg = 45.0;
    p2.wrap.feature_lo_deg = 45.0;
    let m = truncated_cube(0.4);
    let o = unwrap(&m, &p2).unwrap();
    assert_exact(&m, &o, "truncated cube uv7v");
    let w = o.report.wrap.clone().expect("wrap report");
    assert_eq!(w.tiny_islands, 0, "{w:?}");
    assert!(w.tiny_merged >= 8, "{w:?}");
    // every absorbed corner triangle sits in a chart with more than tiny_faces faces
    let n = o.chart_of_face.iter().copied().fold(std::collections::BTreeMap::<u32, usize>::new(), |mut a, c| {
        *a.entry(c).or_default() += 1;
        a
    });
    assert!(o.chart_of_face.iter().all(|&c| n[&c] > 2), "no chart of <= 2 faces left");
}

/// The cap: when the raw wrap has more charts than the default, the returned UVs and chart ids ARE the default's,
/// `kept_default` is true, `wrapped_area_share` is 0, `default_charts` is the default's count and the reported tiny
/// count is the default atlas's; the default run itself is byte-identical with and without the flag logic.
#[test]
fn uv7v_cap_returns_the_default_itself() {
    let m = truncated_cube(0.4);
    let mut p = uv6(wrap_on());
    p.wrap.feature_deg = 45.0;
    p.wrap.feature_lo_deg = 45.0;
    let raw = unwrap(&m, &p).unwrap();
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert!(raw.report.charts > d.report.charts, "fixture: raw {} vs default {}", raw.report.charts, d.report.charts);
    let mut pc = p.clone();
    pc.wrap.cap_default = true;
    let o = unwrap(&m, &pc).unwrap();
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(w.kept_default && w.wrapped_area_share == 0.0 && w.default_charts == d.report.charts, "{w:?}");
    assert_eq!(o.uv, d.uv, "the default UVs");
    assert_eq!(o.chart_of_face, d.chart_of_face, "the default chart ids");
    assert_eq!(o.report.charts, d.report.charts);
    assert_eq!(o.report.utilisation, d.report.utilisation);
    assert_eq!(o.report.stretch_l2.to_bits(), d.report.stretch_l2.to_bits());
    assert_eq!(w.tiny_merged, 0);
    // the wrap report of the kept default is still complete and consistent
    let tiny = o.chart_of_face.iter().copied().fold(std::collections::BTreeMap::<u32, usize>::new(), |mut a, c| {
        *a.entry(c).or_default() += 1;
        a
    }).values().filter(|&&n| n <= 2).count();
    assert_eq!(w.tiny_islands, tiny, "{w:?}");
    // and with the cap off the raw wrap is returned (the switch does what it says)
    let o_raw = unwrap(&m, &p).unwrap();
    assert!(!o_raw.report.wrap.as_ref().unwrap().kept_default);
    assert!(islands(&m, &o) <= islands(&m, &o_raw));
}

/// The cap's tiny count is the kept default atlas's: a capped model whose default has two-triangle charts reports
/// exactly those (mutant MK: `tiny_islands = 0` on the kept default survived the test above, whose default has none).
#[test]
fn uv7v_cap_reports_the_kept_default_atlas_tiny_islands() {
    // the capped fixture of the test above, plus a tetrahedron far away: its four faces are four one-face regions for
    // the wrap too (Fail::Cut), so they go to the default pipeline in both arms and its default charts are two
    // two-face charts
    let mut pos: Vec<[f64; 3]> = truncated_cube(0.4).positions.clone();
    let mut tris: Vec<[u32; 3]> = truncated_cube(0.4).triangles.clone();
    let base = pos.len() as u32;
    for p in [[11.0, 1.0, 1.0], [11.0, -1.0, -1.0], [9.0, 1.0, -1.0], [9.0, -1.0, 1.0]] {
        pos.push(p);
    }
    tris.extend([[base, base + 2, base + 1], [base, base + 1, base + 3], [base, base + 3, base + 2], [base + 1, base + 2, base + 3]]);
    let m = TriMesh::new(pos, tris);
    let mut p = uv6(wrap_on());
    p.wrap.feature_deg = 45.0;
    p.wrap.feature_lo_deg = 45.0;
    let raw = unwrap(&m, &p).unwrap();
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert!(raw.report.charts > d.report.charts, "fixture: raw {} vs default {}", raw.report.charts, d.report.charts);
    let tiny_d = d.chart_of_face.iter().copied().fold(std::collections::BTreeMap::<u32, usize>::new(), |mut a, c| {
        *a.entry(c).or_default() += 1;
        a
    }).values().filter(|&&n| n <= 2).count();
    assert!(tiny_d >= 2, "fixture: the default atlas has two-face charts: {tiny_d}");
    p.wrap.cap_default = true;
    let o = unwrap(&m, &p).unwrap();
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(w.kept_default, "{w:?}");
    assert_eq!(o.uv, d.uv);
    assert_eq!(w.tiny_islands, tiny_d, "the kept default's tiny islands: {w:?}");
}

#[test]
fn uv7v_deterministic_over_1_4_16_threads_twice() {
    let m = noisy_sphere_with_handles(6);
    let mut p = wrap_on();
    p.wrap.cap_default = false;
    let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| unwrap(&m, &p).unwrap());
    let ref_o = run(1);
    for n in [1usize, 4, 16, 1, 4, 16] {
        let o = run(n);
        assert_eq!(o.uv, ref_o.uv, "{n} threads: uv");
        assert_eq!(o.chart_of_face, ref_o.chart_of_face, "{n} threads: chart_of_face");
        assert_eq!(o.report, ref_o.report, "{n} threads: report");
    }
    // the same with the cap on (both unwraps)
    let p2 = wrap_on();
    let run2 = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| unwrap(&m, &p2).unwrap());
    let ref_o = run2(4);
    for n in [1usize, 16, 4] {
        assert_eq!(run2(n).uv, ref_o.uv, "{n} threads (cap on): uv");
    }
}

#[test]
fn uv7v_wrapped_area_share_is_within_0_1_and_tiny_islands_is_a_recount() {
    // a fully wrapped model reports exactly 1.0 (the lane's chart-by-chart sum rounded to 1 + 1 ulp on
    // quadwild300-impeller); every wrap reports a share inside [0, 1] and a tiny count equal to a recount
    for m in [torus(48, 16, 2.0, 0.5), cylinder(32, 8), noisy_sphere_with_handles(3)] {
        let mut p = wrap_on();
        p.wrap.cap_default = false;
        let o = unwrap(&m, &p).unwrap();
        let w = o.report.wrap.clone().expect("wrap report");
        assert!((0.0..=1.0).contains(&w.wrapped_area_share), "{w:?}");
        let all = o.report.wrap.as_ref().map(|w| w.fallback_faces == 0 && w.handle_faces == 0).unwrap_or(false);
        if all {
            assert_eq!(w.wrapped_area_share, 1.0, "every face in a wrap chart: {w:?}");
        }
        let n = o.chart_of_face.iter().copied().fold(std::collections::BTreeMap::<u32, usize>::new(), |mut a, c| {
            *a.entry(c).or_default() += 1;
            a
        }).values().filter(|&&k| k <= 2).count();
        assert_eq!(w.tiny_islands, n, "{w:?}");
    }
    assert_eq!(wrap::area_share(3.0, 4.0), 0.75);
    assert_eq!(wrap::area_share(0.0, 0.0), 0.0);
    assert_eq!(wrap::area_share(1.0 + 2.0 * f64::EPSILON, 1.0), 1.0, "never above 1");
    assert_eq!(wrap::area_share(-1.0, 1.0), 0.0, "never below 0");
}

/// FYM-UV7v: the merge bounding-rectangle rule. A well-filled chart that takes a badly filled one makes a union whose
/// rectangle is far larger than both (the bracketinches case: 0.74 + 0.05 -> 0.09 with +30 % rectangle): refused;
/// two parts whose union fills what they filled together (a straight band on a rectangle) are still merged, and the
/// good merges of the lane's fixtures (box, cylinder side + fillet) still happen with the rule on.
#[test]
fn uv7v_merge_refuses_a_union_whose_rectangle_grows() {
    let bracket = (61022.0, 4447.0, 42441.0); // bbox union, bbox a, bbox b (from the FYMESHER_UV_WRAP_TRACE run)
    assert!(!wrap::merge_bbox_ok(bracket.0, bracket.1, bracket.2, 1.1), "the bracketinches merge is refused");
    assert!(wrap::merge_bbox_ok(bracket.0, bracket.1, bracket.2, 1e6), "off: not refused by this rule");
    assert!(wrap::merge_bbox_ok(2.0, 1.0, 1.0, 1.1), "a union that fills as well as its parts");
    assert!(!wrap::merge_bbox_ok(2.3, 1.0, 1.0, 1.1));
    assert!(wrap::merge_bbox_ok(2.2, 1.0, 1.0, 1.1), "exactly at the bound");
    // the rule is validated as a parameter
    let mut p = wrap_on();
    p.wrap.merge_max_bbox_growth = 0.5;
    assert!(p.validate().is_err());
    p.wrap.merge_max_bbox_growth = 1.1;
    assert!(p.validate().is_ok());
    // the lane's good merges still happen with the rule at its default (the box: its sides are separate regions at
    // 90 degrees and merge two by two; the truncated cube has no wrap charts under the UV6 parameters)
    let m = super::tests_uv7::gridbox(4, 0.6);
    let mut pu = uv6(wrap_on());
    pu.wrap.merge = true;
    let o = unwrap(&m, &pu).unwrap();
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(w.merges >= 1, "{w:?}");
    // a 1-triangle island next to a large chart still joins it (absorb_tiny is not the merge): the truncated cube's
    // corner triangles are one-face regions at a 45 degree crease angle
    let m = super::tests_uv7::truncated_cube(0.4);
    let mut pt = wrap_on();
    pt.wrap.cap_default = false;
    pt.wrap.merge = false;
    pt.wrap.feature_deg = 45.0;
    pt.wrap.feature_lo_deg = 45.0;
    let o = unwrap(&m, &pt).unwrap();
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(w.tiny_merged >= 8 && w.tiny_islands == 0, "{w:?}");
}
