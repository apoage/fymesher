//! FYM-G9 part 4: edges.rs. Largest behaviour without a direct test: the masked builds and the connected-component
//! labelling (face_components, face_components_by_vertex, boundary_count, build_masked). Tests so far (halfedge_edges.rs)
//! cover the full-mesh build only. Property test against brute-force oracles on random triangle soups.
use fymesher_core::edges::{boundary_count, face_components, face_components_by_vertex, EdgeTable};
use std::collections::BTreeMap;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as u32
    }
}

fn norm(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// Oracle: directed-agnostic edge -> number of used faces, skipping degenerate ones.
fn oracle_edges(tris: &[[u32; 3]], mask: &dyn Fn(usize) -> bool) -> BTreeMap<(u32, u32), usize> {
    let mut m = BTreeMap::new();
    for (f, t) in tris.iter().enumerate() {
        if mask(f) && t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
            for i in 0..3 {
                *m.entry(norm(t[i], t[(i + 1) % 3])).or_default() += 1;
            }
        }
    }
    m
}

/// Oracle components: flood fill over faces sharing `link` keys (edge or vertex), labels by decreasing size, ties by the
/// smallest face index.
fn oracle_components(tris: &[[u32; 3]], mask: &dyn Fn(usize) -> bool, by_vertex: bool) -> (Vec<u32>, Vec<usize>) {
    let n = tris.len();
    let keys = |f: usize| -> Vec<(u32, u32)> {
        let t = tris[f];
        if by_vertex {
            t.iter().map(|&v| (v, v)).collect()
        } else if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            vec![] // the edge table skips degenerate faces, so they link nothing
        } else {
            (0..3).map(|i| norm(t[i], t[(i + 1) % 3])).collect()
        }
    };
    let mut by_key: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for f in (0..n).filter(|&f| mask(f)) {
        for k in keys(f) {
            by_key.entry(k).or_default().push(f);
        }
    }
    let mut comp = vec![usize::MAX; n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for s in (0..n).filter(|&f| mask(f)) {
        if comp[s] != usize::MAX {
            continue;
        }
        let id = comps.len();
        let mut stack = vec![s];
        comp[s] = id;
        let mut members = vec![];
        while let Some(f) = stack.pop() {
            members.push(f);
            for k in keys(f) {
                for &g in &by_key[&k] {
                    if comp[g] == usize::MAX {
                        comp[g] = id;
                        stack.push(g);
                    }
                }
            }
        }
        members.sort_unstable();
        comps.push(members);
    }
    comps.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
    let mut labels = vec![u32::MAX; n];
    for (i, c) in comps.iter().enumerate() {
        for &f in c {
            labels[f] = i as u32;
        }
    }
    (labels, comps.iter().map(|c| c.len()).collect())
}

#[test]
fn masked_edge_tables_and_components_match_brute_force_oracles() {
    let mut rng = Lcg(0x9E3779B97F4A7C15);
    for case in 0..300 {
        let nv = 3 + rng.next(14);
        let nf = rng.next(40) as usize;
        // includes degenerate faces (repeated index) and duplicate faces on purpose
        let tris: Vec<[u32; 3]> = (0..nf).map(|_| [rng.next(nv), rng.next(nv), rng.next(nv)]).collect();
        let salt = rng.next(5) as usize;
        let mask = move |f: usize| salt == 0 || !(f + salt).is_multiple_of(3);
        let et = EdgeTable::build_masked(&tris, mask);
        let want = oracle_edges(&tris, &mask);
        let got: BTreeMap<(u32, u32), usize> = (0..et.len())
            .map(|e| {
                let (a, b) = fymesher_core::edges::unkey(et.keys[e]);
                ((a, b), et.degree(e))
            })
            .collect();
        assert_eq!(got, want, "case {case}: edge degrees");
        // incidences name used faces only, each edge's incidence list is sorted by face, corner edge matches the key
        for e in 0..et.len() {
            let (a, b) = fymesher_core::edges::unkey(et.keys[e]);
            let s = et.incidences(e);
            assert!(s.windows(2).all(|w| w[0] < w[1]), "case {case}: incidences sorted");
            for &inc in s {
                let (f, i) = ((inc >> 2) as usize, (inc & 3) as usize);
                assert!(mask(f), "case {case}: masked-out face in table");
                assert_eq!(norm(tris[f][i], tris[f][(i + 1) % 3]), (a, b));
            }
        }
        assert_eq!(boundary_count(&tris, mask), want.values().filter(|&&d| d == 1).count(), "case {case}: boundary_count");
        let full_et = EdgeTable::build(&tris);
        for (by_vertex, name) in [(false, "edge"), (true, "vertex")] {
            let (l, sizes) = if by_vertex { face_components_by_vertex(&tris, nv as usize, mask) } else { face_components(&tris, &et, mask) };
            let (wl, ws) = oracle_components(&tris, &mask, by_vertex);
            // the vertex variant links degenerate faces through their vertices, the oracle does too (keys = vertices)
            assert_eq!(sizes, ws, "case {case}: {name} component sizes");
            assert_eq!(l, wl, "case {case}: {name} labels");
            assert_eq!(sizes.iter().sum::<usize>(), (0..nf).filter(|&f| mask(f)).count());
            if !by_vertex {
                // also verify face_components with an UNMASKED superset edge table (clean.rs's call pattern):
                // masked-out faces must never bridge two masked-in components across shared edges
                let (lf, sf) = face_components(&tris, &full_et, mask);
                assert_eq!(sf, ws, "case {case}: edge(full_et) component sizes");
                assert_eq!(lf, wl, "case {case}: edge(full_et) labels");
            }
        }
    }
}

/// FYM-T40 (mutant G7 of GLM-R10b, `degree == 1` -> `degree <= 1`): pinned on hand-written inputs. An EdgeTable only
/// stores edges with at least one incident face, so `<= 1` can never differ from `== 1`; this test documents that the
/// count is "edges with exactly one face", with isolated vertices (unused indices), degenerate faces and masked-out
/// faces in play, and that a closed surface has zero.
#[test]
fn boundary_count_counts_edges_with_exactly_one_face_on_fixed_inputs() {
    // one triangle, vertices 3 and 4 unused: 3 boundary edges
    assert_eq!(boundary_count(&[[0, 1, 2]], |_| true), 3);
    // two triangles sharing an edge: 4 boundary edges, the shared one has degree 2
    assert_eq!(boundary_count(&[[0, 1, 2], [2, 1, 3]], |_| true), 4);
    // tetrahedron: closed
    let tet = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]];
    assert_eq!(boundary_count(&tet, |_| true), 0);
    // masking one face of the tetrahedron opens exactly its 3 edges
    for hide in 0..4 {
        assert_eq!(boundary_count(&tet, |f| f != hide), 3, "hide {hide}");
    }
    // masking everything: nothing
    assert_eq!(boundary_count(&tet, |_| false), 0);
    // a third face on an edge makes it degree 3: neither boundary nor manifold
    assert_eq!(boundary_count(&[[0, 1, 2], [0, 1, 3], [0, 1, 4]], |_| true), 6);
    // table sanity for the same fixture: every stored edge has degree >= 1
    let et = EdgeTable::build_masked(&[[0, 1, 2], [0, 1, 3], [0, 1, 4]], |_| true);
    assert!((0..et.len()).all(|e| et.degree(e) >= 1));
}
