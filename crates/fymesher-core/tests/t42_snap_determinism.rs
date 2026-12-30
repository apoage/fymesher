//! FYM-T42 (lane Q3's finding: the quad bench model `hub` gave different bytes on identical runs): `suppress_parallel_snaps`
//! summed the feature length of each component over the HashSet of feature edges, so two congruent parallel chains
//! got lengths that differ in the last bits by run, and which of the two lost its snaps changed. Now the sum runs in
//! sorted edge order: congruent chains tie exactly and the tie rule (the larger component label loses) decides.

use fymesher_core::quad::posfield::Snap;
use fymesher_core::quad::suppress_parallel_snaps;
use fymesher_core::{FeatureSet, TriMesh};
use std::collections::HashSet;

const N: usize = 60;

/// Two congruent chains of N+1 vertices, 0.1 apart in y (bit-identical segment lengths, irregular in x and z).
fn fixture() -> (TriMesh, FeatureSet, Vec<Snap>) {
    let mut pos = Vec::new();
    let mut x = 0.0f64;
    let mut xs = Vec::new();
    for i in 0..=N {
        xs.push(x);
        x += 0.011 + 0.0037 * (((i * 7) % 11) as f64) + 1e-3 * (i as f64).sqrt();
    }
    for y in [0.0, 0.1] {
        for (i, &xx) in xs.iter().enumerate() {
            pos.push([xx, y, 0.013 * ((i as f64) * 1.3).sin() + 0.0007 * (i as f64).powi(2) / 7.0]);
        }
    }
    let mut edges = HashSet::new();
    for base in [0u32, (N + 1) as u32] {
        for i in 0..N as u32 {
            edges.insert((base + i, base + i + 1));
        }
    }
    let snap = vec![Snap::Line([1.0, 0.0, 0.0]); 2 * (N + 1)];
    (TriMesh::new(pos, Vec::new()), FeatureSet { edges, kinds: Vec::new() }, snap)
}

#[test]
fn t42_congruent_parallel_chains_lose_the_same_one_every_run() {
    let mut outcomes = HashSet::new();
    for _ in 0..40 {
        // a fresh HashSet per run: its iteration order (RandomState) differs
        let (m, fs, mut snap) = fixture();
        let n = suppress_parallel_snaps(&m, &fs, &mut snap, 0.3);
        let dropped: Vec<usize> = (0..snap.len()).filter(|&v| matches!(snap[v], Snap::None)).collect();
        outcomes.insert((n, dropped));
    }
    assert_eq!(outcomes.len(), 1, "{} different outcomes over 40 runs", outcomes.len());
    // the exact tie goes to the label rule: the chain with the larger label (the second) loses its snaps
    let (n, dropped) = outcomes.into_iter().next().unwrap();
    assert_eq!(n, N + 1);
    assert_eq!(dropped, ((N + 1)..2 * (N + 1)).collect::<Vec<_>>());
}
