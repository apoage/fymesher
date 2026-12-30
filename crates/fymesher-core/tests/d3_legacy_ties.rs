//! FYM-D3: `FYMESHER_DECIMATE_TIES=key` (diagnostic) restores the legacy queue order, in which every exact-zero tie
//! pops by edge key: on an exactly flat grid that order builds the giant fan the default order avoids. One test in
//! its own binary (it sets a process environment variable). Below `ZERO_TIE_MIN_FACES` faces, and whenever
//! `zero_ties_by_length` is off (the struct default), the order is the legacy one.

use fymesher_core::decimate::{try_decimate_detailed, DecimateParams};

#[test]
fn d3_legacy_tie_order_is_reachable_and_is_the_slow_one() {
    let g = fymesher_core::primitives::grid(120); // 28 800 faces, z = 0: every cost is exactly 0
    let p = DecimateParams { target_faces: 500, zero_ties_by_length: true, ..Default::default() };
    std::env::remove_var("FYMESHER_DECIMATE_TIES");
    let (d_new, _, det_new) = try_decimate_detailed(&g, &p).unwrap();
    std::env::set_var("FYMESHER_DECIMATE_TIES", "key");
    let (d_old, _, det_old) = try_decimate_detailed(&g, &p).unwrap();
    std::env::remove_var("FYMESHER_DECIMATE_TIES");
    // the struct default (`zero_ties_by_length: false`, every internal caller) IS the legacy order at any size
    let (d_off, _, _) = try_decimate_detailed(&g, &DecimateParams { zero_ties_by_length: false, ..p.clone() }).unwrap();
    assert_eq!((&d_off.positions, &d_off.triangles), (&d_old.positions, &d_old.triangles));
    let (n, o) = (&det_new.loop_counts, &det_old.loop_counts);
    eprintln!("new {n:?}\nold {o:?}");
    assert!(d_new.n_faces() <= 500 && d_old.n_faces() <= 500);
    assert!(n.max_valence <= 24, "default order: max valence {}", n.max_valence);
    assert!(o.max_valence >= 4 * n.max_valence, "legacy order: max valence {} vs {}", o.max_valence, n.max_valence);
    assert!(o.pops >= 4 * n.pops, "legacy order: pops {} vs {}", o.pops, n.pops);
    // below ZERO_TIE_MIN_FACES the default IS the legacy order (same mesh as `key`); `length` forces the new order
    let small = fymesher_core::primitives::grid(60); // 7 200 faces
    assert!(small.n_faces() < fymesher_core::decimate::ZERO_TIE_MIN_FACES);
    let ps = DecimateParams { target_faces: 300, zero_ties_by_length: true, ..Default::default() };
    let (s_def, _, _) = try_decimate_detailed(&small, &ps).unwrap();
    std::env::set_var("FYMESHER_DECIMATE_TIES", "key");
    let (s_key, _, _) = try_decimate_detailed(&small, &ps).unwrap();
    std::env::set_var("FYMESHER_DECIMATE_TIES", "length");
    let (s_len, _, det_len) = try_decimate_detailed(&small, &ps).unwrap();
    std::env::remove_var("FYMESHER_DECIMATE_TIES");
    assert_eq!((&s_def.positions, &s_def.triangles), (&s_key.positions, &s_key.triangles));
    assert_ne!(s_def.triangles, s_len.triangles);
    assert!(det_len.loop_counts.max_valence <= 24, "forced length order: max valence {}", det_len.loop_counts.max_valence);
}
