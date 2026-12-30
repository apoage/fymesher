//! FYM-D4: `FYMESHER_DECIMATE_TIES` changes output bytes, so it must never be silent: every decimation it forces
//! records `tie_order` + `tie_order_source` in its `DecimateStats` (the JSON reports); unset, both keys are absent
//! and the report bytes are the default ones. One test in its own binary (it sets a process environment variable).

use fymesher_core::decimate::{try_decimate_detailed, DecimateParams};

#[test]
fn d4_tie_env_is_recorded_in_the_report_and_absent_when_unset() {
    let g = fymesher_core::primitives::grid(30);
    let p = DecimateParams { target_faces: 200, zero_ties_by_length: true, ..Default::default() };
    std::env::remove_var("FYMESHER_DECIMATE_TIES");
    let (_, st, _) = try_decimate_detailed(&g, &p).unwrap();
    assert_eq!((st.tie_order.as_deref(), st.tie_order_source.as_deref()), (None, None));
    let js = serde_json::to_value(&st).unwrap();
    assert!(js.get("tie_order").is_none() && js.get("tie_order_source").is_none(), "{js}");
    for v in ["key", "length"] {
        std::env::set_var("FYMESHER_DECIMATE_TIES", v);
        let (_, st, _) = try_decimate_detailed(&g, &p).unwrap();
        let js = serde_json::to_value(&st).unwrap();
        assert_eq!(js["tie_order"], v, "{js}");
        assert_eq!(js["tie_order_source"], "env FYMESHER_DECIMATE_TIES", "{js}");
    }
    // an unknown value forces nothing (one stderr line says it is ignored) and is not recorded
    std::env::set_var("FYMESHER_DECIMATE_TIES", "shortest");
    let (_, st, _) = try_decimate_detailed(&g, &p).unwrap();
    std::env::remove_var("FYMESHER_DECIMATE_TIES");
    assert_eq!(st.tie_order, None);
}
