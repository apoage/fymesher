//! FYM-I13: the opt-in `close.noise_quad_edges` (FYM-Q4) is skipped from the serialised defaults, so the unknown-key
//! check must still know it (the lane's own byte checks never passed it through the validator).
use fymesher_core::module::Module;
use fymesher_core::modules::quad::QUAD_ROUTE_A;
use fymesher_core::quad::reject_unknown_params;
use serde_json::json;

#[test]
fn i13_close_noise_keys_are_accepted_and_typos_refused() {
    reject_unknown_params("quad", &json!({"close": {"noise_quad_edges": 2}})).unwrap();
    reject_unknown_params("quad", &json!({"close": {"noise_quad_edges": 2, "noise_min_cell_ratio": 3.0}})).unwrap();
    let e = reject_unknown_params("quad", &json!({"close": {"noise_quad_edgs": 2}})).unwrap_err().to_string();
    assert!(e.contains("noise_quad_edgs"), "{e}");
}

#[test]
fn q8v_quad_keys_are_accepted_in_cli_and_router_and_bad_values_refused() {
    reject_unknown_params("quad", &json!({"close": {"skin_max_area_ratio": 1.2}})).unwrap();
    reject_unknown_params("quad", &json!({"close": {"skin_max_area_ratio": 0.0}})).unwrap();
    reject_unknown_params("quad", &json!({"extract": {"oriented_if_inverted": false, "oriented_closed": true}})).unwrap();
    let e1 = reject_unknown_params("quad", &json!({"close": {"skin_max_area_rato": 1.2}})).unwrap_err().to_string();
    assert!(e1.contains("skin_max_area_rato"), "{e1}");
    let e2 = reject_unknown_params("quad", &json!({"extract": {"oriented_if_invertd": false}})).unwrap_err().to_string();
    assert!(e2.contains("oriented_if_invertd"), "{e2}");

    // Router module `quad.route_a` accepts the same keys, keeps default canonical JSON unchanged, and rejects < 0.
    let def_before = QUAD_ROUTE_A.default_params();
    assert!(def_before.get("close").and_then(|c| c.get("skin_max_area_ratio")).is_none());
    QUAD_ROUTE_A
        .parse_params(&json!({
            "close": {"skin_max_area_ratio": 1.2},
            "extract": {"oriented_if_inverted": false, "oriented_closed": true}
        }))
        .unwrap();
    let neg = QUAD_ROUTE_A.parse_params(&json!({"close": {"skin_max_area_ratio": -0.1}})).err().unwrap().to_string();
    assert!(neg.contains("skin_max_area_ratio"), "{neg}");
    let typo = QUAD_ROUTE_A.parse_params(&json!({"extract": {"oriented_closd": true}})).err().unwrap().to_string();
    assert!(typo.contains("oriented_closd"), "{typo}");
}
