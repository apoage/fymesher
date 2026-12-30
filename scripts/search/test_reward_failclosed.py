"""FYM-S3: reward fail-closed corners (GLM-R3 A6) and the shared comparative guards (A8)."""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reward import WORST_REWARD, evaluate_reward  # noqa: E402
from test_recipe_mcts import make_baseline  # noqa: E402

GOOD = {
    "rc": 0, "status": "ok", "tris_out": 1000, "mean_vis": 0.005, "t2c_mean_vis": 0.005, "haus_vis": 0.02,
    "normal_dev_vis_deg": 10.0, "normal_dev_vis_p95_deg": 18.0, "back_facing_vis_share": 0.005,
    "bake_wrong_share": 0.01, "sil_iou_min": 0.96, "sil_contour_px_max": 1.5, "hidden_area_share": 0.04,
    "hidden_tri_share": 0.04, "sliver_area_share": 0.01, "sliver_tri_share": 0.01, "boundary_edges": 0,
    "manifold": True, "watertight": True, "pinch_vertices": 0, "components_out": 1, "area_out": 1.0,
    "area_ratio": 1.0, "component_coverage": 1.0,
}


def _zero_with(rr, token: str) -> None:
    assert rr.reward == WORST_REWARD and not rr.passed_guards
    assert any(token in f for f in rr.guard_failures), rr.guard_failures


def test_baseline_good_passes() -> None:
    assert evaluate_reward(GOOD, make_baseline()).passed_guards


def test_rc_none_or_missing_is_zero() -> None:
    base = make_baseline()
    _zero_with(evaluate_reward(dict(GOOD, rc=None), base), "rc_missing")
    _zero_with(evaluate_reward({k: v for k, v in GOOD.items() if k != "rc"}, base), "rc_missing")


def test_status_missing_is_zero() -> None:
    base = make_baseline()
    _zero_with(evaluate_reward({k: v for k, v in GOOD.items() if k != "status"}, base), "status")
    _zero_with(evaluate_reward(dict(GOOD, status=None), base), "status")


@pytest.mark.parametrize("field", ["mv_ref", "hv_ref"])
def test_nan_reference_is_zero(field: str) -> None:
    base = dataclasses.replace(make_baseline(), **{field: float("nan")})
    rr = evaluate_reward(GOOD, base)
    _zero_with(rr, "baseline_invalid")
    assert not math.isnan(rr.reward)


@pytest.mark.parametrize(
    "field",
    ["guard_normal_dev", "guard_area_ratio", "guard_hidden_area", "guard_sliver_area", "guard_normal_dev_p95",
     "guard_component_coverage", "guard_bake_wrong", "guard_back_facing_vis", "guard_hidden_tri",
     "guard_sliver_tri"],
)
def test_nan_threshold_is_zero(field: str) -> None:
    base = dataclasses.replace(make_baseline(), **{field: float("nan")})
    _zero_with(evaluate_reward(GOOD, base), "baseline_invalid")


def test_inf_reference_is_zero() -> None:
    base = dataclasses.replace(make_baseline(), mv_ref=float("inf"))
    _zero_with(evaluate_reward(GOOD, base), "baseline_invalid")


def test_normal_dev_exactly_90_is_zero() -> None:
    # extreme cell: anchor mean 85 deg -> limit would be min(90, 90) = 90; doc: ">= 90 deg always fails"
    base = dataclasses.replace(make_baseline(), guard_normal_dev=85.0, guard_normal_dev_p95=100.0)
    m = dict(GOOD, normal_dev_vis_deg=90.0)
    _zero_with(evaluate_reward(m, base), "normal_dev")
    assert evaluate_reward(dict(GOOD, normal_dev_vis_deg=89.9), base).passed_guards

def test_comparative_guards_from_anchor_are_enforced() -> None:
    """GLM-R3 A8: guards score.py has and the reward lacked."""
    base = dataclasses.replace(
        make_baseline(), guard_t2c_mean_vis=0.005, guard_haus_vis=0.02, guard_sil_iou_min=0.96,
        guard_sil_contour_px_max=1.5, guard_components_out=1, guard_pinch_vertices=0,
    )
    assert evaluate_reward(GOOD, base).passed_guards
    cases = {
        "t2c_mean_vis": dict(GOOD, t2c_mean_vis=0.0051),
        "haus_vis": dict(GOOD, haus_vis=0.0221),
        "sil_iou_min": dict(GOOD, sil_iou_min=0.949),
        "sil_contour_px_max": dict(GOOD, sil_contour_px_max=2.6),
        "components_out": dict(GOOD, components_out=2),
    }
    for token, m in cases.items():
        _zero_with(evaluate_reward(m, base), token)


def test_score_win_and_reward_use_one_guard_function() -> None:
    import reward as reward_mod
    import score as score_mod

    assert reward_mod.comparative_guard_reasons is score_mod.comparative_guard_reasons
    pair = {"t2c_mean_vis": (1.02, 1.0), "haus_vis": (1.2, 1.0), "sil_iou_min": (0.5, 0.9),
            "sil_contour_px_max": (3.0, 1.0), "pinch_vertices": (2.0, 1.0), "components_out": (3.0, 2.0)}.get
    got = score_mod.comparative_guard_reasons(pair, tuple(["t2c_mean_vis", "haus_vis", "sil_iou_min",
                                                           "sil_contour_px_max", "pinch_vertices", "components_out"]))
    assert len(got) == 6
    assert score_mod.comparative_guard_reasons(lambda c: (1.0, 1.0), ("t2c_mean_vis", "components_out")) == []


@pytest.mark.parametrize("bad_budget", [float("nan"), float("inf"), float("-inf"), 0, -5, True])
def test_invalid_budget_in_baseline_is_zero(bad_budget) -> None:
    """GLM-R3 A6 (a10_head_reward.py): budget=nan / inf / <=0 / bool must fail closed with baseline_invalid:budget."""
    base = dataclasses.replace(make_baseline(), budget=bad_budget)
    rr = evaluate_reward(GOOD, base)
    _zero_with(rr, "baseline_invalid:budget")
    assert not math.isnan(rr.reward)


@pytest.mark.parametrize(
    "field,bad_val",
    [
        ("guard_t2c_mean_vis", float("nan")),
        ("guard_haus_vis", float("inf")),
        ("guard_sil_iou_min", True),
        ("guard_sil_contour_px_max", "not-a-number"),
        ("guard_components_out", float("nan")),
        ("guard_pinch_vertices", False),
    ],
)
def test_invalid_optional_comparative_baseline_is_zero(field: str, bad_val) -> None:
    base = dataclasses.replace(make_baseline(), **{field: bad_val})
    rr = evaluate_reward(GOOD, base)
    _zero_with(rr, f"baseline_invalid:{field}")


def test_comparative_guard_candidate_domain_bounds_enforced() -> None:
    """Negative / out-of-domain candidate comparative metrics must fail closed like score.py."""
    base = dataclasses.replace(
        make_baseline(), guard_t2c_mean_vis=0.005, guard_haus_vis=0.02, guard_sil_iou_min=0.96,
        guard_sil_contour_px_max=1.5, guard_components_out=2, guard_pinch_vertices=0,
    )
    for col, bad in [
        ("t2c_mean_vis", -0.001),
        ("sil_contour_px_max", -1.0),
        ("sil_contour_px_max", 800.0),
        ("components_out", 0),
    ]:
        _zero_with(evaluate_reward(dict(GOOD, **{col: bad}), base), col)


def test_comparative_guard_pinch_vertices_on_nonmanifold_input() -> None:
    """On non-manifold inputs guard #3 is skipped, so comparative guard_pinch_vertices must enforce pinch <= anchor."""
    base = dataclasses.replace(make_baseline(), input_manifold=False, guard_pinch_vertices=2)
    assert evaluate_reward(dict(GOOD, manifold=False, pinch_vertices=2), base).passed_guards
    _zero_with(evaluate_reward(dict(GOOD, manifold=False, pinch_vertices=3), base), "pinch_vertices")


def test_build_cell_baseline_anchor_parsing_rejects_nan_and_bool() -> None:
    """GLM-R3 A6: run_search._opt_float / _opt_int and anchor selection must reject NaN/inf/bool."""
    import run_search as rs

    assert rs._opt_float(True) is None
    assert rs._opt_float(False) is None
    assert rs._opt_float(float("nan")) is None
    assert rs._opt_float(float("inf")) is None
    assert rs._opt_int(True) is None
    assert rs._opt_int(False) is None
    assert rs._opt_int(float("nan")) is None
    assert rs._opt_int(3.0) == 3
    assert rs._opt_int(3.5) is None

    # Anchor validity helper rejects non-finite required or guard metrics so NaN never leaks into CellBaseline.
    good_anchor = dict(GOOD)
    assert rs._anchor_metrics_usable(good_anchor, budget=1000)
    for bad_key in ("mean_vis", "haus_vis", "normal_dev_vis_deg", "area_ratio", "component_coverage", "hidden_area_share", "sliver_area_share"):
        assert not rs._anchor_metrics_usable(dict(good_anchor, **{bad_key: float("nan")}), budget=1000), bad_key
    assert not rs._anchor_metrics_usable(dict(good_anchor, tris_out=True), budget=1000)


def test_build_cell_baseline_populates_comparative_guards_and_skips_nan_anchor(monkeypatch, tmp_path: Path) -> None:
    """End-to-end check on build_cell_baseline: skips NaN anchor and fills all 6 comparative guard_* fields."""
    import cache as ch
    import reward as rw
    import run_search as rs
    import space as sp

    nan_anchor = dict(GOOD, mean_vis=float("nan"))
    good_anchor = dict(
        GOOD, t2c_mean_vis=0.0042, haus_vis=0.019, sil_iou_min=0.955, sil_contour_px_max=1.8,
        components_out=3, pinch_vertices=1,
    )

    class _FakeEval:
        def __init__(self, **kw) -> None:
            pass

        def evaluate_batch(self, prefixes):
            recs = []
            for i, pref in enumerate(prefixes):
                m = nan_anchor if i == 0 else good_anchor
                recs.append(
                    ch.EvalRecord(
                        prefix=pref, prefix_hash=pref.prefix_hash(), eval_key=f"k{i}",
                        reward_result=rw.RewardResult(0.5, 0.5, True), metrics=dict(m),
                        rc=0, status="ok", error="", exec_wall_s=0.0, full_exec_wall_s=0.0, score_wall_s=0.0,
                    )
                )
            return recs

    monkeypatch.setattr(rs, "CliRecipeEvaluator", _FakeEval)
    reg = sp.build_fymesher_registry()
    prof = {
        "tris": 10000, "manifold": True, "watertight": True, "boundary_edges": 0,
        "components": 3, "hidden_area_share": 0.04, "hidden_tri_share": 0.04, "area_rel": 1.0,
    }
    model = rs.B1_MODELS[0]
    base, _ = rs.build_cell_baseline(
        fymesher_bin="/bin/true", registry=reg, model=model, budget=1000, prof=prof,
        mesh_path=tmp_path / "m.glb", input_id="test", cache=ch.DiskPrefixCache(tmp_path / "cache"),
        tmp_root=tmp_path / "tmp", score_samples=1000, max_workers=1,
    )
    assert base.guard_source == "builtin:decimate-vis"  # skipped index-0 NaN builtin:decimate
    assert base.guard_t2c_mean_vis == pytest.approx(0.0042)
    assert base.guard_haus_vis == pytest.approx(0.019)
    assert base.guard_sil_iou_min == pytest.approx(0.955)
    assert base.guard_sil_contour_px_max == pytest.approx(1.8)
    assert base.guard_components_out == 3
    assert base.guard_pinch_vertices == 1
    assert rw.CellBaseline.from_dict(base.to_dict()) == base


