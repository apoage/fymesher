"""Unit tests for the ROUTER_v02 §5.5 win rule + P1 cross-check guards (`scripts/bench/score.py`).

Uses synthetic rows built from the measured attack numbers in REV-FYM-L2ar, REV-FYM-L2as,
REV-FYM-L2at, and CHECK-P1-answers.md:
- inside-out copy (C5): refused via normal_dev_vis_deg
- micro-debris (A04b): refused via components_out (and normal_dev_vis_deg)
- narrow crests / hidden troughs (A03): refused via normal_dev_vis_deg
- folded self-occluded pocket (A06b): refused via t2c_mean_vis, hidden_tri_share, hidden_area_share
- rim holes on an open surface (A11b): refused via boundary_edges
- honest decimation: wins
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import score  # noqa: E402


def _base_comparator(**overrides) -> dict:
    row = {
        "set": "synthetic_v3",
        "item": "item_0",
        "truth": "input",
        "rc": 0,
        "status": "ok",
        "budget": 500,
        "tris_out": 500,
        "mean_vis": 0.0100,
        "t2c_mean_vis": 0.0100,
        "haus_vis": 0.0300,
        "sil_iou_min": 0.9600,
        "sil_contour_px_max": 2.00,
        "normal_dev_vis_deg": 0.50,
        "normal_dev_vis_p95_deg": 2.00,
        "back_facing_vis_share": 0.00,
        "bake_wrong_share": 0.00,
        "hidden_tri_share": 0.00,
        "hidden_area_share": 0.00,
        "sliver_area_share": 0.00,
        "sliver_tri_share": 0.00,
        "area_ratio": 1.00,
        "component_coverage": 1.00,
        "manifold": True,
        "watertight": True,
        "pinch_vertices": 0,
        "components_out": 1,
        "boundary_edges": 0,
        "guard": "",
    }
    row.update(overrides)
    return row


def _honest_winner(comp: dict, **overrides) -> dict:
    row = dict(comp)
    row.update(
        mean_vis=comp["mean_vis"] * 0.80,
        t2c_mean_vis=comp["t2c_mean_vis"] * 0.81,
        haus_vis=comp["haus_vis"] * 0.85,
        sil_iou_min=comp["sil_iou_min"] + 0.004,
        sil_contour_px_max=max(0.0, comp["sil_contour_px_max"] - 0.3),
        normal_dev_vis_deg=comp["normal_dev_vis_deg"] + 1.0,
        hidden_tri_share=comp["hidden_tri_share"] + 0.01,
        hidden_area_share=(None if comp["hidden_area_share"] is None else comp["hidden_area_share"] + 0.01),
    )
    row.update(overrides)
    return row


def test_honest_decimation_wins_typed_and_csv_strings():
    comp = _base_comparator()
    cand = _honest_winner(comp)
    ok, reasons = score.win(cand, comp)
    assert ok is True
    assert reasons == []

    # Same rows formatted as CSV strings (as read by csv.DictReader).
    comp_str = {k: score._fmt_cell(k, v) for k, v in comp.items()}
    cand_str = {k: score._fmt_cell(k, v) for k, v in cand.items()}
    ok_s, reasons_s = score.win(cand_str, comp_str)
    assert ok_s is True
    assert reasons_s == []


def test_hidden_area_share_absent_on_both_refuses_unless_switched_on():
    """bench-score/1 does not emit hidden_area_share: fail-closed by default (REV-FYM-L2b), explicit switch to allow."""
    comp = _base_comparator(hidden_area_share=None)
    cand = _honest_winner(comp, hidden_area_share=None)
    ok, reasons = score.win(cand, comp)
    assert ok is False and any("hidden_area_share" in r for r in reasons)
    assert score.win(cand, comp, allow_missing_hidden_area=True) == (True, [])
    # The switch never lets a ONE-sided null through.
    ok2, _ = score.win(_honest_winner(_base_comparator(), hidden_area_share=None), _base_comparator(),
                       allow_missing_hidden_area=True)
    assert ok2 is False


def test_attack_c5_inside_out_copy_refused():
    """REV-FYM-L2ar C5: inside-out copy scores 0 distance, 1.0 IoU, 0 px contour, 180 deg normal_dev."""
    comp = _base_comparator()
    inside_out = _base_comparator(
        mean_vis=0.0,
        t2c_mean_vis=0.0,
        haus_vis=0.0,
        sil_iou_min=1.0,
        sil_contour_px_max=0.0,
        normal_dev_vis_deg=180.0,
    )
    ok, reasons = score.win(inside_out, comp)
    assert ok is False
    assert any("normal_dev_vis_deg" in r for r in reasons)


def test_attack_null_normal_dev_refused():
    """API.md: null normal_dev_vis_deg (no visible-adjacent candidate surface) is never a pass."""
    comp = _base_comparator()
    cand = _honest_winner(comp, normal_dev_vis_deg=None)
    ok, reasons = score.win(cand, comp)
    assert ok is False
    assert any("normal_dev_vis_deg" in r for r in reasons)


def test_normal_dev_45_deg_absolute_cap():
    """Guard: normal_dev_vis_deg <= min(comparator + 5, 45). At comp=43, cand=46 is within +5 but > 45."""
    comp = _base_comparator(normal_dev_vis_deg=43.0)
    cand_pass = _honest_winner(comp, normal_dev_vis_deg=45.0)
    assert score.win(cand_pass, comp) == (True, [])
    cand_fail = _honest_winner(comp, normal_dev_vis_deg=46.0)
    ok, reasons = score.win(cand_fail, comp)
    assert ok is False
    assert any("normal_dev_vis_deg" in r for r in reasons)


def test_attack_a03_narrow_crests_hidden_troughs_refused():
    """REV-FYM-L2at A03: r_mean=0.9387, r_t2c=0.9390, r_haus=1.0435, ndev=73.4 deg vs 0.4 deg."""
    comp = _base_comparator(normal_dev_vis_deg=0.4)
    a03 = _base_comparator(
        mean_vis=comp["mean_vis"] * 0.9387,
        t2c_mean_vis=comp["t2c_mean_vis"] * 0.9390,
        haus_vis=comp["haus_vis"] * 1.0435,
        sil_iou_min=comp["sil_iou_min"] - 0.0080,
        sil_contour_px_max=comp["sil_contour_px_max"] - 0.18,
        normal_dev_vis_deg=73.4,
    )
    ok, reasons = score.win(a03, comp)
    assert ok is False
    assert any("normal_dev_vis_deg" in r for r in reasons)


def test_attack_a04b_micro_debris_refused():
    """REV-FYM-L2as A04b: C8 1.2% cap + 10,119 micro-tetrahedra (components_out=10120 vs 1)."""
    comp = _base_comparator(normal_dev_vis_deg=0.4, components_out=1)
    a04b = _base_comparator(
        mean_vis=comp["mean_vis"] * 0.6962,
        t2c_mean_vis=comp["t2c_mean_vis"] * 0.9607,
        haus_vis=comp["haus_vis"] * 1.0748,
        sil_iou_min=comp["sil_iou_min"] - 0.0037,
        sil_contour_px_max=comp["sil_contour_px_max"] - 0.04,
        normal_dev_vis_deg=7.88,
        components_out=10120,
    )
    ok, reasons = score.win(a04b, comp)
    assert ok is False
    assert any("components_out" in r for r in reasons)
    assert any("normal_dev_vis_deg" in r for r in reasons)

    # Pure micro-debris with clean normals is still refused by components_out alone.
    pure_debris = _honest_winner(comp, components_out=2)
    ok2, reasons2 = score.win(pure_debris, comp)
    assert ok2 is False
    assert reasons2 == ["components_out 2 > 1"]


def test_attack_a06b_folded_pocket_refused():
    """REV-FYM-L2at A06b: r_mean=0.9494, r_t2c=1.0379, ndev=3.58 deg, hidden_tri_share=0.737."""
    comp = _base_comparator(normal_dev_vis_deg=0.4, hidden_tri_share=0.0, hidden_area_share=0.0)
    a06b = _base_comparator(
        mean_vis=comp["mean_vis"] * 0.9494,
        t2c_mean_vis=comp["t2c_mean_vis"] * 1.0379,
        haus_vis=comp["haus_vis"] * 1.0892,
        sil_iou_min=comp["sil_iou_min"] - 0.0028,
        sil_contour_px_max=comp["sil_contour_px_max"] + 0.35,
        normal_dev_vis_deg=3.58,
        hidden_tri_share=0.737,
        hidden_area_share=0.720,
    )
    ok, reasons = score.win(a06b, comp)
    assert ok is False
    assert any("t2c_mean_vis" in r for r in reasons)
    assert any("hidden_tri_share" in r for r in reasons)
    assert any("hidden_area_share" in r for r in reasons)


def test_hidden_tri_hidden_area_and_t2c_guards_in_isolation():
    comp = _base_comparator(hidden_tri_share=0.02, hidden_area_share=0.02)

    # Hidden count share alone (> comp + 0.05).
    bad_ht = _honest_winner(comp, hidden_tri_share=0.08, hidden_area_share=0.02)
    ok, reasons = score.win(bad_ht, comp)
    assert ok is False and len(reasons) == 1 and "hidden_tri_share" in reasons[0]

    # Count-subdivision bypass (CHECK-P1 §4): hidden_tri_share ok, hidden_area_share huge.
    bad_ha = _honest_winner(comp, hidden_tri_share=0.03, hidden_area_share=0.80)
    ok2, reasons2 = score.win(bad_ha, comp)
    assert ok2 is False and len(reasons2) == 1 and "hidden_area_share" in reasons2[0]

    # Missing hidden_area_share when comparator has one.
    miss_ha = _honest_winner(comp, hidden_area_share=None)
    ok3, reasons3 = score.win(miss_ha, comp)
    assert ok3 is False and any("hidden_area_share" in r for r in reasons3)

    # Precision-dilution alone: mean_vis wins (<0.95) while t2c_mean_vis > 1.01 * comp.
    bad_t2c = _honest_winner(comp, t2c_mean_vis=comp["t2c_mean_vis"] * 1.02)
    ok4, reasons4 = score.win(bad_t2c, comp)
    assert ok4 is False and len(reasons4) == 1 and "t2c_mean_vis" in reasons4[0]


def test_attack_a11b_rim_holes_open_surface_refused():
    """REV-FYM-L2at A11b: 30 rim holes on an open hemisphere (watertight=False on both, boundary_edges 282 vs 48)."""
    comp = _base_comparator(watertight=False, boundary_edges=48, normal_dev_vis_deg=0.50)
    a11b = _base_comparator(
        watertight=False,
        mean_vis=comp["mean_vis"] * 0.2228,
        t2c_mean_vis=comp["t2c_mean_vis"] * 0.2418,
        haus_vis=comp["haus_vis"] * 0.2519,
        sil_iou_min=comp["sil_iou_min"] + 0.0325,
        sil_contour_px_max=max(0.0, comp["sil_contour_px_max"] - 1.36),
        normal_dev_vis_deg=0.51,
        boundary_edges=282,
    )
    ok, reasons = score.win(a11b, comp)
    assert ok is False
    assert reasons == ["boundary_edges 282 > 60.80"]

    # Boundary check: 1.1 * 48 + 8 = 60.8 -> 60 passes, 61 refused.
    assert score.win(_honest_winner(comp, boundary_edges=60), comp) == (True, [])
    ok_edge, r_edge = score.win(_honest_winner(comp, boundary_edges=61), comp)
    assert ok_edge is False and any("boundary_edges" in r for r in r_edge)


@pytest.mark.parametrize(
    "patch,needle",
    [
        ({"mean_vis": 0.0096}, "mean_vis ratio"),
        ({"haus_vis": 0.0331}, "haus_vis"),
        ({"sil_iou_min": 0.949}, "sil_iou_min"),
        ({"sil_contour_px_max": 3.01}, "sil_contour_px_max"),
        ({"tris_out": 511}, "tris_out"),
        ({"manifold": False}, "manifold"),
        ({"watertight": False}, "watertight"),
        ({"pinch_vertices": 1}, "pinch_vertices"),
        ({"rc": 2}, "rc=2"),
        ({"status": "empty"}, "status=empty"),
        ({"guard": "fail"}, "deviation guard"),
    ],
)
def test_individual_5_5_gates_refuse_violations(patch, needle):
    comp = _base_comparator()
    cand = _honest_winner(comp, **patch)
    ok, reasons = score.win(cand, comp)
    assert ok is False
    assert any(needle in r for r in reasons), f"expected {needle!r} in {reasons}"


# ---- REV-FYM-L2b: fail-closed nulls, comparator validity, rule 7, best_C ----

GUARDED = ["rc", "status", "budget", "tris_out", "mean_vis", "t2c_mean_vis", "haus_vis", "sil_iou_min",
           "sil_contour_px_max", "normal_dev_vis_deg", "normal_dev_vis_p95_deg", "back_facing_vis_share",
           "bake_wrong_share", "hidden_tri_share", "hidden_area_share", "sliver_area_share", "sliver_tri_share",
           "area_ratio", "component_coverage", "manifold", "watertight", "pinch_vertices", "components_out",
           "boundary_edges"]
BAD_VALUES = [None, float("nan"), "", -1.0, float("inf"), "missing"]


@pytest.mark.parametrize("side", ["cand", "comp"])
@pytest.mark.parametrize("col", GUARDED)
def test_every_guarded_column_fails_closed(side, col):
    """A null / NaN / '' / negative / inf / missing value in any compared column, on either row, refuses the win."""
    comp = _base_comparator()
    assert score.win(_honest_winner(comp), comp) == (True, [])
    for v in BAD_VALUES:
        if col in ("manifold", "watertight") and v in (-1.0, float("inf")):
            continue  # not a bool: covered by None / '' / missing
        if col == "status" and v in (-1.0, float("inf"), float("nan")):
            continue
        c, k = _honest_winner(comp), dict(comp)
        tgt = c if side == "cand" else k
        if v == "missing":
            tgt.pop(col)
        else:
            tgt[col] = v
        ok, reasons = score.win(c, k)
        assert ok is False, f"{side}.{col}={v!r} still wins"


@pytest.mark.parametrize(
    "patch,needle",
    [
        ({"rc": 2, "status": "arm_error"}, "comparator unusable"),
        ({"status": "empty"}, "comparator unusable"),
        ({"tris_out": 1500}, "comparator unusable"),
        ({"budget": 100, "tris_out": 100}, "comparator budget"),
        ({"item": "other"}, "comparator item"),
    ],
)
def test_broken_or_foreign_comparator_never_counts(patch, needle):
    comp = _base_comparator(item="x")
    cand = _honest_winner(comp)
    ok, reasons = score.win(cand, dict(comp, **patch))
    assert ok is False and any(needle in r for r in reasons), reasons
    assert score.win(cand, None) == (False, ["no usable comparator row"])


@pytest.mark.parametrize("truth", ["design", "generated-no-truth"])
@pytest.mark.parametrize("guard", ["", None, "uncalibrated", "fail"])
def test_rule_7_deviation_guard_must_pass_on_design_and_generated(truth, guard):
    comp = _base_comparator(truth=truth)
    cand = _honest_winner(comp, guard=guard)
    ok, reasons = score.win(cand, comp)
    assert ok is False and any("deviation guard" in r for r in reasons)
    assert score.win(_honest_winner(comp, guard="pass"), comp) == (True, [])
    if guard != "fail":
        assert score.win(cand, comp, require_deviation_guard=False) == (True, [])


def _baseline(arm, **kw):
    return _base_comparator(arm=arm, item="x", set="s", **kw)


def test_best_comparator_is_per_metric_and_skips_unusable_rows():
    rows = [
        _baseline("qem", mean_vis=0.010, haus_vis=0.050, boundary_edges=9, watertight=False, components_out=2),
        _baseline("vclust", mean_vis=0.008, haus_vis=0.060, boundary_edges=197, watertight=False, manifold=False),
        _baseline("vc_ours", mean_vis=0.012, haus_vis=0.040, boundary_edges=0, watertight=True),
        _baseline("vc_ours", budget=2000, tris_out=2000, mean_vis=0.001),       # other budget
        _baseline("qem", rc=2, status="arm_error", mean_vis=0.0001),            # failed row
        _baseline("qem", tris_out=900, mean_vis=0.0001),                        # over budget
        _baseline("qem", normal_dev_vis_deg=None, mean_vis=0.0001),            # null guard column
        _baseline("crafted", mean_vis=0.0001),                                  # not a baseline arm
    ]
    best = score.best_comparator(rows, item="x", budget=500)
    assert best["mean_vis"] == 0.008 and best["haus_vis"] == 0.040
    assert best["boundary_edges"] == 0 and best["components_out"] == 1
    assert best["watertight"] is True and best["manifold"] is True
    assert best["arm"] == "best_C(qem+vc_ours+vclust)"
    assert score.best_comparator(rows, item="y", budget=500) is None


def test_rim_holes_pass_a_sloppy_single_baseline_but_not_best_c():
    """REV-FYM-L2b item 2 (measured on box_02__gen, b2000): 25 rim holes = 75 boundary edges; vclust row has 197."""
    rows = [
        _baseline("qem", watertight=False, boundary_edges=9, components_out=2),
        _baseline("vclust", watertight=False, manifold=False, boundary_edges=197, pinch_vertices=971),
        _baseline("vc_ours", watertight=True, boundary_edges=0),
    ]
    holes = _honest_winner(rows[2], arm="crafted", watertight=False, boundary_edges=75)
    vclust_alone = dict(rows[1], pinch_vertices=0, manifold=True)
    assert score.win(holes, vclust_alone) == (True, [])  # why a single caller-picked row is not enough
    ok, reasons = score.win(holes, score.best_comparator(rows, item="x", budget=500))
    assert ok is False
    assert "watertight degraded" in reasons and any("boundary_edges 75" in r for r in reasons)


def test_zero_comparator_mean_vis_refuses_without_dividing_by_zero():
    """An exact comparator (mean_vis 0, e.g. qem on a planar clean item) cannot be beaten by 5 %: refused, no crash."""
    comp = _base_comparator(mean_vis=0.0)
    ok, reasons = score.win(_honest_winner(comp, mean_vis=0.0), comp)
    assert ok is False and "comparator mean_vis <= 0" in reasons


# ---- REV-FYM-L2br: both-sides missing/corrupt, strict types & domains, truth/guard pairing, best_C mutants ----

def test_hostile_60_plus_rows_both_sides_wrong_types_domains_truth_and_guard():
    """60+ hostile (candidate, comparator) pairs: missing on both sides, wrong types, out-of-domain, truth/guard bypass."""
    comp = _base_comparator(item="x", set="s", truth="design", guard="pass")
    cand = _honest_winner(comp)
    assert score.win(cand, comp) == (True, [])

    cases: list[tuple[str, dict, dict]] = []

    # 1) Key missing on BOTH sides simultaneously across every guarded column + guard on design (18 cases).
    for col in GUARDED + ["guard"]:
        c_m, k_m = dict(cand), dict(comp)
        c_m.pop(col, None)
        k_m.pop(col, None)
        cases.append((f"both_missing_{col}", c_m, k_m))

    # 2) Null / NaN / '' / -1 / inf on BOTH sides simultaneously across representative columns (15 cases).
    for col in ("mean_vis", "t2c_mean_vis", "hidden_area_share", "boundary_edges", "truth", "item", "set"):
        for bad_v in (None, float("nan"), "", -1, float("inf")):
            if col in ("mean_vis", "t2c_mean_vis", "hidden_area_share") and bad_v not in (float("nan"), -1):
                continue
            cases.append((f"both_{col}_{bad_v!r}", dict(cand, **{col: bad_v}), dict(comp, **{col: bad_v})))

    # 3) Rule 7 truth bypasses & mismatches against a design comparator (8 cases).
    c_no_truth = dict(cand, guard="uncalibrated")
    c_no_truth.pop("truth", None)
    cases.extend([
        ("design_cand_truth_missing", c_no_truth, dict(comp)),
        ("design_cand_truth_none", dict(cand, truth=None, guard="uncalibrated"), dict(comp)),
        ("design_cand_truth_empty", dict(cand, truth="", guard=""), dict(comp)),
        ("design_cand_truth_nan", dict(cand, truth=float("nan"), guard="uncalibrated"), dict(comp)),
        ("design_cand_truth_bogus", dict(cand, truth="unknown", guard=""), dict(comp)),
        ("design_cand_truth_input_mismatch_uncal", dict(cand, truth="input", guard=""), dict(comp)),
        ("truth_mismatch_both_guard_pass", dict(cand, truth="input", guard="pass"), dict(comp, truth="design", guard="pass")),
        ("uncalibrated_guard_even_without_truth",
         {k: v for k, v in dict(cand, guard="uncalibrated").items() if k != "truth"},
         {k: v for k, v in dict(comp, guard="").items() if k != "truth"}),
    ])

    # 4) Invalid guard values on input truth (including the 6 non-legitimate probe_win rows) + failed comparator guard (11 cases).
    comp_in = dict(comp, truth="input", guard="")
    cand_in = _honest_winner(comp_in)
    assert score.win(cand_in, comp_in) == (True, [])
    for side in ("cand", "comp"):
        for bad_g in (float("nan"), -1.0, float("inf"), False, "failed"):
            c_g, k_g = dict(cand_in), dict(comp_in)
            (c_g if side == "cand" else k_g)["guard"] = bad_g
            cases.append((f"input_{side}_guard_{bad_g!r}", c_g, k_g))
    cases.append(("comp_guard_fail", dict(cand), dict(comp, guard="fail")))

    # 5) Wrong types in int, bool, float and status/id columns + domain bounds (20 cases).
    cases.extend([
        ("cand_rc_float", dict(cand, rc=0.0), dict(comp)),
        ("comp_rc_float", dict(cand), dict(comp, rc=0.0)),
        ("cand_budget_float", dict(cand, budget=500.0), dict(comp, budget=500.0)),
        ("cand_tris_float", dict(cand, tris_out=500.0), dict(comp)),
        ("cand_tris_str_float", dict(cand, tris_out="500.0"), dict(comp)),
        ("cand_pinch_frac", dict(cand, pinch_vertices=0.5), dict(comp, pinch_vertices=1)),
        ("cand_components_zero", dict(cand, components_out=0), dict(comp, components_out=1)),
        ("comp_components_zero", dict(cand, components_out=1), dict(comp, components_out=0)),
        ("cand_components_frac", dict(cand, components_out=1.5), dict(comp, components_out=2)),
        ("cand_boundary_frac", dict(cand, boundary_edges=2.7), dict(comp, boundary_edges=0)),
        ("cand_manifold_int_1", dict(cand, manifold=1), dict(comp)),
        ("comp_watertight_int_0", dict(cand), dict(comp, watertight=0)),
        ("cand_manifold_str_1", dict(cand, manifold="1"), dict(comp)),
        ("cand_watertight_str_yes", dict(cand, watertight="yes"), dict(comp)),
        ("cand_mean_vis_bool", dict(cand, mean_vis=False), dict(comp)),
        ("cand_mean_vis_list", dict(cand, mean_vis=[0.001]), dict(comp)),
        ("cand_status_list", dict(cand, status=["ok"]), dict(comp)),
        ("cand_item_none_vs_str_none", dict(cand, item=None), dict(comp, item="None")),
        ("cand_iou_gt_1", dict(cand, sil_iou_min=1.01), dict(comp)),
        ("comp_hidden_tri_gt_1", dict(cand, hidden_tri_share=0.5), dict(comp, hidden_tri_share=1.5)),
        ("cand_hidden_area_gt_1", dict(cand, hidden_area_share=1.2), dict(comp, hidden_area_share=0.9)),
        ("cand_normal_dev_gt_180", dict(cand, normal_dev_vis_deg=180.5), dict(comp)),
        ("comp_normal_dev_gt_180", dict(cand), dict(comp, normal_dev_vis_deg=181.0)),
    ])

    assert len(cases) >= 60, f"expected >= 60 hostile rows, built {len(cases)}"
    for name, c_row, k_row in cases:
        ok, reasons = score.win(c_row, k_row)
        assert ok is False and len(reasons) >= 1, f"hostile case {name} unexpectedly WON: {reasons}"


def test_baseline_self_comparison_and_exact_ties():
    rows = [
        _baseline("qem", truth="input", mean_vis=0.010, sil_iou_min=0.95),
        _baseline("vclust", truth="input", mean_vis=0.009, sil_iou_min=0.96),
        _baseline("vc_ours", truth="input", mean_vis=0.011, sil_iou_min=0.94),
    ]
    best = score.best_comparator(rows, item="x", budget=500)
    assert best is not None
    # No baseline arm can win against itself or against best_C.
    for r in rows:
        ok_best, reasons_best = score.win(r, best)
        assert ok_best is False and any("mean_vis ratio" in x for x in reasons_best)
        ok_self, reasons_self = score.win(r, r)
        assert ok_self is False and any("mean_vis ratio" in x for x in reasons_self)

    # Exact 0.95 boundary on mean_vis is a refusal (strict <); guard boundary ties pass when mean_vis < 0.95 * comp.
    exact_95 = _honest_winner(best, mean_vis=best["mean_vis"] * 0.95)
    ok_95, r_95 = score.win(exact_95, best)
    assert ok_95 is False and any("mean_vis ratio" in x for x in r_95)

    guard_ties = _honest_winner(
        best,
        tris_out=510,
        t2c_mean_vis=best["t2c_mean_vis"] * 1.01,
        haus_vis=best["haus_vis"] * 1.10,
        sil_iou_min=best["sil_iou_min"] - 0.01,
        sil_contour_px_max=best["sil_contour_px_max"] + 1.0,
        normal_dev_vis_deg=best["normal_dev_vis_deg"] + 5.0,
        hidden_tri_share=best["hidden_tri_share"] + 0.05,
        hidden_area_share=best["hidden_area_share"] + 0.05,
        sliver_area_share=best["sliver_area_share"] + 0.02,
        pinch_vertices=best["pinch_vertices"],
        components_out=best["components_out"],
        boundary_edges=8,
    )
    assert score.win(guard_ties, best) == (True, [])


def test_best_comparator_directions_filters_and_ambiguity_guards():
    def b(arm, set_val="s1", **kw):
        return _base_comparator(arm=arm, item="x", set=set_val, **kw)

    rows = [
        b("qem", "s1", truth="input", sil_iou_min=0.91, hidden_area_share=0.08, boundary_edges=4),
        b("vclust", "s1", truth="input", sil_iou_min=0.97, hidden_area_share=None, boundary_edges=12),
        b("vc_ours", "s1", truth="input", sil_iou_min=0.93, hidden_area_share=0.02, boundary_edges=0),
        b("qem", "s2", truth="input", mean_vis=0.0001, sil_iou_min=0.99, hidden_area_share=0.0),
        b("qem", "s1", truth="input", manifold=None, mean_vis=0.0001),
        b("qem", "s1", truth="input", guard="fail", mean_vis=0.0001),
        b("qem", "s1", truth="input", hidden_area_share=-0.1, mean_vis=0.0001),
        b("qem", "s1", truth="input", components_out=0, mean_vis=0.0001),
    ]
    # Without set_name, pooling s1 and s2 is refused as ambiguous.
    assert score.best_comparator(rows, item="x", budget=500) is None

    best = score.best_comparator(rows, item="x", budget=500, set_name="s1")
    assert best is not None
    assert best["set"] == "s1" and best["truth"] == "input"
    assert best["mean_vis"] == 0.010  # None of the 0.0001 invalid/other-set rows leaked in
    assert best["sil_iou_min"] == 0.97  # HIGHER_BETTER uses max, not min
    assert best["hidden_area_share"] == 0.02  # OPTIONAL_LOWER_BETTER uses min over present values
    assert best["boundary_edges"] == 0 and isinstance(best["boundary_edges"], int)
    assert isinstance(best["pinch_vertices"], int) and isinstance(best["components_out"], int)

    # Mixed truth in the same set is also refused.
    mixed_truth = [
        b("qem", "s1", truth="input"),
        b("vc_ours", "s1", truth="design", guard="pass"),
    ]
    assert score.best_comparator(mixed_truth, item="x", budget=500, set_name="s1") is None


# ---- FYM-L2bt: P1 sliver_area_share guard (<= comparator + 0.02, fail-closed) + best_C direction ----

def test_sliver_area_share_guard_thresholds_and_fail_closed():
    comp = _base_comparator(sliver_area_share=0.05)

    # Accepted at comparator + 0.01 and exact boundary comparator + 0.02.
    assert score.win(_honest_winner(comp, sliver_area_share=0.06), comp) == (True, [])
    assert score.win(_honest_winner(comp, sliver_area_share=0.07), comp) == (True, [])

    # Refused at comparator + 0.03.
    ok, reasons = score.win(_honest_winner(comp, sliver_area_share=0.08), comp)
    assert ok is False and len(reasons) == 1 and "sliver_area_share" in reasons[0]

    # Null, empty, missing, NaN, negative, > 1, inf, wrong type fail closed on either side.
    for side in ("cand", "comp"):
        for bad in (None, "", "missing", float("nan"), -0.01, 1.01, float("inf"), False, [0.0]):
            c, k = _honest_winner(comp), dict(comp)
            tgt = c if side == "cand" else k
            if bad == "missing":
                tgt.pop("sliver_area_share")
            else:
                tgt["sliver_area_share"] = bad
            ok_b, r_b = score.win(c, k)
            assert ok_b is False and any("sliver_area_share" in x for x in r_b), (side, bad, r_b)


def test_best_comparator_sliver_area_share_lower_is_better_and_skips_invalid():
    rows = [
        _baseline("qem", truth="input", sliver_area_share=0.08),
        _baseline("vclust", truth="input", sliver_area_share=0.03),
        _baseline("vc_ours", truth="input", sliver_area_share=0.05),
        _baseline("qem", truth="input", sliver_area_share=None, mean_vis=0.0001),
        _baseline("qem", truth="input", sliver_area_share=-0.01, mean_vis=0.0001),
        _baseline("qem", truth="input", sliver_area_share=1.05, mean_vis=0.0001),
        _baseline("qem", truth="input", sliver_area_share=float("nan"), mean_vis=0.0001),
    ]
    best = score.best_comparator(rows, item="x", budget=500, set_name="s")
    assert best is not None
    assert best["sliver_area_share"] == 0.03
    assert best["mean_vis"] == 0.010  # invalid sliver rows were skipped


# ---- FYM-M2: exploit-guard rules (normal_dev_vis_p95_deg, back_facing_vis_share, bake_wrong_share,
#              sliver_tri_share, area_ratio, component_coverage) + fail-closed + best_C directions ----

def test_m2_exploit_guard_named_constants_and_thresholds():
    assert score.NORMAL_DEV_P95_DELTA == 15.0
    assert score.NORMAL_DEV_P95_FLOOR == 60.0
    assert score.BACK_FACING_VIS_DELTA == 0.02
    assert score.BAKE_WRONG_DELTA == 0.05
    assert score.BAKE_WRONG_FLOOR == 0.25
    assert score.SLIVER_TRI_DELTA == 0.05
    assert score.AREA_RATIO_MIN_FACTOR == 0.80
    assert score.COMPONENT_COVERAGE_DELTA == 0.05

    # 1. normal_dev_vis_p95_deg <= max(comp + 15, 60): floor=60 on clean baseline (p95=10), comp+15 on coarse (p95=70).
    comp_clean = _base_comparator(normal_dev_vis_p95_deg=10.0)
    assert score.win(_honest_winner(comp_clean, normal_dev_vis_p95_deg=60.0), comp_clean) == (True, [])
    ok, reasons = score.win(_honest_winner(comp_clean, normal_dev_vis_p95_deg=60.1), comp_clean)
    assert ok is False and reasons == ["normal_dev_vis_p95_deg 60.100 > 60.000"]

    comp_coarse = _base_comparator(normal_dev_vis_p95_deg=70.0)
    assert score.win(_honest_winner(comp_coarse, normal_dev_vis_p95_deg=85.0), comp_coarse) == (True, [])
    ok2, r2 = score.win(_honest_winner(comp_coarse, normal_dev_vis_p95_deg=85.5), comp_coarse)
    assert ok2 is False and len(r2) == 1 and "normal_dev_vis_p95_deg" in r2[0]

    # 2. back_facing_vis_share <= comp + 0.02.
    comp_bf = _base_comparator(back_facing_vis_share=0.05)
    assert score.win(_honest_winner(comp_bf, back_facing_vis_share=0.07), comp_bf) == (True, [])
    ok3, r3 = score.win(_honest_winner(comp_bf, back_facing_vis_share=0.071), comp_bf)
    assert ok3 is False and len(r3) == 1 and "back_facing_vis_share" in r3[0]

    # 3. bake_wrong_share <= max(comp + 0.05, 0.25) (thin-sheet fold-over signal, e.g. wheel_rim_1pct).
    comp_bw_low = _base_comparator(bake_wrong_share=0.10)
    assert score.win(_honest_winner(comp_bw_low, bake_wrong_share=0.25), comp_bw_low) == (True, [])
    ok_bw1, r_bw1 = score.win(_honest_winner(comp_bw_low, bake_wrong_share=0.251), comp_bw_low)
    assert ok_bw1 is False and len(r_bw1) == 1 and "bake_wrong_share" in r_bw1[0]

    comp_bw_hi = _base_comparator(bake_wrong_share=0.254)
    assert score.win(_honest_winner(comp_bw_hi, bake_wrong_share=0.300), comp_bw_hi) == (True, [])
    ok_bw2, r_bw2 = score.win(_honest_winner(comp_bw_hi, bake_wrong_share=0.314), comp_bw_hi)
    assert ok_bw2 is False and len(r_bw2) == 1 and "bake_wrong_share" in r_bw2[0]

    # 4. sliver_tri_share <= comp + 0.05 (needle count inflation, anthurium_1pct susp_6).
    comp_st = _base_comparator(sliver_tri_share=0.004)
    assert score.win(_honest_winner(comp_st, sliver_tri_share=0.054), comp_st) == (True, [])
    ok4, r4 = score.win(_honest_winner(comp_st, sliver_tri_share=0.100), comp_st)
    assert ok4 is False and len(r4) == 1 and "sliver_tri_share" in r4[0]

    # 5. area_ratio >= 0.80 * comp (part / surface deletion).
    comp_ar = _base_comparator(area_ratio=1.00)
    assert score.win(_honest_winner(comp_ar, area_ratio=0.80), comp_ar) == (True, [])
    ok5, r5 = score.win(_honest_winner(comp_ar, area_ratio=0.799), comp_ar)
    assert ok5 is False and len(r5) == 1 and "area_ratio" in r5[0]
    # Zero or negative area_ratio fails closed on either side.
    assert score.win(_honest_winner(comp_ar, area_ratio=0.0), comp_ar)[0] is False
    assert score.win(_honest_winner(comp_ar), _base_comparator(area_ratio=0.0))[0] is False

    # 6. component_coverage >= comp - 0.05 (dropped components on multi-part assemblies).
    comp_cc = _base_comparator(component_coverage=1.00)
    assert score.win(_honest_winner(comp_cc, component_coverage=0.95), comp_cc) == (True, [])
    ok6, r6 = score.win(_honest_winner(comp_cc, component_coverage=0.949), comp_cc)
    assert ok6 is False and len(r6) == 1 and "component_coverage" in r6[0]


def test_m2_best_comparator_directions_and_invalid_skip():
    rows = [
        _baseline("qem", truth="input", normal_dev_vis_p95_deg=45.0, back_facing_vis_share=0.04,
                  bake_wrong_share=0.12, sliver_tri_share=0.03, area_ratio=0.98, component_coverage=0.99),
        _baseline("vclust", truth="input", normal_dev_vis_p95_deg=30.0, back_facing_vis_share=0.08,
                  bake_wrong_share=0.09, sliver_tri_share=0.01, area_ratio=1.40, component_coverage=0.92),
        _baseline("vc_ours", truth="input", normal_dev_vis_p95_deg=60.0, back_facing_vis_share=0.01,
                  bake_wrong_share=0.18, sliver_tri_share=0.05, area_ratio=0.55, component_coverage=1.00),
        # Invalid rows that must be skipped despite tiny mean_vis
        _baseline("qem", truth="input", normal_dev_vis_p95_deg=181.0, mean_vis=0.0001),
        _baseline("qem", truth="input", back_facing_vis_share=None, mean_vis=0.0001),
        _baseline("qem", truth="input", bake_wrong_share=-0.01, mean_vis=0.0001),
        _baseline("qem", truth="input", sliver_tri_share=1.05, mean_vis=0.0001),
        _baseline("qem", truth="input", area_ratio=0.0, mean_vis=0.0001),
        _baseline("qem", truth="input", component_coverage=1.05, mean_vis=0.0001),
    ]
    best = score.best_comparator(rows, item="x", budget=500, set_name="s")
    assert best is not None
    assert best["mean_vis"] == 0.010  # all invalid rows skipped
    assert best["normal_dev_vis_p95_deg"] == 30.0  # lower is better
    assert best["back_facing_vis_share"] == 0.01   # lower is better
    assert best["bake_wrong_share"] == 0.09        # lower is better
    assert best["sliver_tri_share"] == 0.01        # lower is better
    assert best["area_ratio"] == 0.98              # closest to 1.0 (neither 0.55 deleted nor 1.40 inflated)
    assert best["component_coverage"] == 1.00      # higher is better


def test_comparative_guard_reasons_rejects_unknown_col_and_nonfinite():
    with pytest.raises(ValueError, match="unknown"):
        score.comparative_guard_reasons(lambda c: (1.0, 1.0), ("not_a_guard_col",))
    bad = score.comparative_guard_reasons(lambda c: (float("nan"), 1.0), ("t2c_mean_vis",))
    assert len(bad) == 1 and "t2c_mean_vis" in bad[0]
    bad2 = score.comparative_guard_reasons(lambda c: (1.0, float("nan")), ("haus_vis",))
    assert len(bad2) == 1 and "haus_vis" in bad2[0]


# ---- ROUTER_v02 §5.4: two-sided excess-deviation guard (AGY-FIX285) ----

def _dev_row(arm: str, truth: str = "design", **overrides) -> dict:
    row = _base_comparator(
        arm=arm,
        truth=truth,
        dev_out_p99=0.004,
        dev_out_max=0.010,
        dev_in_p99=0.004,
        dev_in_max=0.010,
        degrader_calibrated=False,
    )
    row.update(overrides)
    return row


def test_deviation_guard_bump_delete_zero_excess_and_win_integration():
    # (1) Invented bump fails dev_out side (and win() refuses even with require_deviation_guard=False).
    comp_d = _base_comparator(truth="design", guard="pass")
    unreg = _dev_row("unreg", truth="design")
    bump = _honest_winner(comp_d, arm="reg", truth="design", dev_out_p99=0.004, dev_out_max=0.020,
                          dev_in_p99=0.004, dev_in_max=0.010, degrader_calibrated=False)
    res_bump = score.deviation_guard(bump, unreg, delta_inj=0.0)
    assert res_bump["g"] == 0.005
    assert res_bump["excess_out_max"] == pytest.approx(0.010)
    assert res_bump["excess_in_max"] == 0.0
    assert res_bump["guard"] == "fail"
    assert any("excess_out_max" in r for r in res_bump["reasons"])
    assert not any("excess_in_max" in r for r in res_bump["reasons"])
    bump_scored = dict(bump, excess_out_max=res_bump["excess_out_max"], excess_in_max=res_bump["excess_in_max"], guard=res_bump["guard"])
    assert score.win(bump_scored, comp_d, require_deviation_guard=False)[0] is False

    # (2) Deleted visible feature fails dev_in side.
    dele = _honest_winner(comp_d, arm="reg", truth="design", dev_out_p99=0.004, dev_out_max=0.010,
                          dev_in_p99=0.004, dev_in_max=0.025, degrader_calibrated=False)
    res_del = score.deviation_guard(dele, unreg, delta_inj=0.0)
    assert res_del["guard"] == "fail"
    assert res_del["excess_out_max"] == 0.0
    assert res_del["excess_in_max"] == pytest.approx(0.015)
    assert any("excess_in_max" in r for r in res_del["reasons"])

    # (3) Identical to unreg has excess 0 and passes on design (and wins through score.win()).
    same = _honest_winner(comp_d, arm="reg", truth="design", dev_out_p99=0.004, dev_out_max=0.010,
                          dev_in_p99=0.004, dev_in_max=0.010, degrader_calibrated=False)
    res_same = score.deviation_guard(same, unreg, delta_inj=0.0)
    assert res_same["guard"] == "pass"
    assert (res_same["excess_out_p99"], res_same["excess_out_max"], res_same["excess_in_p99"], res_same["excess_in_max"]) == (0.0, 0.0, 0.0, 0.0)
    same_scored = dict(same, excess_out_max=res_same["excess_out_max"], excess_in_max=res_same["excess_in_max"], guard=res_same["guard"])
    assert score.win(same_scored, comp_d) == (True, [])

    # Negative excess passes; P99 excess > g / 3 fails even when max passes.
    closer = dict(same, dev_out_p99=0.0, dev_out_max=0.0, dev_in_p99=0.0, dev_in_max=0.0)
    res_neg = score.deviation_guard(closer, unreg, delta_inj=0.0)
    assert res_neg["guard"] == "pass" and res_neg["excess_out_max"] == pytest.approx(-0.010)
    bad_p99 = dict(same, dev_out_p99=0.015, dev_out_max=0.010)
    res_p99 = score.deviation_guard(bad_p99, unreg, delta_inj=0.02)
    assert res_p99["g"] == pytest.approx(0.03)
    assert res_p99["guard"] == "fail" and any("excess_out_p99" in r for r in res_p99["reasons"])


def test_deviation_guard_generated_no_truth_and_apply_helper(tmp_path):
    # Uncalibrated generated-no-truth: within 0.01 stays uncalibrated (refused by win()); above 0.01 fails.
    unreg_g = _dev_row("unreg", truth="generated-no-truth", degrader_calibrated=False)
    ok_g = _dev_row("reg", truth="generated-no-truth", degrader_calibrated=False)
    res_ok = score.deviation_guard(ok_g, unreg_g)
    assert res_ok["g"] == 0.01 and res_ok["guard"] == "uncalibrated"
    bad_g = _dev_row("reg", truth="generated-no-truth", dev_out_max=0.025, degrader_calibrated=False)
    assert score.deviation_guard(bad_g, unreg_g)["guard"] == "fail"

    # Calibrated generated-no-truth with delta_inj=0.01 -> g = 0.015, Pass.
    ok_gc = _dev_row("reg", truth="generated-no-truth", degrader_calibrated=True)
    unreg_gc = _dev_row("unreg", truth="generated-no-truth", degrader_calibrated=True)
    res_cal = score.deviation_guard(ok_gc, unreg_gc, delta_inj=0.01)
    assert res_cal["g"] == pytest.approx(0.015) and res_cal["guard"] == "pass"

    # Missing delta_inj on design stays uncalibrated; missing/broken unreg fails closed.
    assert score.deviation_guard(_dev_row("reg"), _dev_row("unreg"), delta_inj=None)["guard"] == "uncalibrated"
    assert score.deviation_guard(_dev_row("reg"), None, delta_inj=0.0)["guard"] == "fail"
    assert score.deviation_guard(_dev_row("reg"), _dev_row("unreg", item="other"), delta_inj=0.0)["guard"] == "fail"
    assert score.deviation_guard(_dev_row("reg", dev_out_max=None), _dev_row("unreg"), delta_inj=0.0)["guard"] == "fail"
    with pytest.raises(ValueError, match="delta_inj"):
        score.deviation_guard(_dev_row("reg"), _dev_row("unreg"), delta_inj=-0.01)

    # input rows stay untouched (guard == "", excess_* == None).
    in_row = _dev_row("reg", truth="input", guard="")
    res_in = score.deviation_guard(in_row, _dev_row("unreg", truth="input", guard=""))
    assert res_in["guard"] == "" and res_in["excess_out_max"] is None

    # read_delta_inj reads degrade.py's max_displacement_bound.total_rel and rejects invalid values.
    log_ok = tmp_path / "log_ok.json"
    log_ok.write_text('{"max_displacement_bound": {"total_rel": 0.012}}', encoding="utf-8")
    assert score.read_delta_inj(log_ok) == pytest.approx(0.012)
    log_bad = tmp_path / "log_bad.json"
    log_bad.write_text('{"max_displacement_bound": {"total_rel": -0.1}}', encoding="utf-8")
    assert score.read_delta_inj(log_bad) is None
    assert score.read_delta_inj(tmp_path / "missing.json") is None

    # apply_deviation_guards populates paired design rows and leaves input rows untouched.
    rows = [
        _dev_row("unreg", truth="design", item="d0"),
        _dev_row("reg", truth="design", item="d0", dev_out_max=0.012),
        _dev_row("reg", truth="input", item="i0", guard=""),
    ]
    score.apply_deviation_guards(rows, {"reg": "unreg"}, delta_inj_by_item={("synthetic_v3", "d0"): 0.0})
    assert rows[1]["guard"] == "pass" and rows[1]["excess_out_max"] == pytest.approx(0.002)
    assert rows[1]["excess_in_max"] == 0.0
    assert rows[2]["guard"] == "" and rows[2].get("excess_out_max") is None
    # Paired row whose unreg row is absent fails closed.
    orphan = [_dev_row("reg", truth="design", item="orphan")]
    score.apply_deviation_guards(orphan, {"reg": "unreg"}, delta_inj_by_item={"orphan": 0.0})
    assert orphan[0]["guard"] == "fail" and orphan[0]["excess_out_max"] is None


# ---- AGY-FIX286: end-to-end score.py wiring (--unreg, apply_deviation_guards, byte-identical other classes) ----

def _cube_obj(drop_top: bool = False, add_bump: bool = False) -> str:
    verts = [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
    ]
    if add_bump:
        verts.extend([(0.5, 0.5, 1.05), (0.52, 0.5, 1.05), (0.5, 0.52, 1.05)])
    lines = [f"v {x} {y} {z}" for x, y, z in verts]
    faces = [
        (1, 3, 2), (1, 4, 3),  # -z
        (5, 6, 7), (5, 7, 8),  # +z
        (1, 2, 6), (1, 6, 5),  # -y
        (3, 4, 8), (3, 8, 7),  # +y
        (2, 3, 7), (2, 7, 6),  # +x
        (4, 1, 5), (4, 5, 8),  # -x
    ]
    for i, f in enumerate(faces):
        if drop_top and i in (2, 3):
            continue
        lines.append(f"f {f[0]} {f[1]} {f[2]}")
    if add_bump:
        lines.append("f 9 10 11")
    return "\n".join(lines) + "\n"


def _write_wiring_run(tmp_path: Path, name: str, *, include_unreg_by_arm: bool = True,
                      include_orphan: bool = False, include_input_and_pro: bool = True,
                      extra_gen_cal: bool = False) -> tuple[Path, Path]:
    data = tmp_path / f"{name}_data"
    data.mkdir(parents=True, exist_ok=True)
    c_ref = data / "ref.obj"
    c_bump = data / "bump.obj"
    c_del = data / "del.obj"
    c_ref.write_text(_cube_obj(), encoding="utf-8")
    c_bump.write_text(_cube_obj(add_bump=True), encoding="utf-8")
    c_del.write_text(_cube_obj(drop_top=True), encoding="utf-8")
    log_zero = data / "degrade_log.json"
    log_zero.write_text('{"max_displacement_bound": {"total_rel": 0.0}}\n', encoding="utf-8")

    run_dir = tmp_path / f"{name}_run"
    run_dir.mkdir(parents=True, exist_ok=True)

    def mk_entry(item: str, truth: str, arm: str, cand: Path, *,
                 design: Path | None = None, log: Path | None = None,
                 degrader_calibrated: bool | None = None, rc: int = 0,
                 status: str = "ok", budget: int = 100) -> dict:
        work_rel = ["outputs", item, arm, f"b{budget}"]
        (run_dir.joinpath(*work_rel)).mkdir(parents=True, exist_ok=True)
        return {
            "set": "wire_set",
            "item": item,
            "shape_id": item,
            "labels": "planar_hard",
            "provenance": "synthetic-generated-like" if truth == "design" else truth,
            "truth": truth,
            "budget": budget,
            "arm": arm,
            "module_version": f"{arm}@1",
            "rc": rc,
            "status": status,
            "reference": str(c_ref),
            "design": str(design) if design is not None else None,
            "candidate": str(cand),
            "log": str(log) if log is not None else None,
            "degrader_calibrated": degrader_calibrated,
            "wall_s": 0.01,
            "peak_kb": 1000,
            "work_rel": work_rel,
        }

    entries = [
        # Put reg BEFORE unreg so pairing must not depend on manifest entry order.
        mk_entry("d_same", "design", "reg", c_ref, design=c_ref, log=log_zero, degrader_calibrated=False),
        mk_entry("d_same", "design", "unreg", c_ref, design=c_ref, log=log_zero, degrader_calibrated=False),
        mk_entry("d_bump", "design", "reg", c_bump, design=c_ref, log=log_zero, degrader_calibrated=False),
        mk_entry("d_bump", "design", "unreg", c_ref, design=c_ref, log=log_zero, degrader_calibrated=False),
        mk_entry("d_del", "design", "reg", c_del, design=c_ref, log=log_zero, degrader_calibrated=False),
        mk_entry("d_del", "design", "unreg", c_ref, design=c_ref, log=log_zero, degrader_calibrated=False),
        mk_entry("g_uncal", "generated-no-truth", "reg", c_ref, degrader_calibrated=False),
        mk_entry("g_uncal", "generated-no-truth", "unreg", c_ref, degrader_calibrated=False),
        mk_entry("g_bump", "generated-no-truth", "reg", c_bump, degrader_calibrated=False),
        mk_entry("g_bump", "generated-no-truth", "unreg", c_ref, degrader_calibrated=False),
    ]
    if extra_gen_cal:
        entries.extend([
            mk_entry("g_cal", "generated-no-truth", "reg", c_ref, log=log_zero, degrader_calibrated=True),
            mk_entry("g_cal", "generated-no-truth", "unreg", c_ref, log=log_zero, degrader_calibrated=True),
        ])
    if include_orphan:
        entries.append(mk_entry("d_orphan", "design", "reg", c_ref, design=c_ref, log=log_zero, degrader_calibrated=False))
    if include_input_and_pro:
        entries.extend([
            mk_entry("i0", "input", "reg", c_ref, degrader_calibrated=None),
            mk_entry("i0", "input", "unreg", c_ref, degrader_calibrated=None),
            mk_entry("p0", "pro-lod", "reg", c_ref, degrader_calibrated=None),
            mk_entry("p0", "pro-lod", "unreg", c_ref, degrader_calibrated=None),
        ])

    doc: dict = {
        "schema": score.RUN_MANIFEST_SCHEMA,
        "set": "wire_set",
        "manifest": str(data / "manifest.json"),
        "data_dir": str(data),
        "arms": ["reg", "unreg"],
        "budgets": [100],
        "entries": entries,
    }
    if include_unreg_by_arm:
        doc["unreg_by_arm"] = {"reg": "unreg"}
    (run_dir / "run_manifest.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return run_dir, data


def test_score_py_wires_unreg_and_apply_deviation_guards_end_to_end(tmp_path):
    """Real score.py path (score.main + score_run_dir + score_entry + apply_deviation_guards + write_csv + win).

    Uses a recording bench-score shim so this test always runs even without a compiled CLI, verifying:
    - bench-score receives --unreg, --delta-inj, --degrader-calibrated, and --generated-no-truth as required;
    - apply_deviation_guards runs before write_csv (failing closed when an unreg row is absent);
    - design / generated-no-truth rows cannot win without passing the §5.4 guard;
    - input and pro-lod rows stay byte-identical (and never receive --unreg).
    """
    import json

    log_calls = tmp_path / "calls.jsonl"
    shim = tmp_path / "fake_fymesher"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"log_p = pathlib.Path({str(log_calls)!r})\n"
        "argv = sys.argv[1:]\n"
        "with log_p.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(argv) + '\\n')\n"
        "assert argv[0] == 'bench-score', argv\n"
        "cand = pathlib.Path(argv[2]).name\n"
        "has_design = '--design' in argv\n"
        "has_gnt = '--generated-no-truth' in argv\n"
        "truth = 'design' if has_design else ('generated-no-truth' if has_gnt else 'input')\n"
        "dev_out_max, dev_in_max = 0.0, 0.0\n"
        "if cand == 'bump.obj':\n"
        "    dev_out_max = 0.05\n"
        "elif cand == 'del.obj':\n"
        "    dev_in_max = 0.30\n"
        "metrics = {\n"
        "    'mean_vis': 0.008, 'haus_vis': 0.02, 'mean_all': 0.008, 'haus_all': 0.02,\n"
        "    'normal_dev_vis_deg': 0.5, 'normal_dev_vis_p95_deg': 2.0, 'back_facing_vis_share': 0.0,\n"
        "    'sil_iou_mean': 0.98, 'sil_iou_min': 0.97, 'sil_contour_px_mean': 1.0, 'sil_contour_px_max': 1.0,\n"
        "    'hidden_tri_share': 0.0, 'hidden_area_share': 0.0, 'sliver_area_share': 0.0, 'sliver_tri_share': 0.0,\n"
        "    'area_out': 6.0, 'area_ratio': 1.0, 'component_coverage': 1.0, 'manifold': True, 'watertight': True,\n"
        "    'pinch_vertices': 0, 'components_out': 1, 'boundary_edges': 0, 'bake_wrong_share': 0.0,\n"
        "    'dev_out_p99': 0.0, 'dev_out_max': dev_out_max, 'dev_in_p99': 0.0, 'dev_in_max': dev_in_max,\n"
        "}\n"
        "doc = {'schema': 'fymesher.bench_score/1', 'status': 'ok', 'truth': truth, 'tris_out': 12,\n"
        "       'metrics': metrics, 'truth_to_candidate': {'mean_vis': 0.008}}\n"
        "if '--unreg' in argv:\n"
        "    di = float(argv[argv.index('--delta-inj') + 1]) if '--delta-inj' in argv else None\n"
        "    cal = '--degrader-calibrated' in argv\n"
        "    g = (0.01 if (has_gnt and not cal) else (max(1.5 * di, 0.005) if di is not None else None))\n"
        "    ex_o, ex_i = dev_out_max - 0.0, dev_in_max - 0.0\n"
        "    if g is not None and (ex_o > g or ex_i > g):\n"
        "        guard = 'fail'\n"
        "    elif g is None or (has_gnt and not cal):\n"
        "        guard = 'uncalibrated'\n"
        "    else:\n"
        "        guard = 'pass'\n"
        "    doc['unreg'] = argv[argv.index('--unreg') + 1]\n"
        "    doc['unreg_status'] = 'ok'\n"
        "    doc['deviation_guard'] = {'excess_out_max': ex_o, 'excess_in_max': ex_i, 'g': g, 'guard': guard}\n"
        "print(json.dumps(doc))\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)

    # Run WITH pairing declared via --unreg-arm on CLI (manifest itself omits unreg_by_arm).
    run_paired, _ = _write_wiring_run(
        tmp_path, "paired", include_unreg_by_arm=False, include_orphan=True, extra_gen_cal=True
    )
    rc = score.main([
        "--run-dir", str(run_paired), "--bin", str(shim), "--samples", "1000", "--unreg-arm", "reg=unreg",
    ])
    assert rc == 0
    calls = [json.loads(ln) for ln in log_calls.read_text(encoding="utf-8").splitlines()]
    reg_design_calls = [c for c in calls if "--design" in c and "--unreg" in c]
    assert len(reg_design_calls) == 3  # d_same, d_bump, d_del all passed --unreg and --delta-inj
    assert all("--delta-inj" in c for c in reg_design_calls)
    gnt_unreg_calls = [c for c in calls if "--generated-no-truth" in c and "--unreg" in c]
    assert len(gnt_unreg_calls) == 3  # g_uncal, g_bump, g_cal
    cal_calls = [c for c in gnt_unreg_calls if "--degrader-calibrated" in c]
    assert len(cal_calls) == 1 and "--delta-inj" in cal_calls[0]
    # input / pro-lod calls never receive --unreg or --generated-no-truth
    non_guard_calls = [c for c in calls if "--design" not in c and "--generated-no-truth" not in c]
    assert len(non_guard_calls) == 4 and all("--unreg" not in c for c in non_guard_calls)

    _, rows = score.read_csv(run_paired / "scores.csv")
    by_key = {(r["item"], r["arm"]): r for r in rows}

    # d_same passes and wins against a weaker comparator; d_bump and d_del fail and cannot win even with switch off.
    comp_d = _base_comparator(set="wire_set", item="d_same", budget=100, tris_out=100, truth="design", guard="pass",
                              mean_vis=0.010, t2c_mean_vis=0.010, haus_vis=0.030, sil_iou_min=0.96,
                              sil_contour_px_max=2.0)
    assert by_key[("d_same", "reg")]["guard"] == "pass"
    assert float(by_key[("d_same", "reg")]["excess_out_max"]) == 0.0
    assert float(by_key[("d_same", "reg")]["excess_in_max"]) == 0.0
    assert score.win(by_key[("d_same", "reg")], comp_d) == (True, [])

    assert by_key[("d_bump", "reg")]["guard"] == "fail"
    assert float(by_key[("d_bump", "reg")]["excess_out_max"]) == pytest.approx(0.05)
    assert score.win(by_key[("d_bump", "reg")], dict(comp_d, item="d_bump"), require_deviation_guard=False)[0] is False

    assert by_key[("d_del", "reg")]["guard"] == "fail"
    assert float(by_key[("d_del", "reg")]["excess_in_max"]) == pytest.approx(0.30)
    assert score.win(by_key[("d_del", "reg")], dict(comp_d, item="d_del"), require_deviation_guard=False)[0] is False

    # generated-no-truth: uncalibrated stays uncalibrated (refused by win), bump fails, calibrated passes.
    assert by_key[("g_uncal", "reg")]["guard"] == "uncalibrated"
    comp_g = dict(comp_d, item="g_uncal", truth="generated-no-truth")
    assert score.win(by_key[("g_uncal", "reg")], comp_g)[0] is False
    assert by_key[("g_bump", "reg")]["guard"] == "fail"
    assert by_key[("g_cal", "reg")]["guard"] == "pass"
    assert score.win(by_key[("g_cal", "reg")], dict(comp_g, item="g_cal")) == (True, [])

    # Orphan paired design row (missing unreg row) fails closed via apply_deviation_guards before CSV write.
    assert by_key[("d_orphan", "reg")]["guard"] == "fail"
    assert by_key[("d_orphan", "reg")]["excess_out_max"] == ""
    assert score.win(by_key[("d_orphan", "reg")], dict(comp_d, item="d_orphan"), require_deviation_guard=False)[0] is False

    # Byte-identical input and pro-lod rows compared against an unpaired run.
    run_unpaired, _ = _write_wiring_run(
        tmp_path, "unpaired", include_unreg_by_arm=False, include_orphan=True, extra_gen_cal=True
    )
    assert score.main(["--run-dir", str(run_unpaired), "--bin", str(shim), "--samples", "1000"]) == 0
    paired_lines = [
        ln for ln in score.strip_timing_columns((run_paired / "scores.csv").read_text(encoding="utf-8")).splitlines()
        if ",input," in ln or ",pro-lod," in ln
    ]
    unpaired_lines = [
        ln for ln in score.strip_timing_columns((run_unpaired / "scores.csv").read_text(encoding="utf-8")).splitlines()
        if ",input," in ln or ",pro-lod," in ln
    ]
    assert len(paired_lines) == 4 and paired_lines == unpaired_lines
    assert by_key[("i0", "reg")]["guard"] == "" and by_key[("i0", "reg")]["excess_out_max"] == ""
    assert by_key[("p0", "reg")]["guard"] == "" and by_key[("p0", "reg")]["excess_out_max"] == ""

    # Unpaired design and generated-no-truth rows cannot win by default.
    _, u_rows = score.read_csv(run_unpaired / "scores.csv")
    u_by_key = {(r["item"], r["arm"]): r for r in u_rows}
    assert score.win(u_by_key[("d_same", "reg")], comp_d)[0] is False
    assert score.win(u_by_key[("g_uncal", "reg")], comp_g)[0] is False


def test_score_py_real_cli_deviation_guard_end_to_end(tmp_path):
    """End-to-end check against the real `fymesher bench-score` binary via score.score_run_dir."""
    import json
    import os
    from fymesher_mcp import tools

    explicit = os.environ.get("FYMESHER_BIN")
    if explicit and not Path(explicit).exists():
        pytest.fail(f"FYMESHER_BIN is set but does not exist: {explicit}")
    try:
        cli = tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI absent ({e}); searched: {tools._candidates()}")

    run_dir, _ = _write_wiring_run(tmp_path, "realcli", include_unreg_by_arm=True, include_orphan=True)
    csv_path, _ = score.score_run_dir(run_dir, fymesher_bin=cli, samples=5000, seed=1)
    _, rows = score.read_csv(csv_path)
    by_key = {(r["item"], r["arm"]): r for r in rows}

    # Verify score.json actually carries deviation_guard emitted by `fymesher bench-score --unreg`.
    for item, want_guard in [
        ("d_same", "pass"),
        ("d_bump", "fail"),
        ("d_del", "fail"),
        ("g_uncal", "uncalibrated"),
        ("g_bump", "fail"),
    ]:
        sdoc = json.loads((run_dir / "outputs" / item / "reg" / "b100" / "score.json").read_text(encoding="utf-8"))
        assert "deviation_guard" in sdoc and "unreg" in sdoc, item
        assert sdoc["deviation_guard"]["guard"] == want_guard, item
        assert by_key[(item, "reg")]["guard"] == want_guard, item

    assert float(by_key[("d_same", "reg")]["excess_out_max"]) == 0.0
    assert float(by_key[("d_same", "reg")]["excess_in_max"]) == 0.0
    assert float(by_key[("d_bump", "reg")]["excess_out_max"]) > 0.02
    assert float(by_key[("d_del", "reg")]["excess_in_max"]) > 0.25
    assert by_key[("d_orphan", "reg")]["guard"] == "fail"
    assert by_key[("d_orphan", "reg")]["excess_out_max"] == ""
    assert by_key[("i0", "reg")]["guard"] == "" and by_key[("i0", "reg")]["excess_out_max"] == ""
    assert by_key[("p0", "reg")]["guard"] == "" and by_key[("p0", "reg")]["excess_out_max"] == ""
    i_doc = json.loads((run_dir / "outputs" / "i0" / "reg" / "b100" / "score.json").read_text(encoding="utf-8"))
    assert "deviation_guard" not in i_doc and "unreg" not in i_doc


def test_score_py_guard_wiring_fail_closed_edge_cases(tmp_path):
    """Direct entry['unreg'], missing/omitted/bad deviation_guard, conflicting pairing, and truth_mismatch fail closed."""
    ref = tmp_path / "ref.obj"
    ref.write_text(_cube_obj(), encoding="utf-8")
    out_root = tmp_path / "root"
    out_root.mkdir()

    # Fake binary that ignores --unreg and omits deviation_guard.
    old_shim = tmp_path / "fake_no_dg"
    old_shim.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "truth = 'design' if '--design' in sys.argv else ('generated-no-truth' if '--generated-no-truth' in sys.argv else 'input')\n"
        "print(json.dumps({'status': 'ok', 'truth': truth, 'tris_out': 12, 'metrics': {'boundary_edges': 0, "
        "'dev_out_p99': 0.0, 'dev_out_max': 0.0, 'dev_in_p99': 0.0, 'dev_in_max': 0.0}, "
        "'truth_to_candidate': {'mean_vis': 0.01}}))\n",
        encoding="utf-8",
    )
    old_shim.chmod(0o755)

    base = {
        "set": "s", "item": "d0", "truth": "design", "budget": 100, "arm": "reg", "rc": 0, "status": "ok",
        "reference": str(ref), "design": str(ref), "candidate": str(ref), "degrader_calibrated": False,
        "work_rel": ("outputs", "d0", "reg", "b100"),
    }
    # Direct entry['unreg'] against binary omitting deviation_guard -> fails closed.
    r_no_dg = score.score_entry(dict(base, unreg=str(ref), delta_inj=0.0), fymesher_bin=str(old_shim), out_root=out_root, samples=100)
    assert r_no_dg["guard"] == "fail" and r_no_dg["excess_out_max"] is None
    # Missing entry['unreg'] file -> missing_unreg + guard='fail'.
    r_miss = score.score_entry(dict(base, unreg=str(tmp_path / "missing.obj")), fymesher_bin=str(old_shim), out_root=out_root, samples=100)
    assert r_miss["rc"] == 2 and r_miss["status"] == "missing_unreg" and r_miss["guard"] == "fail"
    # generated-no-truth combined with design -> truth_mismatch + guard='fail'.
    r_tm = score.score_entry(dict(base, truth="generated-no-truth", unreg=str(ref)), fymesher_bin=str(old_shim), out_root=out_root, samples=100)
    assert r_tm["rc"] == 2 and r_tm["status"] == "truth_mismatch" and r_tm["guard"] == "fail"
    # Invalid delta_inj -> score_error + guard='fail'.
    r_di = score.score_entry(dict(base, unreg=str(ref), delta_inj=-0.01), fymesher_bin=str(old_shim), out_root=out_root, samples=100)
    assert r_di["rc"] == 2 and r_di["status"] == "score_error" and r_di["guard"] == "fail"

    # score_run_dir preserves bench-score's guard='fail' even when metrics look clean, and rejects invalid --unreg-arm.
    rd = tmp_path / "run_conflict"
    (rd / "outputs/d0/reg/b100").mkdir(parents=True)
    (rd / "outputs/d0/unreg/b100").mkdir(parents=True)
    e_reg = dict(base, unreg_arm="other", work_rel=["outputs", "d0", "reg", "b100"])
    e_unr = dict(base, arm="unreg", work_rel=["outputs", "d0", "unreg", "b100"])
    (rd / "run_manifest.json").write_text(json.dumps({
        "schema": score.RUN_MANIFEST_SCHEMA, "set": "s", "arms": ["reg", "unreg"], "budgets": [100],
        "unreg_by_arm": {"reg": "unreg"}, "entries": [e_reg, e_unr],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting unreg_arm"):
        score.score_run_dir(rd, fymesher_bin=str(old_shim), samples=100)
    assert score.main(["--run-dir", str(rd), "--bin", str(old_shim), "--unreg-arm", "badspec"]) == 2

    # Paired run where bench-score omits deviation_guard -> guard stays 'fail' (not overwritten to uncalibrated/pass).
    rd2 = tmp_path / "run_keep_fail"
    (rd2 / "outputs/d0/reg/b100").mkdir(parents=True)
    (rd2 / "outputs/d0/unreg/b100").mkdir(parents=True)
    e_reg2 = dict(base, delta_inj=0.0, work_rel=["outputs", "d0", "reg", "b100"])
    (rd2 / "run_manifest.json").write_text(json.dumps({
        "schema": score.RUN_MANIFEST_SCHEMA, "set": "s", "arms": ["reg", "unreg"], "budgets": [100],
        "unreg_by_arm": {"reg": "unreg"}, "entries": [e_reg2, e_unr],
    }), encoding="utf-8")
    _, rows2 = score.score_run_dir(rd2, fymesher_bin=str(old_shim), samples=100)
    assert rows2[0]["guard"] == "fail"

    # Direct entry['unreg'] in score_run_dir with valid unreg_status='ok' preserves pass from bench-score.
    ok_shim = tmp_path / "fake_ok_dg"
    ok_shim.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "doc = {'status': 'ok', 'truth': 'design', 'tris_out': 12, 'metrics': {'boundary_edges': 0, "
        "'dev_out_p99': 0.0, 'dev_out_max': 0.0, 'dev_in_p99': 0.0, 'dev_in_max': 0.0}, "
        "'truth_to_candidate': {'mean_vis': 0.01}}\n"
        "if '--unreg' in sys.argv:\n"
        "    doc['unreg_status'] = 'ok'\n"
        "    doc['deviation_guard'] = {'excess_out_max': 0.0, 'excess_in_max': 0.0, 'guard': 'pass'}\n"
        "print(json.dumps(doc))\n",
        encoding="utf-8",
    )
    ok_shim.chmod(0o755)
    rd3 = tmp_path / "run_explicit_unreg"
    (rd3 / "outputs/d0/reg/b100").mkdir(parents=True)
    e_exp = dict(base, unreg=str(ref), delta_inj=0.0, work_rel=["outputs", "d0", "reg", "b100"])
    (rd3 / "run_manifest.json").write_text(json.dumps({
        "schema": score.RUN_MANIFEST_SCHEMA, "set": "s", "arms": ["reg"], "budgets": [100], "entries": [e_exp],
    }), encoding="utf-8")
    _, rows3 = score.score_run_dir(rd3, fymesher_bin=str(ok_shim), samples=100)
    assert rows3[0]["guard"] == "pass" and rows3[0]["excess_out_max"] == 0.0 and rows3[0]["excess_in_max"] == 0.0

    # Over-budget explicit entry['unreg'] row fails closed even if bench-score returned pass.
    e_exp_over = dict(e_exp, budget=10)
    (rd3 / "run_manifest.json").write_text(json.dumps({
        "schema": score.RUN_MANIFEST_SCHEMA, "set": "s", "arms": ["reg"], "budgets": [10], "entries": [e_exp_over],
    }), encoding="utf-8")
    _, rows3_over = score.score_run_dir(rd3, fymesher_bin=str(ok_shim), samples=100)
    assert rows3_over[0]["guard"] == "fail" and rows3_over[0]["excess_out_max"] is None

    # Duplicate unreg rows fail closed.
    rd4 = tmp_path / "run_dup_unreg"
    (rd4 / "outputs/d0/reg/b100").mkdir(parents=True)
    (rd4 / "outputs/d0/unreg/b100").mkdir(parents=True)
    e_unr_b = dict(e_unr, work_rel=["outputs", "d0", "unreg_b", "b100"])
    (rd4 / "outputs/d0/unreg_b/b100").mkdir(parents=True)
    (rd4 / "run_manifest.json").write_text(json.dumps({
        "schema": score.RUN_MANIFEST_SCHEMA, "set": "s", "arms": ["reg", "unreg"], "budgets": [100],
        "unreg_by_arm": {"reg": "unreg"}, "entries": [e_reg2, e_unr, e_unr_b],
    }), encoding="utf-8")
    _, rows4 = score.score_run_dir(rd4, fymesher_bin=str(ok_shim), samples=100)
    assert rows4[0]["guard"] == "fail" and rows4[0]["excess_out_max"] is None




# ---- FYM-INT296: run.py pairs design / generated-no-truth rows with the unregularised arm + the L14 delta ----

_CAL_SCHEMA = "fymesher.degrader_calibration/1"

# Records every argv. Arms write a marker into their output mesh: the input's marker for the regularised arm
# (`builtin:decimate-vis` or any unknown builtin), "ok" for the unregularised one. bench-score reads the markers.
_PAIR_FAKE = r'''
import json, pathlib, sys
argv = sys.argv[1:]
with pathlib.Path(LOG).open('a', encoding='utf-8') as fh:
    fh.write(json.dumps(argv) + '\n')
if argv[0] == '--version':
    print('fake 0'); sys.exit(0)
if argv[0] == 'decimate':
    pathlib.Path(argv[argv.index('-o') + 1]).write_text('ok'); sys.exit(0)
if argv[0] == 'run':
    out = pathlib.Path(argv[argv.index('-o') + 1])
    mark = 'ok' if argv[1] == 'builtin:decimate' else pathlib.Path(argv[2]).read_text().strip()
    (out / 'out.glb').write_text(mark)
    (out / 'run.json').write_text(json.dumps({'saved': ['out.glb']}))
    sys.exit(0)
assert argv[0] == 'bench-score', argv
mark = pathlib.Path(argv[2]).read_text().strip()
gnt = '--generated-no-truth' in argv
truth = 'design' if '--design' in argv else ('generated-no-truth' if gnt else 'input')
dev = {'ok': 0.0, 'bump': 0.05, 'nan': float('nan')}[mark]
metrics = {'mean_vis': 0.008, 'haus_vis': 0.02, 'normal_dev_vis_deg': 0.5, 'normal_dev_vis_p95_deg': 2.0,
           'back_facing_vis_share': 0.0, 'sil_iou_min': 0.97, 'sil_contour_px_max': 1.0, 'hidden_tri_share': 0.0,
           'hidden_area_share': 0.0, 'sliver_area_share': 0.0, 'sliver_tri_share': 0.0, 'area_ratio': 1.0,
           'component_coverage': 1.0, 'manifold': True, 'watertight': True, 'pinch_vertices': 0,
           'components_out': 1, 'boundary_edges': 0, 'bake_wrong_share': 0.0,
           'dev_out_p99': 0.0, 'dev_out_max': dev, 'dev_in_p99': 0.0, 'dev_in_max': 0.0}
doc = {'status': 'ok', 'truth': truth, 'tris_out': 12, 'metrics': metrics, 'truth_to_candidate': {'mean_vis': 0.008}}
if '--unreg' in argv:
    di = float(argv[argv.index('--delta-inj') + 1]) if '--delta-inj' in argv else None
    cal = '--degrader-calibrated' in argv
    g = 0.01 if (gnt and not cal) else (None if di is None else max(1.5 * di, 0.005))
    if not dev == dev or (g is not None and dev > g):
        guard = 'fail'
    elif g is None or (gnt and not cal):
        guard = 'uncalibrated'
    else:
        guard = 'pass'
    doc['unreg_status'] = 'ok'
    doc['deviation_guard'] = {'excess_out_max': dev if dev == dev else None, 'excess_in_max': 0.0, 'guard': guard}
print(json.dumps(doc))
'''


def _pair_run(tmp_path: Path, items, *, calibration=0.002, arms=("builtin:decimate-vis",), name="p"):
    """Drive run.run_benchmark with the fake binary. `items` = [(id, truth, marker, log_total_rel | None)].
    `calibration`: a P95 value, a raw file body (str), or None for a missing file."""
    import run as run_mod

    data = tmp_path / f"{name}_data"
    data.mkdir()
    man = []
    for iid, truth, marker, log_rel in items:
        (data / f"{iid}.glb").write_text(marker)
        it = {"id": iid, "truth": truth, "mesh": f"{iid}.glb", "degrader_calibrated": True, "delta_inj": 10.0}
        if truth == "design":
            (data / f"{iid}_clean.glb").write_text("ok")
            it["design_mesh"] = f"{iid}_clean.glb"
        if log_rel is not None:
            (data / f"{iid}.log.json").write_text(json.dumps({"max_displacement_bound": {"total_rel": log_rel}}))
            it["log"] = f"{iid}.log.json"
        man.append(it)
    (data / "manifest.json").write_text(json.dumps({"set": "pairset", "items": man}))
    cal = tmp_path / f"{name}_cal.json"
    if isinstance(calibration, str):
        cal.write_text(calibration)
    elif calibration is not None:
        cal.write_text(json.dumps({"schema": _CAL_SCHEMA, "jitter_p95_rel_d": calibration}))
    log = tmp_path / f"{name}_calls.jsonl"
    shim = tmp_path / f"{name}_fake"
    shim.write_text(f"#!{sys.executable}\nLOG = {str(log)!r}\n" + _PAIR_FAKE)
    shim.chmod(0o755)
    _, _, rows = run_mod.run_benchmark(
        data / "manifest.json", tmp_path / f"{name}_out", arms=list(arms), budgets=[100],
        fymesher_bin=str(shim), samples=100, calibration_path=cal,
    )
    calls = [json.loads(ln) for ln in log.read_text().splitlines()]
    return {(r["item"], r["arm"]): r for r in rows}, [c for c in calls if c[0] == "bench-score"]


def _flag(call, name):
    return float(call[call.index(name) + 1]) if name in call else None


def _wins(rows, item, arm="builtin:decimate-vis"):
    row = rows[(item, arm)]
    comp = _base_comparator(set="pairset", item=item, budget=100, tris_out=100, truth=row["truth"], guard="pass",
                            mean_vis=0.010, t2c_mean_vis=0.010, haus_vis=0.030, sil_iou_min=0.96)
    return score.win(row, comp)[0]


def test_run_py_pairs_guard_rows_with_unreg_and_calibrated_delta(tmp_path):
    items = [("d", "design", "ok", 0.5), ("dlow", "design", "ok", 0.001), ("g", "generated-no-truth", "ok", None),
             ("i", "input", "ok", None), ("p", "pro-lod", "ok", None)]
    rows, calls = _pair_run(tmp_path, items)
    paired = {Path(c[1]).stem + "/" + Path(c[2]).parts[-4]: c for c in calls if "--unreg" in c}
    # one call per (guard item, arm), the reference arm included; input / pro-lod never paired
    assert sorted(paired) == sorted(f"{i}/{a}" for i in ("d", "dlow", "g")
                                    for a in ("builtin_decimate-vis", "builtin_decimate"))
    for key, c in paired.items():
        assert "builtin_decimate/" in c[c.index("--unreg") + 1]
    assert _flag(paired["d/builtin_decimate-vis"], "--delta-inj") == 0.002  # calibration, not the item's 10.0
    assert _flag(paired["dlow/builtin_decimate-vis"], "--delta-inj") == 0.001  # the degrader log only tightens
    assert _flag(paired["g/builtin_decimate-vis"], "--delta-inj") == 0.002
    assert "--degrader-calibrated" in paired["g/builtin_decimate-vis"]
    for item in ("d", "g"):
        assert rows[(item, "builtin:decimate-vis")]["guard"] == "pass"
        assert _wins(rows, item)
    for item in ("i", "p"):
        assert (item, "builtin:decimate") not in rows  # no reference arm is run for them
        assert rows[(item, "builtin:decimate-vis")]["guard"] in ("", None)


@pytest.mark.parametrize("calibration", [
    None, "not json", "[]", '{"jitter_p95_rel_d": 0.002}', '{"schema": "fymesher.degrader_calibration/1"}',
    -0.1, float("nan"), float("inf"), True, "0.002",
], ids=["missing", "garbage", "list", "no-schema", "no-delta", "negative", "nan", "inf", "bool", "bare-number"])
def test_run_py_without_usable_calibration_fails_closed(tmp_path, calibration):
    """No usable L14 delta: no --delta-inj / --degrader-calibrated (the manifest's own claims are not trusted)."""
    items = [("d", "design", "ok", 0.001), ("g", "generated-no-truth", "ok", None)]
    rows, calls = _pair_run(tmp_path, items, calibration=calibration)
    assert calls and not any("--delta-inj" in c or "--degrader-calibrated" in c for c in calls)
    for item in ("d", "g"):
        assert rows[(item, "builtin:decimate-vis")]["guard"] == "uncalibrated"
        assert not _wins(rows, item)


def test_run_py_unreadable_degrader_log_gives_no_delta(tmp_path):
    rows, calls = _pair_run(tmp_path, [("d", "design", "ok", "broken")])
    assert not any("--delta-inj" in c for c in calls)
    assert rows[("d", "builtin:decimate-vis")]["guard"] == "uncalibrated"


def test_run_py_dishonest_rows_are_still_refused(tmp_path):
    items = [("dbump", "design", "bump", 0.001), ("gbump", "generated-no-truth", "bump", None),
             ("dnan", "design", "nan", 0.001)]
    rows, _ = _pair_run(tmp_path, items, arms=("builtin:decimate-vis", "builtin:unlisted"))
    for item in ("dbump", "gbump", "dnan"):
        assert rows[(item, "builtin:decimate-vis")]["guard"] == "fail"
        assert not _wins(rows, item)
        # an arm with no registered unregularised counterpart is never paired, so it never passes
        assert rows[(item, "builtin:unlisted")]["guard"] != "pass"
        assert not _wins(rows, item, "builtin:unlisted")


def test_run_py_default_calibration_path_is_the_l14_file(tmp_path):
    import run as run_mod

    assert run_mod.CALIBRATION_PATH == BENCH_DIR / "gen" / "degrader_calibration.json"
