"""Class-level verdict, ROUTER_v02 §5.5 rules 1-4 and 8 (`score.class_verdict`), with synthetic rows."""
from __future__ import annotations

import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import class_verdict  # noqa: E402
import score  # noqa: E402
from test_win_rule import _base_comparator  # noqa: E402

ARM = "builtin:cand"


def _rows(n: int = 40, *, ratio=lambda i: 0.80, cover=lambda i: 0.9, pred=None, budgets=(500,)) -> list[dict]:
    """`n` distinct shapes: the candidate's mean_vis is `ratio(i)` x the one baseline; haus_vis rises with i."""
    out = []
    for i in range(n):
        for b in budgets:
            haus = 0.010 + 0.0001 * i
            common = {"item": f"item_{i}", "shape_id": f"shape_{i}", "labels": "organic", "budget": b, "tris_out": b}
            out.append(_base_comparator(**common, arm="qem", haus_vis=haus))
            out.append(_base_comparator(
                **common, arm=ARM, haus_vis=haus, mean_vis=0.0100 * ratio(i),
                claimed_vis_area_share=cover(i), pred_err=pred(i) if pred else haus * 2,
            ))
    return out


def _verdict(rows, **kw):
    return score.class_verdict(rows, arm=ARM, comparators=("qem",), **kw)


def test_39_shapes_give_no_verdict_even_when_every_one_wins():
    v = _verdict(_rows(39))
    assert v["verdict"] == "insufficient evidence"
    assert (v["shapes"], v["short_by"], v["wins"]) == (39, 1, 39)


def test_more_cells_do_not_replace_distinct_shapes():
    v = _verdict(_rows(20, budgets=(100, 500)))
    assert (v["cells"], v["shapes"], v["verdict"]) == (40, 20, "insufficient evidence")


def test_40_clear_wins_pass_with_the_numbers():
    v = _verdict(_rows(40))
    assert v["verdict"] == "pass", v["reasons"]
    assert (v["cells"], v["shapes"], v["wins"], v["ties"], v["short_by"]) == (40, 40, 40, 0, 0)
    assert v["win_share"] == 1.0 and v["sign_p"] == 0.5**40
    assert v["coverage_median"] == 0.9 and v["coverage_share"] == 1.0
    assert v["ci"][0] <= v["ci"][1] < 0.0
    assert v["spearman"] > 0.999


def test_high_win_share_whose_sign_test_fails_is_not_a_win():
    # 29 of 40 win (72.5 %), 11 lose: with the p threshold tightened the share still passes, the test does not.
    rows = _rows(40, ratio=lambda i: 0.80 if i < 29 else 1.20)
    assert _verdict(rows)["verdict"] == "pass"
    v = _verdict(rows, alpha=0.001)
    assert v["verdict"] == "fail" and v["win_share"] >= 0.70
    assert [r for r in v["reasons"] if "sign test" in r] and len(v["reasons"]) == 1


def test_win_share_below_70_percent_fails_and_ties_stay_in_the_denominator():
    v = _verdict(_rows(40, ratio=lambda i: 0.80 if i < 27 else 1.0))
    assert (v["wins"], v["ties"], v["win_share"], v["verdict"]) == (27, 13, 27 / 40, "fail")
    assert any("win share" in r for r in v["reasons"])


def test_prediction_check_refuses_an_over_promising_estimate():
    v = _verdict(_rows(40, pred=lambda i: 1.0 - 0.01 * i))
    assert v["verdict"] == "fail" and v["spearman"] < -0.999
    assert any("prediction" in r for r in v["reasons"])


def test_prediction_check_refuses_missing_and_constant_estimates():
    for pred in (lambda i: None if i == 0 else float(i), lambda i: 1.0):
        v = _verdict(_rows(40, pred=pred))
        assert v["verdict"] == "fail" and v["spearman"] is None


def test_enough_shapes_but_poor_coverage_does_not_pass():
    for cover in (lambda i: 0.4, lambda i: 0.9 if i < 31 else 0.1, lambda i: None):
        v = _verdict(_rows(40, cover=cover))
        assert v["verdict"] == "fail", v
        assert any("coverage" in r for r in v["reasons"])


def test_a_dropped_or_failed_candidate_cell_is_a_loss_not_a_skip():
    rows = [r for r in _rows(40) if not (r["arm"] == ARM and int(r["item"].split("_")[1]) < 13)]
    v = _verdict(rows)
    assert (v["shapes"], v["wins"], v["verdict"]) == (40, 27, "fail")
    assert v["unscored_cells"] == 13


def test_without_arm_is_part_of_the_denominator_and_required_in_every_cell():
    rows = _rows(40)
    rm = [dict(r, arm="builtin:base", mean_vis=0.0080) for r in rows if r["arm"] == "qem"]
    v = _verdict(rows + rm, without="builtin:base")
    assert (v["ties"], v["wins"], v["verdict"]) == (40, 0, "fail")
    assert _verdict(rows, without="builtin:base")["unscored_cells"] == 40


def test_unevaluated_deviation_guard_scores_nothing():
    rows = [dict(r, truth="generated-no-truth") for r in _rows(40)]
    v = _verdict(rows)
    assert (v["wins"], v["unscored_cells"], v["verdict"]) == (0, 40, "fail")


def test_entry_point_reads_a_results_csv(tmp_path, capsys):
    out = tmp_path / "scores.csv"
    score.write_csv(out, _rows(40), provenance=[("set", "synthetic_v3")])
    rc = class_verdict.main([str(out), "--arm", ARM, "--comparators", "qem"])
    line = capsys.readouterr().out.strip().splitlines()
    assert rc == 0 and len(line) == 1
    assert line[0].startswith("class organic:") and "PASS" in line[0] and "shapes=40" in line[0]


def test_summary_lines_one_per_class_and_candidate_arm():
    rows = _rows(3)
    for r in rows:
        r["labels"] = "organic;thin-shell"
    lines = score.class_summary_lines(rows, arms=["qem", ARM])
    assert [ln.split(":")[0] for ln in lines] == ["class organic", "class thin-shell"]
    assert all("INSUFFICIENT EVIDENCE" in ln and "37 short" in ln for ln in lines)
    assert score.class_summary_lines(rows, arms=["qem"]) == []


def test_a_better_baseline_lacking_guard_columns_still_counts():
    # vclust is twice as good as the candidate but has no hidden_tri_share (stored router cells do not): not skippable.
    rows = _rows(40)
    better = [dict(r, arm="vclust", mean_vis=0.0040, hidden_tri_share=None) for r in rows if r["arm"] == "qem"]
    v = score.class_verdict(rows + better, arm=ARM, comparators=("qem", "vclust"))
    assert (v["wins"], v["unscored_cells"], v["verdict"]) == (0, 0, "fail")


def test_one_failed_variant_loses_the_shape_even_when_the_median_would_win():
    rows = _rows(40, budgets=(100, 500, 2000))
    for r in rows:
        if r["arm"] == ARM and r["budget"] == 100:
            r["status"] = "arm_error"
    v = _verdict(rows)
    assert (v["unscored_cells"], v["wins"], v["verdict"]) == (40, 0, "fail")


def test_an_exact_comparator_is_not_dropped_in_favour_of_a_worse_one():
    # vclust reconstructs exactly (mean_vis 0): no ratio beats it, and qem must not stand in as the best baseline.
    rows = _rows(40)
    exact = [dict(r, arm="vclust", mean_vis=0.0) for r in rows if r["arm"] == "qem"]
    v = score.class_verdict(rows + exact, arm=ARM, comparators=("qem", "vclust"))
    assert (v["wins"], v["unscored_cells"], v["verdict"]) == (0, 40, "fail")


def test_a_zero_mean_vis_candidate_is_unscored_not_a_crash():
    rows = _rows(40, ratio=lambda i: 0.0)
    v = _verdict(rows)
    assert (v["wins"], v["unscored_cells"], v["verdict"]) == (0, 40, "fail")
