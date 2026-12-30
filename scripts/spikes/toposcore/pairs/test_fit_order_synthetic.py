"""FYM-TQ5v: synthetic-labeller tests for `fit_order.py` (Design C ranker). Fits nothing; checks the counter.

Each test builds a synthetic labeller with a KNOWN relationship to the rules and asserts the ranker recovers it:

  follows rule X            -> X ranked first, 100 % agreement, 0 % flip
  follows rule X, 20 % noise -> X ranked first, rate near 0.8, X significantly above chance
  random                    -> no rule significant (Wilson CI covers 0.5), none at 100 %
  always-left               -> no rule significant; the side bias itself is NOT a rule

Flip rate is checked against a hand-counted table; the Wilson interval against scipy's binomtest and against
exact enumeration of the binomial. The mutant block at the bottom proves the tests can fail.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import stats

from toposcore.pairs.fit_order import WILSON_Z_95, evaluate_labels, format_report, wilson_interval
from toposcore.pairs.rules_registry import RULES, RULE_BY_NAME, rule_pick

ALL_RULES = [r.name for r in RULES]


# ----------------------------------------------------------------------------- synthetic scores
def synthetic_scores(n_primary: int = 100, n_repeats: int = 20, seed: int = 20261212) -> dict:
    """Pair scores where every rule is INDEPENDENT across pairs and across rules.

    Each rule value is uniform on [0, 1] and the two sides are independent draws, so a rule differs on ~99 %
    of pairs and agrees with every other rule at the 50 % chance level. `B_subd_pinch_count` has
    diff_eps = 1.0, which no two values in [0, 1] can exceed, so that rule is drawn as integers 0..40
    instead (otherwise it is a tie on every pair and its agreement rate is undefined).
    """
    rng = np.random.default_rng(seed)
    pairs = []
    for i in range(n_primary):
        pid = f"S{i + 1:03d}"
        sA, sB = {}, {}
        for r in RULES:
            if r.name == "B_subd_pinch_count":
                sA[r.name] = float(rng.integers(0, 41))
                sB[r.name] = float(rng.integers(0, 41))
                continue
            sA[r.name] = round(float(rng.uniform(0.0, 1.0)), 6)
            sB[r.name] = round(float(rng.uniform(0.0, 1.0)), 6)
        pairs.append({"pair_id": pid, "is_repeat": False, "mirror_of": None, "scores_A": sA, "scores_B": sB})
    for k in range(n_repeats):
        orig = pairs[k]
        pairs.append(
            {
                "pair_id": f"S{n_primary + k + 1:03d}",
                "is_repeat": True,
                "mirror_of": orig["pair_id"],
                # a repeat is the SAME two meshes shown with left and right swapped
                "scores_A": dict(orig["scores_B"]),
                "scores_B": dict(orig["scores_A"]),
            }
        )
    return {"schema": "fymesher.topo_pair_scores/1", "dataset": "synthetic", "pairs": pairs}


def labeller(scores: dict, *, rule: str | None, noise: float = 0.0, seed: int = 0, tie_rate: float = 0.0) -> list[dict]:
    """Labels for every pair in `scores`, made by a synthetic labeller.

    rule=None  -> random A/B
    otherwise  -> the side `rule` prefers; with probability `noise` the OTHER side (never a tie, so that the
                  flip-rate denominator is exactly the number of comparable repeats)
    tie_rate   -> probability of answering '=' regardless

    On a repeat pair the labeller sees the swapped picture, so choosing the SAME MESH means the opposite letter.
    """
    rng = np.random.default_rng(seed)
    out = []
    for p in scores["pairs"]:
        if rng.uniform() < tie_rate:
            out.append({"pair_id": p["pair_id"], "choice": "="})
            continue
        if rule is None:
            ch = "A" if rng.uniform() < 0.5 else "B"
        else:
            pick = rule_pick(rule, p["scores_A"][rule], p["scores_B"][rule])
            if pick == "tie":
                out.append({"pair_id": p["pair_id"], "choice": "="})
                continue
            flip = rng.uniform() < noise
            ch = pick if not flip else ("B" if pick == "A" else "A")
        out.append({"pair_id": p["pair_id"], "choice": ch})
    return out


# The DIRECTION of every rule as the design documents state it, written out here INDEPENDENTLY of
# rules_registry.py. A labeller built from this table does not move when the registry is mutated, so a
# flipped direction in the registry makes the ranker disagree with the labeller (the mutant goes red).
# A1 rule cards (FYM-TQ4) and A2 / B (FYM-TQ5): all "lower is better" except the two A2 coverage rules.
DESIGN_DIRECTION: dict[str, str] = {
    "R1_irregular_share": "lower",
    "R2_high_valence_doublet": "lower",
    "R3_nonquad_share": "lower",
    "R4_ngon_share": "lower",
    "R5_quad_squareness": "lower",
    "R6_quad_nonplanarity": "lower",
    "R7_poles_on_curvature": "lower",
    "R8_open_loop_share": "lower",
    "R9_doublet_share": "lower",
    "A2_ring_loop_coverage": "higher",
    "A2_feature_edge_flow": "higher",
    "A2_pole_high_curvature": "lower",
    "B_subd_mean_dev": "lower",
    "B_subd_p95_dev": "lower",
    "B_subd_pinch_count": "lower",
    "B_subd_pinch_share": "lower",
}


def design_labeller(scores: dict, rule: str, *, noise: float = 0.0, seed: int = 0, eps: float | None = None) -> list[dict]:
    """A labeller that follows `rule` as the DESIGN states it, without calling the registry's rule_pick."""
    direction = DESIGN_DIRECTION[rule]
    e = RULE_BY_NAME[rule].diff_eps if eps is None else eps
    rng = np.random.default_rng(seed)
    out = []
    for p in scores["pairs"]:
        a, b = p["scores_A"][rule], p["scores_B"][rule]
        if abs(a - b) < e:
            out.append({"pair_id": p["pair_id"], "choice": "="})
            continue
        a_better = (a < b) if direction == "lower" else (a > b)
        ch = "A" if a_better else "B"
        if rng.uniform() < noise:
            ch = "B" if ch == "A" else "A"
        out.append({"pair_id": p["pair_id"], "choice": ch})
    return out


def test_registry_directions_match_the_design():
    """The registry must encode the directions the design documents state (a silent flip here inverts a rule)."""
    assert {r.name: r.direction for r in RULES} == DESIGN_DIRECTION


def run(scores: dict, labels: list[dict], **kw) -> dict:
    return evaluate_labels({"schema": "fymesher.topo_pair_labels/1", "labels": labels}, scores, **kw)


def row(res: dict, rule: str) -> dict:
    return next(r for r in res["rules"] if r["rule"] == rule)


# ----------------------------------------------------------------------------- 1. follows rule X
@pytest.mark.parametrize("target", ALL_RULES)
def test_labeller_following_rule_x_ranks_x_first(target):
    scores = synthetic_scores(n_primary=100, n_repeats=20, seed=11)
    res = run(scores, labeller(scores, rule=target))
    top = res["rules"][0]
    assert top["rule"] == target and top["rank"] == 1
    assert top["agree_rate"] == 1.0 and top["disagree"] == 0 and top["orderable"] is True
    # every other rule is at chance and ranks far below the target
    others = [r for r in res["rules"] if r["rule"] != target]
    assert all(0.2 < r["agree_rate"] < 0.8 for r in others), [(r["rule"], r["agree_rate"]) for r in others]
    assert all(top["wilson_ci_95"][0] > r["agree_rate"] for r in others)
    assert others == sorted(others, key=lambda r: r["rank"])
    # at most a couple of the 15 chance rules may cross 'significant' (a 95 % interval errs 5 % of the time)
    assert sum(1 for r in others if not (r["wilson_ci_95"][0] <= 0.5 <= r["wilson_ci_95"][1])) <= 2
    fr = res["flip_rate"]
    assert fr["flipped"] == 0 and fr["rate"] == 0.0
    # every repeat is accounted for exactly once; a rule tie on a repeat is 'one_tie', never a flip
    assert fr["consistent"] + fr["one_tie"] + fr["both_tie"] + fr["unlabelled"] == 20 == fr["repeat_pairs_total"]
    assert fr["consistent"] == fr["comparable_non_tie"] >= 12
    # a 0-flip labeller: lower bound 0, upper bound = Wilson(0, comparable) (evaluate_labels rounds to 5 dp)
    assert fr["wilson_ci_95"][0] == 0.0
    assert fr["wilson_ci_95"][1] == pytest.approx(round(wilson_interval(0, fr["comparable_non_tie"])[1], 5))


# --- the same claim, but with a labeller that does NOT share code with the ranker: the DIRECTION is pinned.
# (The `labeller()` above derives its answers from the registry's rule_pick, so it cannot see a flipped direction.)
@pytest.mark.parametrize("target", ALL_RULES)
def test_design_labeller_following_x_ranks_x_first(target):
    scores = synthetic_scores(n_primary=100, n_repeats=20, seed=11)
    res = run(scores, design_labeller(scores, target))
    top = res["rules"][0]
    assert top["rule"] == target and top["rank"] == 1
    assert top["agree_rate"] == 1.0 and top["disagree"] == 0
    assert res["flip_rate"]["flipped"] == 0


@pytest.mark.parametrize("target", ALL_RULES)
def test_labeller_preferring_the_opposite_of_x_gives_zero_agreement(target):
    """A labeller who likes what rule X calls WORSE must agree 0 %: the ranker's direction is pinned, not free.

    If a rule's direction were flipped in the registry, this labeller would score 100 % -> red.
    """
    scores = synthetic_scores(n_primary=100, n_repeats=20, seed=13)
    flipped = design_labeller(scores, target, noise=1.0, seed=1)     # noise=1.0 -> always the other side
    res = run(scores, flipped)
    r = row(res, target)
    # A2_ring_loop_coverage has the largest diff_eps (0.05) and ties on ~12 % of uniform pairs, hence >= 85
    assert r["agree"] == 0 and r["disagree"] == r["n_decided"] >= 85
    assert r["agree_rate"] == 0.0 and r["orderable"] is True
    # ...and the rule sinks to the bottom of the ranking
    assert res["rules"][-1]["rule"] == target
    assert r["wilson_ci_95"] == [0.0, pytest.approx(round(wilson_interval(0, r["n_decided"])[1], 5))]
    # a labeller that always contradicts itself across the mirror still flips 0 % (it is consistent, just opposite)
    assert res["flip_rate"]["flipped"] == 0


def test_higher_is_better_rules_are_not_mistaken_for_lower_is_better():
    """Explicit check on the two 'higher' rules with hand-made numbers (no helper in between)."""
    scores = {"dataset": "hand", "pairs": [
        {"pair_id": "H1", "is_repeat": False, "mirror_of": None,
         "scores_A": {"A2_ring_loop_coverage": 0.9, "A2_feature_edge_flow": 0.9, "R1_irregular_share": 0.1},
         "scores_B": {"A2_ring_loop_coverage": 0.1, "A2_feature_edge_flow": 0.1, "R1_irregular_share": 0.9}},
    ]}
    # A has the better ring coverage AND the better feature flow AND fewer irregular vertices: A wins on all three
    res = run(scores, [{"pair_id": "H1", "choice": "A"}])
    for name in ("A2_ring_loop_coverage", "A2_feature_edge_flow", "R1_irregular_share"):
        assert row(res, name)["agree"] == 1, name
    res = run(scores, [{"pair_id": "H1", "choice": "B"}])
    for name in ("A2_ring_loop_coverage", "A2_feature_edge_flow", "R1_irregular_share"):
        assert row(res, name)["agree"] == 0, name


# ----------------------------------------------------------------------------- 2. 20 % noise
@pytest.mark.parametrize("target", ["R1_irregular_share", "A2_feature_edge_flow", "B_subd_pinch_share"])
def test_labeller_following_x_with_20pct_noise(target):
    scores = synthetic_scores(n_primary=100, n_repeats=20, seed=5)
    res = run(scores, labeller(scores, rule=target, noise=0.2, seed=3))
    top = res["rules"][0]
    assert top["rule"] == target, (top["rule"], top["agree_rate"])
    assert 0.65 <= top["agree_rate"] <= 0.95, top["agree_rate"]
    # significantly above chance, and the interval contains the true 0.8
    lo, hi = top["wilson_ci_95"]
    assert lo > 0.5, (lo, hi)
    assert lo <= 0.8 <= hi, (lo, hi)
    # a noisy labeller flips on ~20 % of comparable repeats; Wilson interval must contain 0.2
    fr = res["flip_rate"]
    assert fr["comparable_non_tie"] >= 12
    assert fr["wilson_ci_95"][0] <= 0.2 <= fr["wilson_ci_95"][1], fr
    # the runner-up (a chance rule) must be clearly worse
    assert res["rules"][1]["agree_rate"] < top["agree_rate"] - 0.15, (top["agree_rate"], res["rules"][1]["agree_rate"])


def test_noise_rate_is_monotone_in_noise():
    """More noise -> lower agreement, measured over many seeds (the counter is not accidentally insensitive)."""
    target = "R5_quad_squareness"
    scores = synthetic_scores(n_primary=400, n_repeats=0, seed=21)
    rates = []
    for noise in (0.0, 0.2, 0.4):
        r = row(run(scores, labeller(scores, rule=target, noise=noise, seed=int(noise * 100))), target)
        rates.append(r["agree_rate"])
    assert rates[0] == 1.0
    assert rates[0] - rates[1] > 0.12 and rates[1] - rates[2] > 0.12, rates


# ----------------------------------------------------------------------------- 3. random
def _significant(r: dict) -> bool:
    """A rule is 'significant' when its 95 % interval excludes a coin flip."""
    return not (r["wilson_ci_95"][0] <= 0.5 <= r["wilson_ci_95"][1])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_labeller_makes_no_rule_significant(seed):
    scores = synthetic_scores(n_primary=100, n_repeats=20, seed=seed)
    res = run(scores, labeller(scores, rule=None, seed=seed))
    assert res["n_labelled_total"] == 120
    for r in res["rules"]:
        assert 0.2 < r["agree_rate"] < 0.8, (r["rule"], r["agree_rate"])
        assert r["agree_rate"] != 1.0 and r["agree_rate"] != 0.0
    # (how often a chance rule crosses 'significant' is measured over 40 seeds in the next test)
    # a random labeller flips on half of the comparable repeats; interval must contain 0.5
    fr = res["flip_rate"]
    assert fr["comparable_non_tie"] >= 12
    assert fr["wilson_ci_95"][0] <= 0.5 <= fr["wilson_ci_95"][1], fr


def test_random_labeller_false_positive_rate_is_the_interval_level():
    """Over many independent random labellers, a correct 95 % interval flags a chance rule ~5 % of the time.

    This is the real statement behind 'random -> no rule significant': not 'never', but at the nominal rate.
    """
    flags = 0
    trials = 0
    rates = []
    for seed in range(40):
        scores = synthetic_scores(n_primary=100, n_repeats=0, seed=1000 + seed)
        res = run(scores, labeller(scores, rule=None, seed=1000 + seed))
        for r in res["rules"]:
            trials += 1
            flags += _significant(r)
            rates.append(r["agree_rate"])
    assert trials == 40 * 16
    fr = flags / trials
    assert 0.01 <= fr <= 0.10, fr            # ~5 %, with room for binomial noise on 640 trials
    assert abs(float(np.mean(rates)) - 0.5) < 0.01, float(np.mean(rates))


def _always_left(scores: dict) -> list[dict]:
    """Presses 'A' on every sheet. Because repeats are mirrored, this picks MESH 1 then MESH 2 of the same pair."""
    return [{"pair_id": p["pair_id"], "choice": "A"} for p in scores["pairs"]]


def test_always_left_no_rule_significant():
    scores = synthetic_scores(n_primary=100, n_repeats=20, seed=17)
    res = run(scores, _always_left(scores))
    cc = res["choice_counts"]
    assert cc == {"A": 120, "B": 0, "=": 0}
    for r in res["rules"]:
        # every primary pair is either decided or a rule tie (the labeller never answered '=' here)
        assert r["n_decided"] + r["rule_tie"] == 100 and r["label_tie"] == 0, (r["rule"], r["n_decided"], r["rule_tie"])
        assert 0.2 < r["agree_rate"] < 0.8, (r["rule"], r["agree_rate"])
        assert r["agree_rate"] != 1.0 and r["agree_rate"] != 0.0
    # the ranker must not read a side bias as a rule: rank 1 exists but is not 'significant'
    assert res["rules"][0]["rank"] == 1
    assert not _significant(res["rules"][0])
    # always pressing the same KEY on a mirrored repeat = flipping 100 % of the time
    fr = res["flip_rate"]
    assert fr["flipped"] == 20 and fr["consistent"] == 0 and fr["rate"] == 1.0


def test_always_left_false_positive_rate_is_the_interval_level():
    """A pure side bias is not a rule: over many sheets, 'always A' agrees with each rule ~50 %."""
    flags = 0
    rates = []
    for seed in range(40):
        scores = synthetic_scores(n_primary=100, n_repeats=0, seed=2000 + seed)
        res = run(scores, _always_left(scores))
        for r in res["rules"]:
            flags += _significant(r)
            rates.append(r["agree_rate"])
    assert 0.01 <= flags / (40 * 16) <= 0.10, flags / (40 * 16)
    assert abs(float(np.mean(rates)) - 0.5) < 0.01, float(np.mean(rates))


def test_always_right_is_the_mirror_image_of_always_left():
    scores = synthetic_scores(n_primary=100, n_repeats=20, seed=17)
    left = run(scores, _always_left(scores))
    right = run(scores, [{"pair_id": p["pair_id"], "choice": "B"} for p in scores["pairs"]])
    right_by = {r["rule"]: r for r in right["rules"]}
    for a in left["rules"]:                      # the two lists are sorted differently: match by rule name
        b = right_by[a["rule"]]
        assert a["agree"] == b["disagree"] and a["disagree"] == b["agree"], (a["rule"], a["agree"], b["agree"])
        assert a["n_decided"] == b["n_decided"] == a["agree"] + b["agree"]
        assert a["agree_rate"] + b["agree_rate"] == 1.0
    assert left["flip_rate"]["rate"] == right["flip_rate"]["rate"] == 1.0


# ----------------------------------------------------------------------------- 5. flip rate
def test_flip_rate_hand_counted():
    scores = synthetic_scores(n_primary=12, n_repeats=6, seed=9)
    labels = [{"pair_id": f"S{i + 1:03d}", "choice": "A"} for i in range(12)]
    # repeats S013..S018 mirror S001..S006
    labels += [
        {"pair_id": "S013", "choice": "B"},  # other key -> same mesh -> consistent
        {"pair_id": "S014", "choice": "B"},  # consistent
        {"pair_id": "S015", "choice": "B"},  # consistent
        {"pair_id": "S016", "choice": "A"},  # same key -> other mesh -> flipped
        {"pair_id": "S017", "choice": "="},  # one tie
        # S018 not labelled
    ]
    # hand-counted: 1 flip in 4 comparable repeats -> rate 0.25, Wilson(1, 4) = (0.0460, 0.7014) at 5 dp
    fr = run(scores, labels)["flip_rate"]
    assert (fr["repeat_pairs_total"], fr["consistent"], fr["flipped"]) == (6, 3, 1)
    assert (fr["comparable_non_tie"], fr["one_tie"], fr["both_tie"], fr["unlabelled"]) == (4, 1, 0, 1)
    assert fr["rate"] == 0.25
    lo, hi = fr["wilson_ci_95"]
    ref = stats.binomtest(1, 4).proportion_ci(confidence_level=0.95, method="wilson")
    assert lo == pytest.approx(round(ref.low, 5)) and hi == pytest.approx(round(ref.high, 5)), (lo, hi)
    assert abs(lo - 0.046) < 0.004 and abs(hi - 0.701) < 0.004, (lo, hi)


def test_flip_rate_excludes_ties_from_the_denominator():
    scores = synthetic_scores(n_primary=10, n_repeats=10, seed=4)
    labels = []
    for i in range(10):
        labels.append({"pair_id": f"S{i + 1:03d}", "choice": "A"})
        labels.append({"pair_id": f"S{i + 11:03d}", "choice": "=" if i < 5 else "B"})
    fr = run(scores, labels)["flip_rate"]
    assert fr["one_tie"] == 5 and fr["comparable_non_tie"] == 5 and fr["consistent"] == 5 and fr["flipped"] == 0
    assert fr["rate"] == 0.0


def test_flip_rate_uses_mirroring_not_key_equality():
    """Pressing the same key on both sheets of a mirrored pair is a FLIP (the labeller changed his mind)."""
    scores = synthetic_scores(n_primary=30, n_repeats=10, seed=8)
    same_key = [{"pair_id": p["pair_id"], "choice": "A"} for p in scores["pairs"]]
    assert run(scores, same_key)["flip_rate"]["rate"] == 1.0
    other_key = [{"pair_id": p["pair_id"], "choice": "A" if not p["is_repeat"] else "B"} for p in scores["pairs"]]
    assert run(scores, other_key)["flip_rate"]["rate"] == 0.0


# ----------------------------------------------------------------------------- 6. Wilson interval
# scipy's proportion_ci returns (nan, nan) for n == 0; fit_order deliberately returns the uninformative
# full interval (0.0, 1.0) there (pinned in test_wilson_edge_cases), so n == 0 is compared by hand only.
@pytest.mark.parametrize("k,n", [(0, 1), (1, 1), (0, 10), (10, 10), (3, 7), (50, 100), (77, 100), (1, 4), (20, 20), (1, 100), (99, 100), (13, 400)])
def test_wilson_matches_scipy(k, n):
    lo, hi = wilson_interval(k, n)
    ref = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    assert lo == pytest.approx(ref.low, abs=1e-9), (k, n, lo, ref.low)
    assert hi == pytest.approx(ref.high, abs=1e-9), (k, n, hi, ref.high)
    assert math.isnan(stats.binomtest(0, 0).proportion_ci(method="wilson").low)  # the reason n == 0 is excluded


def test_wilson_edge_cases():
    # reference values verified independently against scipy.stats.binomtest(...).proportion_ci(method="wilson")
    assert wilson_interval(0, 0) == (0.0, 1.0)                          # no evidence -> no information
    assert wilson_interval(0, 10) == (0.0, pytest.approx(0.277533, abs=1e-6))
    assert wilson_interval(0, 20) == (0.0, pytest.approx(0.161125, abs=1e-6))
    assert wilson_interval(10, 10) == (pytest.approx(0.722467, abs=1e-6), 1.0)  # clipped at the boundary only
    # for 0 < k < n the interval is strictly inside (0, 1): never clipped
    lo, hi = wilson_interval(3, 100)
    assert 0.0 < lo < hi < 1.0


def _wilson_exact(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Wilson score interval straight from the textbook formula, no shared code with fit_order."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


@pytest.mark.parametrize("k,n", [(0, 5), (2, 7), (37, 100), (95, 100), (1, 3)])
def test_wilson_matches_formula(k, n):
    lo, hi = wilson_interval(k, n)
    elo, ehi = _wilson_exact(k, n)
    exp_lo = 0.0 if k == 0 else max(0.0, elo)
    exp_hi = 1.0 if k == n else min(1.0, ehi)
    assert lo == pytest.approx(exp_lo, abs=1e-12)
    assert hi == pytest.approx(exp_hi, abs=1e-12)


def test_wilson_coverage_by_exact_enumeration():
    """Coverage of the '95 %' Wilson interval, enumerated exactly over the binomial.

    Wilson's interval is only asymptotically 95 %: its minimum coverage over p stays near 0.92-0.95
    at these n (it oscillates, it does not rise monotonically), and its WIDTH shrinks like 1/sqrt(n).
    A Wald (normal-approximation) interval collapses to zero width at k = 0 and has a far lower minimum
    coverage, so this test would be red for one.
    """
    def min_coverage(n: int) -> float:
        worst = 1.0
        for i in range(1, 100):
            p = i / 100
            cov = 0.0
            for k in range(n + 1):
                lo, hi = wilson_interval(k, n)
                if lo <= p <= hi:
                    cov += math.comb(n, k) * p**k * (1 - p) ** (n - k)
            worst = min(worst, cov)
        return worst

    for n in (10, 20, 40, 100):
        assert min_coverage(n) >= 0.90, (n, min_coverage(n))
    # width shrinks with n (at the worst point k = 0), which a Wald interval does not (width 0 there)
    w = [wilson_interval(0, n)[1] for n in (10, 20, 40, 100)]
    assert all(w[i] > w[i + 1] for i in range(3)), w
    # the interval always contains the point estimate
    for k in (0, 1, 5, 19, 20):
        lo, hi = wilson_interval(k, 20)
        assert lo <= k / 20 <= hi


def test_wilson_shrinks_with_n_and_is_ordered():
    w10 = wilson_interval(8, 10)
    w100 = wilson_interval(80, 100)
    w1000 = wilson_interval(800, 1000)
    assert (w10[1] - w10[0]) > (w100[1] - w100[0]) > (w1000[1] - w1000[0])
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert WILSON_Z_95 == pytest.approx(stats.norm.ppf(0.975), abs=1e-12)


# ----------------------------------------------------------------------------- 7. counts
def test_repeats_are_not_double_counted_in_rule_agreement():
    scores = synthetic_scores(n_primary=40, n_repeats=20, seed=31)
    target = "R6_quad_nonplanarity"
    res = run(scores, labeller(scores, rule=target))
    r = row(res, target)
    assert res["n_primary_total"] == 40 and res["n_labelled_total"] == 60
    assert r["n_decided"] == 40, r  # NOT 60
    assert r["n_rule_diff_dataset"] == 40
    assert r["n_labelled_primary"] == 40


def test_unorderable_below_min_diff_pairs_and_report():
    scores = synthetic_scores(n_primary=20, n_repeats=0, seed=5)
    for i, p in enumerate(scores["pairs"]):
        p["scores_A"]["R4_ngon_share"] = 0.0
        p["scores_B"]["R4_ngon_share"] = 0.0 if i >= 5 else 0.1
    res = run(scores, [{"pair_id": p["pair_id"], "choice": "A"} for p in scores["pairs"]], min_diff_pairs=8)
    r4 = row(res, "R4_ngon_share")
    assert r4["n_decided"] == 5 and r4["orderable"] is False and r4["rank"] is None
    assert "R4_ngon_share" in res["unorderable_rules"]
    assert res["rules"][-1]["rule"] == "R4_ngon_share"     # unorderable rules sink to the bottom
    rep = format_report(res)
    assert "R4_ngon_share" in rep and "unorderable" in rep
    assert all(r["rank"] is not None for r in res["rules"] if r["rule"] != "R4_ngon_share")


def test_rule_ties_and_label_ties_are_counted_separately():
    scores = synthetic_scores(n_primary=10, n_repeats=0, seed=6)
    # rule R1 is a tie (identical values) on pairs 1-3; the label is '=' on pairs 4-6
    for i, p in enumerate(scores["pairs"]):
        if i < 3:
            p["scores_B"]["R1_irregular_share"] = p["scores_A"]["R1_irregular_share"]
    labels = [{"pair_id": p["pair_id"], "choice": "=" if 3 <= i < 6 else "A"} for i, p in enumerate(scores["pairs"])]
    r = row(run(scores, labels), "R1_irregular_share")
    assert r["rule_tie"] == 3 and r["label_tie"] == 3 and r["n_decided"] == 4
    assert r["n_rule_diff_labelled"] == 7 and r["n_rule_diff_dataset"] == 7


def test_agree_rate_denominator_excludes_label_ties():
    """`=` answers are not votes: the rate is agree / (agree + disagree), never agree / (… + label ties).

    The owner will answer '=' on some pairs; counting those in the denominator would pull every rule's rate
    toward 0 and shrink-or-grow the interval for reasons that have nothing to do with agreement.
    """
    scores = synthetic_scores(n_primary=40, n_repeats=0, seed=23)
    target = "R5_quad_squareness"
    labels = []
    n_tie = 0
    for i, p in enumerate(scores["pairs"]):
        pick = rule_pick(target, p["scores_A"][target], p["scores_B"][target])
        if i % 4 == 3:                       # every 4th pair gets '=' (whatever the rule says)
            labels.append({"pair_id": p["pair_id"], "choice": "="})
            n_tie += 1
        elif pick == "tie":                  # a rule tie is not a vote either
            labels.append({"pair_id": p["pair_id"], "choice": "="})
            n_tie += 1
        else:
            labels.append({"pair_id": p["pair_id"], "choice": pick})
    r = row(run(scores, labels), target)
    assert r["disagree"] == 0
    n_label_tie_on_diff = r["label_tie"]
    assert 8 <= n_label_tie_on_diff <= 10
    # the labeller follows the rule on every pair where it answered and the rule differs -> rate exactly 1.0
    assert r["n_decided"] + r["label_tie"] + r["rule_tie"] == 40
    assert r["agree"] == r["n_decided"] and r["agree_rate"] == 1.0
    # ... NOT n_decided / 40 (label ties in the denominator)
    assert r["agree_rate"] != pytest.approx(r["n_decided"] / 40)
    # and the interval is the one for n_decided of n_decided, not n_decided of 40
    lo, hi = r["wilson_ci_95"]
    ref = stats.binomtest(r["n_decided"], r["n_decided"]).proportion_ci(confidence_level=0.95, method="wilson")
    assert lo == pytest.approx(round(ref.low, 5)) and hi == pytest.approx(round(ref.high, 5))
    wrong = stats.binomtest(r["n_decided"], 40).proportion_ci(confidence_level=0.95, method="wilson")
    assert not (abs(lo - wrong.low) < 1e-3 and abs(hi - wrong.high) < 1e-3)


def test_rank_order_equal_rate_is_decided_by_the_wilson_lower_bound():
    """Two rules with the SAME agreement rate: the one with more decided pairs (higher Wilson lower bound) ranks
    first. And the rate stays the primary key: a higher rate beats far more evidence.

    Uses two real rules (R1_irregular_share, R5_quad_squareness; both diff_eps 0.01): 0.0 vs 1.0 differs, 0.0 vs
    0.0 is a rule tie.
    """
    R1, R5 = "R1_irregular_share", "R5_quad_squareness"

    def make(spec):
        # spec: {pair index: (R1 differs?, R5 differs?)}  -> side A always has the lower value
        return [
            {"pair_id": f"Q{i:03d}", "is_repeat": False, "mirror_of": None,
             "scores_A": {R1: 0.0, R5: 0.0},
             "scores_B": {R1: 1.0 if d1 else 0.0, R5: 1.0 if d5 else 0.0}}
            for i, (d1, d5) in spec.items()
        ]

    # case 1: equal rate 1.0, R1 decided on 10 pairs, R5 on 50 -> R5 first (tighter interval)
    pairs = make({i: (i < 10, i < 50) for i in range(100)})
    res = run({"dataset": "hand", "pairs": pairs}, [{"pair_id": p["pair_id"], "choice": "A"} for p in pairs], rule_names=[R1, R5])
    r1, r5 = row(res, R1), row(res, R5)
    assert (r1["n_decided"], r5["n_decided"]) == (10, 50)
    assert r1["agree_rate"] == r5["agree_rate"] == 1.0
    assert r5["wilson_ci_95"][0] > r1["wilson_ci_95"][0]
    assert (r5["rank"], r1["rank"]) == (1, 2), [(r["rule"], r["rank"]) for r in res["rules"]]

    # case 2: equal rate 0.96 with different n: R1 48/50, R5 24/25 -> R1 first
    # R5 differs on i < 25 only, so a 'B' at i = 30 counts against R1 but is a rule tie for R5.
    pairs = make({i: (True, i < 25) for i in range(50)})
    lab = [{"pair_id": p["pair_id"], "choice": "B" if i in (3, 30) else "A"} for i, p in enumerate(pairs)]
    res = run({"dataset": "hand", "pairs": pairs}, lab, rule_names=[R1, R5])
    r1, r5 = row(res, R1), row(res, R5)
    assert (r1["agree"], r1["n_decided"], r5["agree"], r5["n_decided"]) == (48, 50, 24, 25), (r1, r5)
    assert r1["agree_rate"] == r5["agree_rate"] == 0.96
    assert r1["wilson_ci_95"][0] > r5["wilson_ci_95"][0]
    assert (r1["rank"], r5["rank"]) == (1, 2), [(r["rule"], r["rank"]) for r in res["rules"]]

    # case 3: the RATE is the primary key: R1 9/10 = 0.90 beats R5 79/100 = 0.79 although R5's lower bound
    # (0.698) is higher than R1's (0.596) and R5 has ten times the evidence
    pairs = make({i: (i < 10, True) for i in range(100)})
    lab = [{"pair_id": p["pair_id"], "choice": "B" if i == 4 or 10 <= i < 30 else "A"} for i, p in enumerate(pairs)]
    res = run({"dataset": "hand", "pairs": pairs}, lab, rule_names=[R1, R5])
    r1, r5 = row(res, R1), row(res, R5)
    assert (r1["agree"], r1["n_decided"], r5["agree"], r5["n_decided"]) == (9, 10, 79, 100), (r1, r5)
    assert (r1["agree_rate"], r5["agree_rate"]) == (0.9, 0.79)
    assert r5["wilson_ci_95"][0] > r1["wilson_ci_95"][0]
    assert (r1["rank"], r5["rank"]) == (1, 2)


def test_invalid_choice_and_unknown_pair():
    scores = synthetic_scores(n_primary=5, n_repeats=0, seed=2)
    with pytest.raises(ValueError):
        run(scores, [{"pair_id": "S001", "choice": "C"}])
    res = run(scores, [{"pair_id": "S001", "choice": "A"}, {"pair_id": "NOPE", "choice": "B"}])
    assert res["unknown_pair_ids"] == ["NOPE"] and res["n_labelled_total"] == 1


def test_cli_roundtrip(tmp_path):
    scores = synthetic_scores(n_primary=30, n_repeats=6, seed=77)
    target = "A2_ring_loop_coverage"
    lp, sp, op = tmp_path / "labels.json", tmp_path / "pair_scores.json", tmp_path / "order.json"
    sp.write_text(json.dumps(scores))
    lp.write_text(json.dumps({"schema": "fymesher.topo_pair_labels/1", "labels": labeller(scores, rule=target)}))
    from toposcore.pairs.fit_order import main as fit_main

    assert fit_main([str(lp), "--scores", str(sp), "--out-json", str(op)]) == 0
    out = json.loads(op.read_text())
    assert out["rules"][0]["rule"] == target and out["rules"][0]["rank"] == 1
    assert out["flip_rate"]["rate"] == 0.0
