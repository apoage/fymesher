"""Unit tests for the FYM-M1 recipe tree search engine on a fake 3-module registry (no CLI needed)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

SEARCH_DIR = Path(__file__).resolve().parent
if str(SEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(SEARCH_DIR))

from cache import BaseEvaluator, DiskPrefixCache, EvalRecord, check_safe_out_dir  # noqa: E402
from recipe_mcts import BeamSearch, RandomSearch, UCTSearch  # noqa: E402
from reward import CellBaseline, WORST_REWARD, evaluate_reward  # noqa: E402
from space import (  # noqa: E402
    Action,
    ModuleSpec,
    ParamGrid,
    PriorTable,
    RecipePrefix,
    RegistryModel,
    SlotSpec,
    freeze_dict,
    legal_actions,
)


def make_fake_3module_registry() -> RegistryModel:
    """Fake 3-module registry testing M3 slot binding, surface mutation invalidation, and progressive widening:
      1. `fake.clean` (Transform, unbudgeted; invalidates PrepInfo)
      2. `fake.prep`  (Analysis, provides `PrepInfo`)
      3. `fake.solve` (Transform, budget-targeting; REQUIRES `PrepInfo` slot!)
    """
    m_clean = ModuleSpec(
        id="fake.clean",
        kind="Transform",
        output_surface="tri",
        param_grids=(
            ParamGrid("strength", 0.5, (0.5, 0.0, 1.0), (0.0, 0.25, 0.5, 0.75, 1.0), continuous=True),
        ),
        tier0_presets=({"strength": 0.5}, {"strength": 0.0}, {"strength": 1.0}),
        tier1_presets=({"strength": 0.25}, {"strength": 0.75}),
    )
    m_prep = ModuleSpec(
        id="fake.prep",
        kind="Analysis",
        provides=("PrepInfo",),
        param_grids=(
            ParamGrid("level", 2, (2, 1, 3), (1, 2, 3, 4), continuous=False),
        ),
        tier0_presets=({"level": 2}, {"level": 1}, {"level": 3}),
        tier1_presets=({"level": 4},),
    )
    m_solve = ModuleSpec(
        id="fake.solve",
        kind="Transform",
        inputs=(SlotSpec("prep", "PrepInfo", "Main", required=True),),
        output_surface="tri",
        can_target_budget=True,
        budget_field="target_faces",
        allow_intermediate=True,
        param_grids=(
            ParamGrid("weight", 1.0, (1.0, 0.1, 10.0), (0.01, 0.1, 1.0, 5.0, 10.0), continuous=True),
            ParamGrid("tol", 0.5, (0.5, 0.2, 0.8), (0.1, 0.2, 0.5, 0.8, 1.0), continuous=True),
        ),
        tier0_presets=(
            {"weight": 1.0, "tol": 0.5},
            {"weight": 0.1, "tol": 0.5},
            {"weight": 10.0, "tol": 0.5},
        ),
        tier1_presets=(
            {"weight": 5.0, "tol": 0.2},
            {"weight": 0.01, "tol": 0.8},
        ),
    )
    return RegistryModel([m_clean, m_prep, m_solve], weld_options=())


def make_baseline(budget: int = 1000) -> CellBaseline:
    return CellBaseline(
        model_id="fake-cube",
        budget=budget,
        input_tris=10_000,
        input_manifold=True,
        input_watertight=True,
        input_boundary_edges=0,
        input_components=1,
        input_hidden_area_share=0.05,
        input_area_rel=1.0,
        mv_ref=0.01,
        hv_ref=0.05,
        guard_hidden_area=0.05,
        guard_hidden_tri=0.05,
        guard_boundary_edges=0,
        guard_sliver_area=0.01,
        guard_normal_dev=15.0,
        guard_normal_dev_p95=25.0,
        guard_back_facing_vis=0.0,
        guard_bake_wrong=0.02,
        guard_sliver_tri=0.0,
        guard_area_ratio=1.0,
        guard_component_coverage=1.0,
    )


class FakePrefixCachingEvaluator(BaseEvaluator):
    """Deterministic fake evaluator with realistic per-step wall times & real prefix-cache tracking.

    Global optimum:
      `fake.clean(strength=0.75) -> fake.prep(level=3) -> fake.solve(weight=5.0, tol=0.2)`
    (Notice strength=0.75 is in tier1 / local neighbour of 0.5/1.0, so progressive widening finds it!)
    """

    def __init__(self, registry: RegistryModel, baseline: CellBaseline) -> None:
        super().__init__(registry, baseline)
        self.cached_prefixes: dict[str, float] = {}
        self.step_exec_counts: dict[str, int] = {}
        self.total_eval_calls: int = 0

    def _step_duration(self, mod: str) -> float:
        return {"fake.clean": 4.0, "fake.prep": 1.0, "fake.solve": 0.5}.get(mod, 1.0)

    def evaluate(self, prefix: RecipePrefix) -> EvalRecord:
        self.total_eval_calls += 1
        phash = prefix.prefix_hash()
        step_walls = [self._step_duration(s.module) for s in prefix.steps]
        full_exec = sum(step_walls)
        score_wall = 0.2

        # Compute transform prefixes for sibling cache sharing
        tps: list[tuple[int, str, float]] = []
        cum = 0.0
        for i, st in enumerate(prefix.steps):
            cum += step_walls[i]
            if self.registry.modules[st.module].kind == "Transform":
                sub = RecipePrefix(load_weld=prefix.load_weld, steps=prefix.steps[: i + 1])
                tps.append((i + 1, sub.prefix_hash(), cum))

        # Check physical prefix cache for longest proper Tri-Transform ancestor
        prefix_hit = False
        cached_len = 0
        saved_wall = 0.0
        for step_cnt, pkey, cw in reversed(tps):
            if step_cnt < len(prefix.steps) and pkey in self.cached_prefixes:
                prefix_hit = True
                cached_len = step_cnt
                saved_wall = cw
                break

        # Record physical execution of only the uncached suffix
        for st in prefix.steps[cached_len:]:
            self.step_exec_counts[st.module] = self.step_exec_counts.get(st.module, 0) + 1
        for _step_cnt, pkey, cw in tps:
            self.cached_prefixes.setdefault(pkey, cw)

        # Deterministic synthetic geometry metrics from recipe structure
        strength = None
        prep_lvl = 1
        solve_w = 1.0
        solve_tol = 0.5
        for st in prefix.steps:
            pd = st.params_dict()
            if st.module == "fake.clean":
                strength = float(pd.get("strength", 0.5))
            elif st.module == "fake.prep":
                prep_lvl = int(pd.get("level", 2))
            elif st.module == "fake.solve":
                solve_w = float(pd.get("weight", 1.0))
                solve_tol = float(pd.get("tol", 0.5))

        # Best metrics when clean(0.75) + prep(3) + solve(weight=5.0, tol=0.2)
        clean_err = 0.008 if strength is None else abs(strength - 0.75) * 0.012
        prep_err = abs(prep_lvl - 3) * 0.002
        solve_err = abs(solve_w - 5.0) * 0.0008 + abs(solve_tol - 0.2) * 0.004
        mv = 0.001 + clean_err + prep_err + solve_err
        hv = 0.005 + 3.0 * (clean_err + prep_err + solve_err)
        sil = max(0.5, min(0.995, 0.99 - 6.0 * (clean_err + prep_err + solve_err)))

        # Intentional guard trap: strength == 1.0 breaks watertightness!
        watertight = strength != 1.0
        metrics: dict[str, Any] = {
            "rc": 0,
            "status": "ok",
            "tris_out": self.baseline.budget,
            "mean_vis": mv,
            "t2c_mean_vis": mv,
            "haus_vis": hv,
            "mean_all": mv * 1.1,
            "normal_dev_vis_deg": 8.0 + 150.0 * mv,
            "normal_dev_vis_p95_deg": 14.0 + 200.0 * mv,
            "back_facing_vis_share": 0.005,
            "sil_iou_min": sil,
            "sil_contour_px_max": 1.5,
            "hidden_area_share": 0.02,
            "hidden_tri_share": 0.02,
            "sliver_area_share": 0.005,
            "sliver_tri_share": 0.006,
            "boundary_edges": 0 if watertight else 12,
            "manifold": True,
            "watertight": watertight,
            "pinch_vertices": 0,
            "components_out": 1,
            "area_out": 1.0,
            "area_ratio": 1.0,
            "component_coverage": 1.0,
            "bake_wrong_share": 0.01,
            "bake_miss_share": 0.01,
        }
        rr = evaluate_reward(metrics, self.baseline)
        return EvalRecord(
            prefix=prefix,
            prefix_hash=phash,
            eval_key=phash,
            reward_result=rr,
            metrics=metrics,
            rc=0,
            status="ok",
            error="",
            exec_wall_s=max(0.0, full_exec - saved_wall),
            full_exec_wall_s=full_exec,
            score_wall_s=score_wall,
            step_wall_s=step_walls,
            disk_eval_hit=False,
            prefix_cache_hit=prefix_hit,
            cached_prefix_len=cached_len,
            prefix_saved_wall_s=saved_wall,
            transform_prefixes=tps,
        )


# -------------------------------------------------------------------------------------- Tests


def test_legality_mirrors_m3_binding_rules() -> None:
    reg = make_fake_3module_registry()
    empty = RecipePrefix()

    # 1. fake.solve requires PrepInfo -> illegal from empty prefix
    a_solve = Action(kind="step", module="fake.solve", params=freeze_dict({"weight": 1.0}), target_mode="budget")
    ok, msg = reg.is_action_legal(empty, a_solve)
    assert not ok and "PrepInfo" in msg

    # 2. fake.prep provides PrepInfo -> fake.solve becomes legal
    a_prep = Action(kind="step", module="fake.prep", params=freeze_dict({"level": 2}), target_mode="none")
    p_prep = empty.apply(a_prep)
    ok, _ = reg.is_action_legal(p_prep, a_solve)
    assert ok

    # 3. fake.clean invalidates PrepInfo (M3 rule 5) -> fake.solve after [prep, clean] is ILLEGAL!
    a_clean = Action(kind="step", module="fake.clean", params=freeze_dict({"strength": 0.5}), target_mode="none")
    stale_prefix = RecipePrefix(steps=(a_prep, a_clean))
    ok, msg = reg.is_action_legal(stale_prefix, a_solve)
    assert not ok and "PrepInfo" in msg

    # 4. Re-running fake.prep AFTER fake.clean restores legality: [clean, prep, solve] is LEGAL!
    p_clean = empty.apply(a_clean)
    p_clean_prep = p_clean.apply(a_prep)
    ok, _ = reg.is_action_legal(p_clean_prep, a_solve)
    assert ok
    sim = reg.simulate(p_clean_prep.apply(a_solve))
    assert sim.valid and sim.is_terminal_ready

    # 5. Depth limit enforced: at depth == max_depth - 1, non-budget actions are illegal
    ok, msg = reg.is_action_legal(p_clean, a_prep, max_depth=2)
    assert not ok and "budget" in msg


def test_reward_formula_monotone_and_all_guards_fail_to_worst() -> None:
    base = make_baseline(budget=1000)
    good = {
        "rc": 0,
        "status": "ok",
        "tris_out": 1000,
        "mean_vis": 0.005,
        "t2c_mean_vis": 0.005,
        "haus_vis": 0.02,
        "normal_dev_vis_deg": 10.0,
        "normal_dev_vis_p95_deg": 18.0,
        "back_facing_vis_share": 0.005,
        "bake_wrong_share": 0.01,
        "sil_iou_min": 0.96,
        "sil_contour_px_max": 1.5,
        "hidden_area_share": 0.04,
        "hidden_tri_share": 0.04,
        "sliver_area_share": 0.01,
        "sliver_tri_share": 0.01,
        "boundary_edges": 0,
        "manifold": True,
        "watertight": True,
        "pinch_vertices": 0,
        "components_out": 1,
        "area_out": 1.0,
        "area_ratio": 1.0,
        "component_coverage": 1.0,
    }
    r_good = evaluate_reward(good, base)
    assert r_good.passed_guards
    assert 0.5 < r_good.reward <= 1.0

    # Strictly worse mean_vis / haus_vis / sil_iou_min -> strictly lower reward
    worse_mv = dict(good, mean_vis=0.02)
    assert evaluate_reward(worse_mv, base).reward < r_good.reward
    worse_hv = dict(good, haus_vis=0.10)
    assert evaluate_reward(worse_hv, base).reward < r_good.reward
    worse_sil = dict(good, sil_iou_min=0.80)
    assert evaluate_reward(worse_sil, base).reward < r_good.reward
    slight_over = dict(good, tris_out=1040)
    assert evaluate_reward(slight_over, base).passed_guards
    assert evaluate_reward(slight_over, base).reward < r_good.reward

    # Every individual guard failure must return exact WORST_REWARD (0.0)
    guard_cases = [
        ("budget_over", dict(good, tris_out=1051)),
        ("budget_under", dict(good, tris_out=499)),
        ("non_manifold", dict(good, manifold=False)),
        ("pinch", dict(good, pinch_vertices=2)),
        ("watertight", dict(good, watertight=False)),
        ("hidden_area", dict(good, hidden_area_share=0.11)),
        ("hidden_tri", dict(good, hidden_tri_share=0.11)),
        ("boundary", dict(good, boundary_edges=9)),
        ("sliver", dict(good, sliver_area_share=0.031)),
        ("normal_dev", dict(good, normal_dev_vis_deg=20.5)),
        ("normal_dev_p95", dict(good, normal_dev_vis_p95_deg=60.5)),
        ("back_facing", dict(good, back_facing_vis_share=0.025)),
        ("bake_wrong", dict(good, bake_wrong_share=0.26)),
        ("sliver_tri", dict(good, sliver_tri_share=0.055)),
        ("area_ratio_low", dict(good, area_ratio=0.79)),
        ("component_coverage_low", dict(good, component_coverage=0.94)),
        ("missing_back_facing", {k: v for k, v in good.items() if k != "back_facing_vis_share"}),
        ("missing_area_ratio", {k: v for k, v in good.items() if k != "area_ratio"}),
        ("missing_component_coverage", {k: v for k, v in good.items() if k != "component_coverage"}),
        ("bad_rc", dict(good, rc=2)),
        ("bad_status", dict(good, status="empty")),
    ]
    for name, m in guard_cases:
        rr = evaluate_reward(m, base)
        assert not rr.passed_guards, f"{name} should fail guards"
        assert rr.reward == WORST_REWARD, f"{name} must yield WORST_REWARD"
        assert rr.guard_failures, f"{name} must list failure reason"

    # M2 exploit guards now reject blind-spot exploits (R = 0.0) while still reporting suspicion diagnostics
    sneaky = dict(
        good,
        normal_dev_vis_p95_deg=85.0,
        sil_contour_px_max=28.0,
        bake_wrong_share=0.28,
        sliver_tri_share=0.25,
        area_out=1.40,
        area_ratio=0.50,
    )
    rr_sneaky = evaluate_reward(sneaky, base)
    assert not rr_sneaky.passed_guards
    assert rr_sneaky.reward == WORST_REWARD
    assert rr_sneaky.suspicion_score > 2.0
    assert len(rr_sneaky.suspicion_reasons) >= 4


def test_reward_imports_single_source_guard_constants_from_score() -> None:
    import reward as reward_mod
    bench_dir = Path(__file__).resolve().parents[1] / "bench"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import score as score_mod

    assert reward_mod.NORMAL_DEV_P95_DELTA is score_mod.NORMAL_DEV_P95_DELTA
    assert reward_mod.NORMAL_DEV_P95_FLOOR is score_mod.NORMAL_DEV_P95_FLOOR
    assert reward_mod.BACK_FACING_VIS_DELTA is score_mod.BACK_FACING_VIS_DELTA
    assert reward_mod.BAKE_WRONG_DELTA is score_mod.BAKE_WRONG_DELTA
    assert reward_mod.BAKE_WRONG_FLOOR is score_mod.BAKE_WRONG_FLOOR
    assert reward_mod.SLIVER_TRI_DELTA is score_mod.SLIVER_TRI_DELTA
    assert reward_mod.AREA_RATIO_MIN_FACTOR is score_mod.AREA_RATIO_MIN_FACTOR
    assert reward_mod.COMPONENT_COVERAGE_DELTA is score_mod.COMPONENT_COVERAGE_DELTA


def test_prefix_caching_reuses_intermediate_transforms_across_siblings() -> None:
    reg = make_fake_3module_registry()
    base = make_baseline()
    ev = FakePrefixCachingEvaluator(reg, base)

    # Evaluate 6 siblings sharing `fake.clean(0.5)`
    a_clean = Action(kind="step", module="fake.clean", params=freeze_dict({"strength": 0.5}), target_mode="none")
    siblings = []
    for lvl in (1, 2, 3):
        a_prep = Action(kind="step", module="fake.prep", params=freeze_dict({"level": lvl}), target_mode="none")
        for w in (0.1, 10.0):
            a_solve = Action(kind="step", module="fake.solve", params=freeze_dict({"weight": w, "tol": 0.5}), target_mode="budget")
            siblings.append(RecipePrefix(steps=(a_clean, a_prep, a_solve)))

    recs = [ev.evaluate(p) for p in siblings]
    assert ev.step_exec_counts["fake.clean"] == 1  # Executed ONCE, reused 5 times!
    assert ev.step_exec_counts["fake.solve"] == 6
    assert sum(1 for r in recs if r.prefix_cache_hit) == 5
    assert sum(r.prefix_saved_wall_s for r in recs) == pytest.approx(5 * 4.0)


def test_priors_ordering_and_progressive_widening_find_hidden_optimum() -> None:
    reg = make_fake_3module_registry()
    base = make_baseline()

    # Hand prior only knows `[fake.prep(level=1), fake.solve(weight=0.1, tol=0.5)]` (suboptimal!)
    priors = PriorTable()
    prior_pref = RecipePrefix(
        steps=(
            Action(kind="step", module="fake.prep", params=freeze_dict({"level": 1}), target_mode="none"),
            Action(kind="step", module="fake.solve", params=freeze_dict({"weight": 0.1, "tol": 0.5}), target_mode="budget"),
        )
    )
    priors.add_recipe_prefix("hand_basic", prior_pref)

    # Confirm prior appears FIRST in root tier0_actions
    t0, _t1 = legal_actions(reg, RecipePrefix(), priors=priors, max_depth=4)
    assert t0[0].prior_tag == "prior:hand_basic"
    assert t0[0].module == "fake.prep"

    ev = FakePrefixCachingEvaluator(reg, base)
    prior_reward = ev.evaluate(prior_pref).reward_result.reward

    # Run UCT with progressive widening: must try prior first, avoid watertight trap (strength=1.0),
    # widen to tier1/local neighbour strength=0.75 + level=3 + weight=5.0, and strictly beat prior!
    ev2 = FakePrefixCachingEvaluator(reg, base)
    mcts = UCTSearch(reg, priors=priors, max_depth=4, batch_size=1, seed=42)
    res = mcts.run(ev2, budget_evals=55)

    assert res.n_evals <= 55
    assert res.best_record is not None
    assert res.best_record.reward_result.passed_guards
    assert res.best_record.reward_result.reward > prior_reward + 0.10
    # First evaluated recipe should use the prior action
    assert res.all_records[0].prefix.steps[0].module == "fake.prep"
    # No duplicate recipe hashes evaluated
    hashes = [r.prefix_hash for r in res.all_records]
    assert len(hashes) == len(set(hashes))
    # Prefix caching saved real wall time during MCTS!
    assert res.own_prefix_hits > 0
    assert res.own_saved_wall_s > 0.0
    assert res.own_total_wall_s < res.unshared_total_wall_s


def test_all_engines_deterministic_and_mcts_beam_beat_random() -> None:
    reg = make_fake_3module_registry()
    base = make_baseline()
    budget_evals = 40

    # Determinism check for MCTS, Beam-4, Beam-8, Random
    r_mcts_1 = UCTSearch(reg, max_depth=4, batch_size=1, seed=7).run(FakePrefixCachingEvaluator(reg, base), budget_evals)
    r_mcts_2 = UCTSearch(reg, max_depth=4, batch_size=1, seed=7).run(FakePrefixCachingEvaluator(reg, base), budget_evals)
    assert [r.prefix_hash for r in r_mcts_1.all_records] == [r.prefix_hash for r in r_mcts_2.all_records]
    assert r_mcts_1.best_record.reward_result.reward == r_mcts_2.best_record.reward_result.reward

    r_b4 = BeamSearch(reg, width=4, max_depth=4, batch_size=1, seed=7).run(FakePrefixCachingEvaluator(reg, base), budget_evals)
    r_b8 = BeamSearch(reg, width=8, max_depth=4, batch_size=1, seed=7).run(FakePrefixCachingEvaluator(reg, base), budget_evals)
    r_rand = RandomSearch(reg, max_depth=4, batch_size=1, seed=7).run(FakePrefixCachingEvaluator(reg, base), budget_evals)

    for res in (r_mcts_1, r_b4, r_b8, r_rand):
        assert 1 <= res.n_evals <= budget_evals
        assert res.best_record is not None
        assert len({r.prefix_hash for r in res.all_records}) == res.n_evals

    # Structured search (MCTS and Beam) should match or beat random at equal budget
    best_mcts = r_mcts_1.best_record.reward_result.reward
    best_beam = max(r_b4.best_record.reward_result.reward, r_b8.best_record.reward_result.reward)
    best_rand = r_rand.best_record.reward_result.reward
    assert best_mcts >= best_rand - 1e-6
    assert best_beam >= best_rand - 1e-6


def test_disk_prefix_cache_cap_and_safety(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        check_safe_out_dir(Path("/run/media") / "test")
    with pytest.raises(ValueError):
        check_safe_out_dir(Path.home() / ".cache" / "fymesher-bench" / "x")

    cache = DiskPrefixCache(tmp_path / "cache", max_bytes=100)
    src = tmp_path / "tiny.glb"
    src.write_bytes(b"0" * 60)
    p1 = cache.put_prefix("aaaa1111", src, {"status": "ok", "cum_wall_s": 1.0})
    assert p1 is not None and p1.is_file()
    assert not cache.limit_reached

    # Second write exceeds 100 byte cap -> stops caching cleanly and sets limit_reached
    p2 = cache.put_prefix("bbbb2222", src, {"status": "ok", "cum_wall_s": 1.0})
    assert p2 is None
    assert cache.limit_reached
