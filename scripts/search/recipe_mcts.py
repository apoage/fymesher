"""Recipe tree search engines: UCT/MCTS (with progressive widening & priors), Beam(W), and Random.

Explicit search over readable recipe prefixes — NO learned policy or value network.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from cache import BaseEvaluator, EvalRecord
from space import (
    Action,
    PriorTable,
    RecipePrefix,
    RegistryModel,
    default_completion_actions,
    generate_local_param_neighbors,
    legal_actions,
)


@dataclass
class EngineTracePoint:
    eval_idx: int
    prefix_hash: str
    reward: float
    passed_guards: bool
    best_reward: float
    best_prefix_hash: str
    own_wall_s: float
    unshared_wall_s: float
    prefix_hit: bool
    saved_wall_s: float


@dataclass
class SearchResult:
    engine_name: str
    seed: int
    budget_evals: int
    n_evals: int
    best_record: EvalRecord | None
    all_records: list[EvalRecord]
    trace: list[EngineTracePoint]
    own_total_wall_s: float
    unshared_total_wall_s: float
    own_prefix_hits: int
    own_saved_wall_s: float
    physical_prefix_hits: int
    physical_saved_wall_s: float
    evals_to_best: int
    wall_to_best_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        br = self.best_record
        return {
            "engine": self.engine_name,
            "seed": self.seed,
            "budget_evals": self.budget_evals,
            "n_evals": self.n_evals,
            "best_reward": round(br.reward_result.reward, 6) if br else 0.0,
            "best_passed_guards": bool(br.reward_result.passed_guards) if br else False,
            "best_prefix_hash": br.prefix_hash if br else "",
            "best_signature": br.prefix.signature() if br else "",
            "best_metrics": br.metrics if br else {},
            "evals_to_best": self.evals_to_best,
            "wall_to_best_s": round(self.wall_to_best_s, 3),
            "own_total_wall_s": round(self.own_total_wall_s, 3),
            "unshared_total_wall_s": round(self.unshared_total_wall_s, 3),
            "own_prefix_hits": self.own_prefix_hits,
            "own_saved_wall_s": round(self.own_saved_wall_s, 3),
            "cache_saving_pct": round(
                100.0 * self.own_saved_wall_s / max(self.unshared_total_wall_s, 1e-9), 2
            ),
            "physical_prefix_hits": self.physical_prefix_hits,
            "physical_saved_wall_s": round(self.physical_saved_wall_s, 3),
            "extra": self.extra,
        }


class _RunAccounting:
    """Tracks independent per-engine wall time, prefix reuse savings, and anytime trace."""

    def __init__(self, engine_name: str, seed: int, budget_evals: int) -> None:
        self.engine_name = engine_name
        self.seed = seed
        self.budget_evals = budget_evals
        self.seen_prefix_keys: set[str] = set()
        self.records: list[EvalRecord] = []
        self.trace: list[EngineTracePoint] = []
        self.best: EvalRecord | None = None
        self.evals_to_best: int = 0
        self.wall_to_best_s: float = 0.0
        self.own_wall_s: float = 0.0
        self.unshared_wall_s: float = 0.0
        self.own_prefix_hits: int = 0
        self.own_saved_wall_s: float = 0.0
        self.physical_prefix_hits: int = 0
        self.physical_saved_wall_s: float = 0.0

    def record(self, rec: EvalRecord) -> None:
        n_steps = len(rec.prefix.steps)
        # Find longest proper Transform prefix already seen by THIS engine
        best_saved = 0.0
        hit = False
        for step_cnt, pkey, cum_w in rec.transform_prefixes:
            if step_cnt < n_steps and pkey in self.seen_prefix_keys:
                if cum_w > best_saved:
                    best_saved = cum_w
                    hit = True
        saved_s = min(best_saved, rec.full_exec_wall_s) if hit else 0.0
        own_exec = max(0.0, rec.full_exec_wall_s - saved_s)

        for _step_cnt, pkey, _cum_w in rec.transform_prefixes:
            if rec.rc == 0:
                self.seen_prefix_keys.add(pkey)

        self.own_wall_s += own_exec + rec.score_wall_s
        self.unshared_wall_s += rec.full_exec_wall_s + rec.score_wall_s
        if hit:
            self.own_prefix_hits += 1
            self.own_saved_wall_s += saved_s
        if rec.prefix_cache_hit and not rec.disk_eval_hit:
            self.physical_prefix_hits += 1
            self.physical_saved_wall_s += rec.prefix_saved_wall_s

        self.records.append(rec)
        idx = len(self.records)
        r = rec.reward_result.reward
        if self.best is None or r > self.best.reward_result.reward:
            self.best = rec
            self.evals_to_best = idx
            self.wall_to_best_s = self.own_wall_s

        self.trace.append(
            EngineTracePoint(
                eval_idx=idx,
                prefix_hash=rec.prefix_hash,
                reward=r,
                passed_guards=rec.reward_result.passed_guards,
                best_reward=self.best.reward_result.reward if self.best else 0.0,
                best_prefix_hash=self.best.prefix_hash if self.best else "",
                own_wall_s=self.own_wall_s,
                unshared_wall_s=self.unshared_wall_s,
                prefix_hit=hit,
                saved_wall_s=saved_s,
            )
        )

    def finalize(self, extra: dict[str, Any] | None = None) -> SearchResult:
        return SearchResult(
            engine_name=self.engine_name,
            seed=self.seed,
            budget_evals=self.budget_evals,
            n_evals=len(self.records),
            best_record=self.best,
            all_records=self.records,
            trace=self.trace,
            own_total_wall_s=self.own_wall_s,
            unshared_total_wall_s=self.unshared_wall_s,
            own_prefix_hits=self.own_prefix_hits,
            own_saved_wall_s=self.own_saved_wall_s,
            physical_prefix_hits=self.physical_prefix_hits,
            physical_saved_wall_s=self.physical_saved_wall_s,
            evals_to_best=self.evals_to_best,
            wall_to_best_s=self.wall_to_best_s,
            extra=extra or {},
        )


# -------------------------------------------------------------------------------------- UCT / MCTS Engine


class _MCTSNode:
    def __init__(
        self,
        prefix: RecipePrefix,
        registry: RegistryModel,
        *,
        priors: PriorTable | None,
        max_depth: int,
        allow_intermediate: bool,
        allow_polish: bool,
        allow_quad: bool,
        parent: "_MCTSNode | None" = None,
        action_from_parent: Action | None = None,
    ) -> None:
        self.prefix = prefix
        self.parent = parent
        self.action_from_parent = action_from_parent
        self.state = registry.simulate(prefix)
        self.children: dict[tuple[Any, ...], _MCTSNode] = {}
        self.child_order: list[tuple[Any, ...]] = []
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.max_reward: float = 0.0
        self.virtual_loss: int = 0
        self.self_evaluated: bool = not self.state.is_terminal_ready
        self.exhausted: bool = False

        t0, t1 = legal_actions(
            registry,
            prefix,
            priors=priors,
            max_depth=max_depth,
            allow_intermediate=allow_intermediate,
            allow_polish=allow_polish,
            allow_quad=allow_quad,
        )
        self.n_priors: int = sum(1 for a in t0 if a.prior_tag)
        self.tier0_queue: list[Action] = list(t0)
        self.local_queue: list[Action] = []
        self.tier1_queue: list[Action] = list(t1)
        self.queued_keys: set[tuple[Any, ...]] = {a.key() for a in t0} | {a.key() for a in t1}
        self.neighbors_generated_for: set[tuple[Any, ...]] = set()
        self.rollout_completed: bool = False

    def has_unexpanded(self) -> bool:
        return bool(self.tier0_queue or self.local_queue or self.tier1_queue)

    def pw_limit(self, pw_k0: int, pw_c: float, pw_alpha: float) -> int:
        # Unlock initial default+2-neighbours (plus priors) and widen smoothly with N^alpha
        eff_n = max(1, self.visits + self.virtual_loss)
        base = max(pw_k0, min(self.n_priors + 3, 10))
        return max(base, int(math.floor(base + pw_c * (eff_n ** pw_alpha))))

    def enqueue_local_neighbors(
        self,
        registry: RegistryModel,
        best_child: "_MCTSNode",
        *,
        max_depth: int,
    ) -> None:
        if best_child.action_from_parent is None:
            return
        ak = best_child.action_from_parent.key()
        if ak in self.neighbors_generated_for:
            return
        self.neighbors_generated_for.add(ak)
        nbrs = generate_local_param_neighbors(registry, best_child.action_from_parent, self.prefix, max_depth=max_depth)
        for nb in nbrs:
            nk = nb.key()
            if nk not in self.queued_keys and nk not in self.children:
                self.queued_keys.add(nk)
                self.local_queue.append(nb)

    def pop_next_action(self) -> Action | None:
        if self.tier0_queue:
            return self.tier0_queue.pop(0)
        if self.local_queue:
            return self.local_queue.pop(0)
        if self.tier1_queue:
            return self.tier1_queue.pop(0)
        return None

    def ucb1_score(self, child: "_MCTSNode", exploration_c: float) -> float:
        parent_n = max(1, self.visits + self.virtual_loss)
        child_n = child.visits + child.virtual_loss
        if child_n <= 0:
            return float("inf")
        mean_q = child.value_sum / child_n
        return mean_q + exploration_c * math.sqrt(math.log(parent_n + 1.0) / child_n)

    def refresh_exhausted(self) -> None:
        if not self.self_evaluated:
            self.exhausted = False
            return
        if self.has_unexpanded():
            self.exhausted = False
            return
        if all(self.children[k].exhausted for k in self.child_order):
            self.exhausted = True


class UCTSearch:
    """UCT / MCTS over recipe prefixes with progressive widening and hand-recipe priors."""

    def __init__(
        self,
        registry: RegistryModel,
        *,
        priors: PriorTable | None = None,
        max_depth: int = 6,
        exploration_c: float = 0.20,
        pw_k0: int = 3,
        pw_c: float = 1.5,
        pw_alpha: float = 0.5,
        allow_intermediate: bool = True,
        allow_polish: bool = True,
        allow_quad: bool = True,
        batch_size: int = 3,
        seed: int = 0,
    ) -> None:
        self.registry = registry
        self.priors = priors
        self.max_depth = int(max_depth)
        self.exploration_c = float(exploration_c)
        self.pw_k0 = int(pw_k0)
        self.pw_c = float(pw_c)
        self.pw_alpha = float(pw_alpha)
        self.allow_intermediate = bool(allow_intermediate)
        self.allow_polish = bool(allow_polish)
        self.allow_quad = bool(allow_quad)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)

    def _make_node(
        self,
        prefix: RecipePrefix,
        parent: _MCTSNode | None = None,
        action: Action | None = None,
    ) -> _MCTSNode:
        return _MCTSNode(
            prefix,
            self.registry,
            priors=self.priors,
            max_depth=self.max_depth,
            allow_intermediate=self.allow_intermediate,
            allow_polish=self.allow_polish,
            allow_quad=self.allow_quad,
            parent=parent,
            action_from_parent=action,
        )

    def run(self, evaluator: BaseEvaluator, budget_evals: int) -> SearchResult:
        acc = _RunAccounting("mcts_uct", self.seed, budget_evals)
        root = self._make_node(RecipePrefix())
        evaluated_hashes: set[str] = set()
        pending_hashes: set[str] = set()
        nodes_created = 1
        widened_local_adds = 0

        def _backprop(node: _MCTSNode, reward: float, *, undo_vloss: bool = True) -> None:
            cur: _MCTSNode | None = node
            while cur is not None:
                if undo_vloss and cur.virtual_loss > 0:
                    cur.virtual_loss -= 1
                cur.visits += 1
                cur.value_sum += reward
                if reward > cur.max_reward:
                    cur.max_reward = reward
                cur.refresh_exhausted()
                cur = cur.parent

        def _apply_vloss(node: _MCTSNode) -> None:
            cur: _MCTSNode | None = node
            while cur is not None:
                cur.virtual_loss += 1
                cur = cur.parent

        def _undo_vloss(node: _MCTSNode) -> None:
            cur: _MCTSNode | None = node
            while cur is not None:
                if cur.virtual_loss > 0:
                    cur.virtual_loss -= 1
                cur = cur.parent

        def _select_one() -> tuple[_MCTSNode, RecipePrefix] | None:
            nonlocal nodes_created, widened_local_adds
            cur = root
            for _guard in range(self.max_depth + 4):
                if cur.exhausted:
                    return None
                # 1. If node itself is terminal-ready and unevaluated, evaluate it directly
                if not cur.self_evaluated:
                    cur.self_evaluated = True
                    h = cur.prefix.prefix_hash()
                    if h not in evaluated_hashes and h not in pending_hashes:
                        return cur, cur.prefix
                    cur.refresh_exhausted()
                    if cur.exhausted:
                        return None

                # 2. Enqueue local continuous neighbours around current best child when widening
                if cur.children and cur.visits >= 2:
                    best_ch = max(
                        (cur.children[k] for k in cur.child_order if cur.children[k].visits > 0),
                        key=lambda n: n.max_reward,
                        default=None,
                    )
                    if best_ch is not None and best_ch.max_reward > 0.0:
                        before = len(cur.local_queue)
                        cur.enqueue_local_neighbors(self.registry, best_ch, max_depth=self.max_depth)
                        widened_local_adds += len(cur.local_queue) - before

                # 3. Progressive widening: expand a new child if under limit OR all existing children exhausted
                non_ex_children = [cur.children[k] for k in cur.child_order if not cur.children[k].exhausted]
                limit = cur.pw_limit(self.pw_k0, self.pw_c, self.pw_alpha)
                can_widen = cur.has_unexpanded() and (len(cur.children) < limit or not non_ex_children)
                if can_widen:
                    act = cur.pop_next_action()
                    if act is None:
                        cur.refresh_exhausted()
                        return None
                    child_pref = cur.prefix.apply(act)
                    child = self._make_node(child_pref, parent=cur, action=act)
                    ak = act.key()
                    cur.children[ak] = child
                    cur.child_order.append(ak)
                    nodes_created += 1

                    # If child is terminal-ready, evaluate directly; else run default playout completion
                    if child.state.is_terminal_ready:
                        child.self_evaluated = True
                        h = child.prefix.prefix_hash()
                        if h not in evaluated_hashes and h not in pending_hashes:
                            return child, child.prefix
                        child.refresh_exhausted()
                        cur = child
                        continue

                    comp_acts = default_completion_actions(
                        self.registry,
                        child.prefix,
                        priors=self.priors,
                        max_depth=self.max_depth,
                        allow_quad=self.allow_quad,
                    )
                    if not comp_acts:
                        child.refresh_exhausted()
                        if child.exhausted:
                            cur.refresh_exhausted()
                            continue
                        cur = child
                        continue
                    # Materialize completion path as tree nodes so playouts populate the tree cleanly
                    leaf = child
                    for ca in comp_acts:
                        cak = ca.key()
                        if cak not in leaf.children:
                            # Remove from queues if present so it isn't expanded twice
                            leaf.tier0_queue = [x for x in leaf.tier0_queue if x.key() != cak]
                            leaf.local_queue = [x for x in leaf.local_queue if x.key() != cak]
                            leaf.tier1_queue = [x for x in leaf.tier1_queue if x.key() != cak]
                            nxt = self._make_node(leaf.prefix.apply(ca), parent=leaf, action=ca)
                            leaf.children[cak] = nxt
                            leaf.child_order.append(cak)
                            nodes_created += 1
                        leaf = leaf.children[cak]
                    leaf.self_evaluated = True
                    h = leaf.prefix.prefix_hash()
                    if h not in evaluated_hashes and h not in pending_hashes:
                        return leaf, leaf.prefix
                    leaf.refresh_exhausted()
                    cur = child
                    continue

                # 4. Selection among non-exhausted children via plain UCB1
                if not non_ex_children:
                    cur.refresh_exhausted()
                    return None
                cur = max(non_ex_children, key=lambda ch: cur.ucb1_score(ch, self.exploration_c))
            return None

        stall_guards = 0
        while len(acc.records) < budget_evals and not root.exhausted and stall_guards < budget_evals * 8 + 64:
            batch_target = min(self.batch_size, budget_evals - len(acc.records))
            batch: list[tuple[_MCTSNode, RecipePrefix]] = []
            for _ in range(batch_target):
                picked = _select_one()
                if picked is None:
                    stall_guards += 1
                    break
                node, pref = picked
                h = pref.prefix_hash()
                pending_hashes.add(h)
                _apply_vloss(node)
                batch.append((node, pref))
            if not batch:
                # Re-propagate exhaustion from bottom up in case virtual losses cleared
                break

            records = evaluator.evaluate_batch([p for _, p in batch])
            for (node, pref), rec in zip(batch, records):
                h = pref.prefix_hash()
                pending_hashes.discard(h)
                evaluated_hashes.add(h)
                acc.record(rec)
                _backprop(node, rec.reward_result.reward, undo_vloss=True)

        return acc.finalize(
            extra={
                "nodes_created": nodes_created,
                "widened_local_adds": widened_local_adds,
                "root_visits": root.visits,
                "root_children": len(root.children),
                "exploration_c": self.exploration_c,
                "pw_k0": self.pw_k0,
                "pw_c": self.pw_c,
                "pw_alpha": self.pw_alpha,
            }
        )


# -------------------------------------------------------------------------------------- Beam Search Engine


class BeamSearch:
    """Deterministic layer-by-layer Beam Search (width W) at equal evaluation budget."""

    def __init__(
        self,
        registry: RegistryModel,
        *,
        width: int = 4,
        priors: PriorTable | None = None,
        max_depth: int = 6,
        allow_intermediate: bool = True,
        allow_polish: bool = True,
        allow_quad: bool = True,
        batch_size: int = 3,
        seed: int = 0,
    ) -> None:
        self.registry = registry
        self.width = max(1, int(width))
        self.priors = priors
        self.max_depth = int(max_depth)
        self.allow_intermediate = bool(allow_intermediate)
        self.allow_polish = bool(allow_polish)
        self.allow_quad = bool(allow_quad)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)

    def run(self, evaluator: BaseEvaluator, budget_evals: int) -> SearchResult:
        acc = _RunAccounting(f"beam_w{self.width}", self.seed, budget_evals)
        evaluated: dict[str, EvalRecord] = {}

        def _eval_candidates(items: list[tuple[RecipePrefix, RecipePrefix]]) -> list[tuple[RecipePrefix, EvalRecord]]:
            """items = [(raw_prefix_for_beam, terminal_prefix_to_eval)]."""
            to_run: list[RecipePrefix] = []
            seen_batch: set[str] = set()
            for _raw_p, term_p in items:
                th = term_p.prefix_hash()
                if th not in evaluated and th not in seen_batch:
                    if len(acc.records) + len(to_run) >= budget_evals:
                        break
                    seen_batch.add(th)
                    to_run.append(term_p)

            # Evaluate in bounded parallel batches
            for off in range(0, len(to_run), self.batch_size):
                chunk = to_run[off : off + self.batch_size]
                recs = evaluator.evaluate_batch(chunk)
                for rec in recs:
                    evaluated[rec.prefix_hash] = rec
                    acc.record(rec)

            out: list[tuple[RecipePrefix, EvalRecord]] = []
            for raw_p, term_p in items:
                th = term_p.prefix_hash()
                if th in evaluated:
                    out.append((raw_p, evaluated[th]))
            return out

        def _complete(p: RecipePrefix) -> RecipePrefix | None:
            st = self.registry.simulate(p)
            if not st.valid:
                return None
            if st.is_terminal_ready:
                return p
            comp = default_completion_actions(
                self.registry,
                p,
                priors=self.priors,
                max_depth=self.max_depth,
                allow_quad=self.allow_quad,
            )
            if not comp:
                return None
            cur = p
            for ca in comp:
                cur = cur.apply(ca)
            return cur

        # Start frontier with root
        frontier: list[RecipePrefix] = [RecipePrefix()]
        expanded_prefixes: set[str] = set()
        rounds = 0

        while len(acc.records) < budget_evals and frontier and rounds < self.max_depth + 4:
            rounds += 1
            remaining = budget_evals - len(acc.records)
            if remaining <= 0:
                break
            # Budget allocation per round so beam explores multiple depths cleanly
            depths_left = max(1, (self.max_depth + 1) - rounds)
            round_cap = max(self.width * 3, int(math.ceil(remaining / depths_left)))
            per_parent_cap = max(3, int(math.ceil(round_cap / max(len(frontier), 1))))

            cand_pairs: list[tuple[RecipePrefix, RecipePrefix]] = []
            seen_raw: set[str] = set()
            for parent_p in frontier:
                ph = parent_p.prefix_hash()
                # Legal next-stage extensions
                t0, t1 = legal_actions(
                    self.registry,
                    parent_p,
                    priors=self.priors,
                    max_depth=self.max_depth,
                    allow_intermediate=self.allow_intermediate,
                    allow_polish=self.allow_polish,
                    allow_quad=self.allow_quad,
                )
                acts: list[Action] = list(t0) + list(t1)
                added_for_parent = 0
                for a in acts:
                    if added_for_parent >= per_parent_cap:
                        break
                    child_p = parent_p.apply(a)
                    ch = child_p.prefix_hash()
                    if ch in seen_raw or ch in expanded_prefixes:
                        continue
                    term_p = _complete(child_p)
                    if term_p is None:
                        continue
                    seen_raw.add(ch)
                    cand_pairs.append((child_p, term_p))
                    added_for_parent += 1

                # Also add local 1-param continuous neighbours around terminal-ready beam members!
                if parent_p.steps and self.registry.simulate(parent_p).is_terminal_ready:
                    base_prefix = RecipePrefix(load_weld=parent_p.load_weld, steps=parent_p.steps[:-1])
                    nbrs = generate_local_param_neighbors(
                        self.registry, parent_p.steps[-1], base_prefix, max_depth=self.max_depth
                    )
                    for nb in nbrs[:per_parent_cap]:
                        npref = base_prefix.apply(nb)
                        nh = npref.prefix_hash()
                        if nh in seen_raw or nh in evaluated:
                            continue
                        seen_raw.add(nh)
                        cand_pairs.append((npref, npref))

                expanded_prefixes.add(ph)

            if not cand_pairs:
                break

            scored = _eval_candidates(cand_pairs)
            if not scored:
                break

            # Select top-W distinct prefixes by reward (tie-break deterministically by prefix hash)
            best_by_raw: dict[str, tuple[RecipePrefix, float]] = {}
            for raw_p, rec in scored:
                rh = raw_p.prefix_hash()
                r = rec.reward_result.reward
                if rh not in best_by_raw or r > best_by_raw[rh][1]:
                    best_by_raw[rh] = (raw_p, r)

            ranked = sorted(best_by_raw.values(), key=lambda kv: (-kv[1], kv[0].prefix_hash()))
            frontier = [p for p, _ in ranked[: self.width]]

        return acc.finalize(extra={"width": self.width, "rounds": rounds})


# -------------------------------------------------------------------------------------- Random Search Engine


class RandomSearch:
    """Deterministic uniform-random legal recipe search baseline at equal evaluation budget."""

    def __init__(
        self,
        registry: RegistryModel,
        *,
        max_depth: int = 6,
        allow_intermediate: bool = True,
        allow_polish: bool = True,
        allow_quad: bool = True,
        batch_size: int = 3,
        seed: int = 0,
    ) -> None:
        self.registry = registry
        self.max_depth = int(max_depth)
        self.allow_intermediate = bool(allow_intermediate)
        self.allow_polish = bool(allow_polish)
        self.allow_quad = bool(allow_quad)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)

    def _sample_one(self, rng: random.Random) -> RecipePrefix | None:
        cur = RecipePrefix()
        # Sample a target length biased toward 1..4 stages while still visiting up to max_depth
        depth_weights = [max(1.0, float(self.max_depth + 1 - d)) for d in range(1, self.max_depth + 1)]
        target_depth = rng.choices(range(1, self.max_depth + 1), weights=depth_weights, k=1)[0]

        for _ in range(self.max_depth + 2):
            t0, t1 = legal_actions(
                self.registry,
                cur,
                priors=None,
                max_depth=self.max_depth,
                allow_intermediate=self.allow_intermediate,
                allow_polish=self.allow_polish,
                allow_quad=self.allow_quad,
            )
            pool = t0 + t1
            if not pool:
                break
            st = self.registry.simulate(cur)
            # If already terminal-ready and reached target_depth, stop with high probability
            if st.is_terminal_ready and (cur.depth >= target_depth or rng.random() < 0.65):
                return cur

            # If at target_depth - 1, prefer terminal budget actions
            if cur.depth >= target_depth - 1:
                term_pool = [a for a in pool if a.kind == "step" and a.target_mode in ("budget", "polish")]
                if term_pool:
                    act = rng.choice(term_pool)
                    cur = cur.apply(act)
                    if self.registry.simulate(cur).is_terminal_ready:
                        return cur
                    continue

            # Optional root weld branch (25% chance at root)
            weld_pool = [a for a in pool if a.kind == "set_weld"]
            step_pool = [a for a in pool if a.kind == "step"]
            if weld_pool and rng.random() < 0.25:
                cur = cur.apply(rng.choice(weld_pool))
                continue
            if not step_pool:
                break
            act = rng.choice(step_pool)
            cur = cur.apply(act)
            if self.registry.simulate(cur).is_terminal_ready and cur.depth >= target_depth:
                return cur

        # Complete if landed on non-terminal
        if self.registry.simulate(cur).is_terminal_ready:
            return cur
        comp = default_completion_actions(
            self.registry,
            cur,
            priors=None,
            max_depth=self.max_depth,
            allow_quad=self.allow_quad,
        )
        if not comp:
            return None
        for ca in comp:
            cur = cur.apply(ca)
        return cur if self.registry.simulate(cur).is_terminal_ready else None

    def run(self, evaluator: BaseEvaluator, budget_evals: int) -> SearchResult:
        rng = random.Random(self.seed)
        acc = _RunAccounting("random", self.seed, budget_evals)
        seen: set[str] = set()
        attempts = 0
        max_attempts = max(budget_evals * 20, 400)

        while len(acc.records) < budget_evals and attempts < max_attempts:
            batch: list[RecipePrefix] = []
            want = min(self.batch_size, budget_evals - len(acc.records))
            while len(batch) < want and attempts < max_attempts:
                attempts += 1
                p = self._sample_one(rng)
                if p is None:
                    continue
                h = p.prefix_hash()
                if h in seen:
                    continue
                seen.add(h)
                batch.append(p)
            if not batch:
                break
            recs = evaluator.evaluate_batch(batch)
            for rec in recs:
                acc.record(rec)

        return acc.finalize(extra={"attempts": attempts})
