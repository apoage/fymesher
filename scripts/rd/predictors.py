"""FYM-RD2 cheap predictors: does any signal that costs seconds (no bake, no render) predict where the bits should go,
i.e. the winner's map share at each budget, across models?

Rules (pre-registered in the RD2 hand-back before any RD2 score existed):
  (1) one signal: y ~ a + b x, leave-one-out (LOO) mean absolute error, and Spearman's rho of x against y;
  (2) two signals: y ~ a + b x1 + c x2 for every pair, NESTED LOO (the pair is chosen inside each fold by an inner LOO
      on the remaining models, then predicts the held-out model);
  baseline: the LOO mean (predicts the mean of the other models).
VERDICT per budget: rule (2) nested-LOO MAE <= 0.5 x baseline MAE. Overall "predictable" iff that holds at >= 4 of
the budgets; else "not predictable from these". Predictions are clipped to [0, 1] (a share).
"""
from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np

RATIO_PASS = 0.5
BUDGETS_PASS = 4


def _fit_predict(X: np.ndarray, y: np.ndarray, x0: np.ndarray) -> float:
    A = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(np.clip(np.concatenate([[1.0], x0]) @ coef, 0.0, 1.0))


def loo_mae(X: np.ndarray | None, y: np.ndarray) -> float:
    """LOO MAE of the linear rule on columns X (None = the mean predictor)."""
    n = len(y)
    err = []
    for i in range(n):
        m = np.arange(n) != i
        if X is None:
            p = float(y[m].mean())
        else:
            p = _fit_predict(X[m], y[m], X[i])
        err.append(abs(p - y[i]))
    return float(np.mean(err))


def nested_loo_pair(X: np.ndarray, y: np.ndarray, names: Sequence[str]) -> tuple[float, list[str]]:
    """Nested LOO MAE of 'the best pair of signals': per outer fold the pair with the lowest inner-LOO MAE on the
    other models is fitted on them and predicts the held-out model. Returns (MAE, the pair chosen per fold)."""
    n, k = X.shape
    pairs = list(itertools.combinations(range(k), 2))
    err, chosen = [], []
    for i in range(n):
        m = np.arange(n) != i
        Xi, yi = X[m], y[m]
        best = min(pairs, key=lambda p: (loo_mae(Xi[:, list(p)], yi), p))
        err.append(abs(_fit_predict(Xi[:, list(best)], yi, X[i, list(best)]) - y[i]))
        chosen.append(f"{names[best[0]]}+{names[best[1]]}")
    return float(np.mean(err)), chosen


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    from scipy.stats import spearmanr

    v = spearmanr(x, y).statistic
    return None if v is None or math.isnan(v) else round(float(v), 3)


def evaluate(signals: dict[str, dict], target: dict[str, list], budgets: Sequence[int],
             names: Sequence[str]) -> dict:
    """signals: model -> {signal: value}; target: model -> [y per budget, None = no winner]. Returns per-budget
    tables and the verdict."""
    out = {"budgets": [], "names": list(names)}
    passes = 0
    for bi, b in enumerate(budgets):
        models = [m for m in target if target[m][bi] is not None and m in signals]
        y = np.array([target[m][bi] for m in models], float)
        X = np.array([[float(signals[m].get(s) or 0.0) for s in names] for m in models], float) if models else \
            np.zeros((0, len(names)))
        row = {"budget_kib": b, "n": len(models), "models": models}
        if len(models) < 5 or np.ptp(y) == 0:
            row.update(skipped=f"n={len(models)}" if len(models) < 5 else "y constant (every winner has the same share)",
                       base_mae=round(loo_mae(None, y), 4) if len(models) >= 2 else None)
            out["budgets"].append(row)
            continue
        base = loo_mae(None, y)
        singles = []
        for j, s in enumerate(names):
            if np.ptp(X[:, j]) == 0:
                continue
            singles.append({"signal": s, "loo_mae": round(loo_mae(X[:, [j]], y), 4), "spearman": spearman(X[:, j], y)})
        singles.sort(key=lambda r: r["loo_mae"])
        keep = [j for j in range(len(names)) if np.ptp(X[:, j]) > 0]
        pair_mae, chosen = nested_loo_pair(X[:, keep], y, [names[j] for j in keep])
        ok = pair_mae <= RATIO_PASS * base
        passes += int(ok)
        from collections import Counter

        row.update(base_mae=round(base, 4), best_single=singles[:5], pair_nested_mae=round(pair_mae, 4),
                   pair_ratio=round(pair_mae / base, 3) if base > 0 else None, pair_chosen=Counter(chosen).most_common(3),
                   y_mean=round(float(y.mean()), 4), y_std=round(float(y.std()), 4), passes=bool(ok))
        out["budgets"].append(row)
    out["budgets_passing"] = passes
    out["verdict"] = "predictable" if passes >= BUDGETS_PASS else "not predictable from these"
    return out
