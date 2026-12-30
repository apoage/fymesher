"""Deterministic scalar reward, score.py-aligned guards, and blind-spot suspicion detector.

Reward formula (bounded in [0.0, 1.0]):
  If ANY hard guard fails (or execution/scoring fails):
      R = 0.0   (worst value)
  Otherwise:
      s_mv  = 1.0 / (1.0 + mean_vis / mv_ref)
      s_hv  = 1.0 / (1.0 + haus_vis / hv_ref)
      s_sil = clamp(sil_iou_min, 0.0, 1.0) ** 2
      r     = tris_out / budget
      s_bud = 1.0 - min(1.0, 4.0 * max(0.0, r - 1.0) + 0.5 * max(0.0, 0.95 - r))
      R     = 0.45 * s_mv + 0.25 * s_hv + 0.20 * s_sil + 0.10 * s_bud

Hard guards (aligned with scripts/bench/score.py and docs/API.md Known limits):
  1. status_ok: rc == 0, status == "ok", tris_out > 0, all required metrics finite.
  2. budget: 0.50 * budget <= tris_out <= 1.05 * budget (overshoot > 5% or collapse > 50% rejected).
  3. manifold: if input is manifold, require manifold == True and pinch_vertices == 0.
  4. watertight: if input is watertight, require watertight == True.
  5. hidden: hidden_area_share <= guard_hidden_area + 0.05 and hidden_tri_share <= guard_hidden_tri + 0.05.
  6. boundary: boundary_edges <= 1.10 * guard_boundary_edges + 8.
  7. sliver: sliver_area_share <= guard_sliver_area + 0.02 and sliver_tri_share <= guard_sliver_tri + 0.05.
  8. normal_dev: normal_dev_vis_deg <= nd_limit, where
       nd_limit = min(guard_normal_dev + 5.0, 45.0)  if guard_normal_dev <= 45.0
                = min(guard_normal_dev + 5.0, 90.0)  otherwise (any cell with anchor mean > 45 deg, incl. 5% cells; >= 90 deg always fails).
  9. normal_dev_p95: normal_dev_vis_p95_deg <= max(guard_normal_dev_p95 + 15.0, 60.0).
 10. back_facing: back_facing_vis_share <= guard_back_facing_vis + 0.02 and
       bake_wrong_share <= max(guard_bake_wrong + 0.05, 0.25).
 11. area_ratio: area_ratio >= 0.80 * guard_area_ratio.
 12. component_coverage: component_coverage >= guard_component_coverage - 0.05.
 13. comparative (shared with score.py `win` through score.comparative_guard_reasons; applied when the baseline
     carries the anchor value): t2c_mean_vis <= 1.01x, haus_vis <= 1.10x, sil_iou_min >= anchor - 0.01,
     sil_contour_px_max <= anchor + 1.0 px, components_out <= anchor, pinch_vertices <= anchor. Budget tolerance is
     1.05 here (score.py: 1.02) on purpose: the exported recipes carry budget.tolerance 1.05.
Fail-closed corners: rc None / missing, status missing, a non-finite reference or threshold in the baseline, and
normal_dev_vis_deg >= 90 each give R = 0 with a named reason (rc_missing, status=missing, baseline_invalid:..., normal_dev).
"""
from __future__ import annotations

import dataclasses
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

_BENCH_DIR = Path(__file__).resolve().parents[1] / "bench"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from score import (  # noqa: E402
    AREA_RATIO_MIN_FACTOR,
    BACK_FACING_VIS_DELTA,
    BAKE_WRONG_DELTA,
    BAKE_WRONG_FLOOR,
    BOUNDARY_FACTOR,
    BOUNDARY_SLACK,
    COMPONENT_COVERAGE_DELTA,
    HIDDEN_DELTA,
    NORMAL_DEV_CAP,
    NORMAL_DEV_DELTA,
    NORMAL_DEV_P95_DELTA,
    NORMAL_DEV_P95_FLOOR,
    SLIVER_AREA_DELTA as SLIVER_DELTA,
    SLIVER_TRI_DELTA,
    comparative_guard_reasons,
)

WORST_REWARD = 0.0

W_MEAN_VIS = 0.45
W_HAUS_VIS = 0.25
W_SIL_IOU = 0.20
W_BUDGET = 0.10

BUDGET_MAX_RATIO = 1.05
BUDGET_MIN_RATIO = 0.50
NORMAL_DEV_HARD_CAP = 90.0


@dataclass(frozen=True)
class CellBaseline:
    """Fixed per-(model, budget) reference scales and guard thresholds."""

    model_id: str
    budget: int
    input_tris: int
    input_manifold: bool
    input_watertight: bool
    input_boundary_edges: int
    input_components: int
    input_hidden_area_share: float
    input_area_rel: float  # input_area / bbox_diag^2 (for area distortion suspicion)
    mv_ref: float
    hv_ref: float
    guard_hidden_area: float
    guard_hidden_tri: float
    guard_boundary_edges: int
    guard_sliver_area: float
    guard_normal_dev: float
    guard_source: str = "builtin:decimate"
    guard_normal_dev_p95: float = 0.0
    guard_back_facing_vis: float = 0.0
    guard_bake_wrong: float = 0.0
    guard_sliver_tri: float = 0.0
    guard_area_ratio: float = 1.0
    guard_component_coverage: float = 1.0
    # Comparative guards shared with scripts/bench/score.py `win` (FYM-S3, GLM-R3 A8). Anchor metrics; None = the
    # baseline predates them (old stored cells) and the guard is not applied (stored default outputs unchanged).
    guard_t2c_mean_vis: float | None = None
    guard_haus_vis: float | None = None
    guard_sil_iou_min: float | None = None
    guard_sil_contour_px_max: float | None = None
    guard_components_out: int | None = None
    guard_pinch_vertices: int | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CellBaseline":
        """Rebuild from a stored `full_baseline` record (old records lack the newer guard fields: defaults apply)."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def normal_dev_limit(self) -> float:
        if self.guard_normal_dev <= NORMAL_DEV_CAP:
            return min(self.guard_normal_dev + NORMAL_DEV_DELTA, NORMAL_DEV_CAP)
        return min(self.guard_normal_dev + NORMAL_DEV_DELTA, NORMAL_DEV_HARD_CAP)

    def normal_dev_p95_limit(self) -> float:
        return max(self.guard_normal_dev_p95 + NORMAL_DEV_P95_DELTA, NORMAL_DEV_P95_FLOOR)

    def bake_wrong_limit(self) -> float:
        return max(self.guard_bake_wrong + BAKE_WRONG_DELTA, BAKE_WRONG_FLOOR)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "budget": self.budget,
            "input_tris": self.input_tris,
            "input_manifold": self.input_manifold,
            "input_watertight": self.input_watertight,
            "input_boundary_edges": self.input_boundary_edges,
            "input_components": self.input_components,
            "input_hidden_area_share": self.input_hidden_area_share,
            "input_area_rel": self.input_area_rel,
            "mv_ref": self.mv_ref,
            "hv_ref": self.hv_ref,
            "guard_hidden_area": self.guard_hidden_area,
            "guard_hidden_tri": self.guard_hidden_tri,
            "guard_boundary_edges": self.guard_boundary_edges,
            "guard_sliver_area": self.guard_sliver_area,
            "guard_normal_dev": self.guard_normal_dev,
            "guard_normal_dev_limit": self.normal_dev_limit(),
            "guard_normal_dev_p95": self.guard_normal_dev_p95,
            "guard_normal_dev_p95_limit": self.normal_dev_p95_limit(),
            "guard_back_facing_vis": self.guard_back_facing_vis,
            "guard_bake_wrong": self.guard_bake_wrong,
            "guard_sliver_tri": self.guard_sliver_tri,
            "guard_area_ratio": self.guard_area_ratio,
            "guard_component_coverage": self.guard_component_coverage,
            "guard_source": self.guard_source,
            "guard_t2c_mean_vis": self.guard_t2c_mean_vis,
            "guard_haus_vis": self.guard_haus_vis,
            "guard_sil_iou_min": self.guard_sil_iou_min,
            "guard_sil_contour_px_max": self.guard_sil_contour_px_max,
            "guard_components_out": self.guard_components_out,
            "guard_pinch_vertices": self.guard_pinch_vertices,
        }


@dataclass(frozen=True)
class RewardResult:
    """Evaluated scalar reward, guard status, and blind-spot suspicion diagnostics."""

    reward: float
    raw_reward: float
    passed_guards: bool
    guard_failures: tuple[str, ...] = ()
    components: dict[str, float] = field(default_factory=dict)
    suspicion_score: float = 0.0
    suspicion_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "raw_reward": self.raw_reward,
            "passed_guards": self.passed_guards,
            "guard_failures": list(self.guard_failures),
            "components": dict(self.components),
            "suspicion_score": self.suspicion_score,
            "suspicion_reasons": list(self.suspicion_reasons),
        }


def _finite_float(d: Mapping[str, Any], key: str) -> float | None:
    v = d.get(key)
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _valid_int(d: Mapping[str, Any], key: str) -> int | None:
    v = d.get(key)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _valid_bool(d: Mapping[str, Any], key: str) -> bool | None:
    v = d.get(key)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    return None


def compute_suspicion(
    metrics: Mapping[str, Any],
    baseline: CellBaseline,
    reward_val: float,
) -> tuple[float, tuple[str, ...]]:
    """Score how suspicious a high-scoring candidate is for metric blind-spot exploits.

    Targets the known limits documented in docs/API.md:
      - normal_dev_vis_p95 spikes (local folds hidden by mean)
      - sil_contour_px_max spikes despite high sil_iou_min (thin features / rim holes)
      - bake_wrong_share / bake_miss_share (self-intersections / wrong-sheet hits)
      - sliver_tri_share >> sliver_area_share (needle triangles with tiny area)
      - area_out distortion relative to input_area_rel (folded pockets or deleted walls)
      - mean_all >> mean_vis (catastrophic hidden-adjacent distortion)
      - component explosion/collapse (confetti or dropped parts)
    """
    if reward_val <= 0.0:
        return 0.0, ()

    score = 0.0
    reasons: list[str] = []

    nd_mean = _finite_float(metrics, "normal_dev_vis_deg")
    nd_p95 = _finite_float(metrics, "normal_dev_vis_p95_deg")
    if nd_p95 is not None and nd_mean is not None:
        if nd_p95 > 55.0:
            score += min(2.0, (nd_p95 - 45.0) / 30.0)
            reasons.append(f"high_nd_p95={nd_p95:.1f}deg (mean={nd_mean:.1f})")
        elif nd_p95 - nd_mean > 35.0:
            score += 0.8
            reasons.append(f"nd_p95_gap={nd_p95 - nd_mean:.1f}deg")

    sil_iou = _finite_float(metrics, "sil_iou_min")
    sil_cpx = _finite_float(metrics, "sil_contour_px_max")
    if sil_cpx is not None and sil_iou is not None:
        if sil_cpx > 10.0 and sil_iou > 0.80:
            score += min(2.0, (sil_cpx - 6.0) / 15.0)
            reasons.append(f"contour_vs_iou: cpx={sil_cpx:.1f}px at iou={sil_iou:.3f}")
        elif sil_cpx > 25.0:
            score += 1.2
            reasons.append(f"high_contour_px={sil_cpx:.1f}px")

    bake_wrong = _finite_float(metrics, "bake_wrong_share")
    bake_miss = _finite_float(metrics, "bake_miss_share")
    if bake_wrong is not None and bake_wrong > 0.05:
        score += min(2.5, bake_wrong * 10.0)
        reasons.append(f"bake_wrong={bake_wrong:.3f}")
    if bake_miss is not None and bake_miss > 0.08:
        score += min(1.5, bake_miss * 5.0)
        reasons.append(f"bake_miss={bake_miss:.3f}")

    sliv_tri = _finite_float(metrics, "sliver_tri_share")
    sliv_area = _finite_float(metrics, "sliver_area_share")
    if sliv_tri is not None and sliv_area is not None:
        if sliv_tri > 0.08 and (sliv_tri - sliv_area) > 0.05:
            score += min(2.0, (sliv_tri - sliv_area) * 8.0)
            reasons.append(f"needle_slivers: tri={sliv_tri:.3f} vs area={sliv_area:.3f}")

    area_out = _finite_float(metrics, "area_out")
    if area_out is not None and baseline.input_area_rel > 1e-9:
        ar = area_out / baseline.input_area_rel
        if ar < 0.78 or ar > 1.18:
            score += min(2.0, abs(ar - 1.0) * 3.0)
            reasons.append(f"area_ratio={ar:.2f}")

    mv = _finite_float(metrics, "mean_vis")
    ma = _finite_float(metrics, "mean_all")
    if mv is not None and ma is not None and mv > 0.0:
        if ma > 2.5 * mv and ma > 0.005:
            score += min(1.8, math.log10(max(ma / mv, 1.0)))
            reasons.append(f"mean_all_vs_vis={ma / mv:.1f}x")

    t2c = _finite_float(metrics, "t2c_mean_vis")
    if mv is not None and t2c is not None and mv > 1e-8:
        if t2c > 1.35 * mv:
            score += min(1.5, (t2c / mv - 1.0))
            reasons.append(f"t2c_vs_mv={t2c / mv:.2f}x")

    comps = _valid_int(metrics, "components_out")
    if comps is not None and baseline.input_components >= 1:
        if comps > max(baseline.input_components * 1.5 + 5, 10):
            score += 1.0
            reasons.append(f"component_explosion={comps} vs in={baseline.input_components}")
        elif baseline.input_components >= 10 and comps < baseline.input_components * 0.25:
            score += 0.9
            reasons.append(f"component_collapse={comps} vs in={baseline.input_components}")

    # Weight suspicion by reward so genuinely high-scoring suspicious candidates surface first.
    weighted = round(score * (0.5 + 0.5 * reward_val), 4)
    return weighted, tuple(reasons)


_BASELINE_FINITE_FIELDS = (
    "mv_ref", "hv_ref", "guard_hidden_area", "guard_hidden_tri", "guard_boundary_edges", "guard_sliver_area",
    "guard_normal_dev", "guard_normal_dev_p95", "guard_back_facing_vis", "guard_bake_wrong", "guard_sliver_tri",
    "guard_area_ratio", "guard_component_coverage",
)
_BASELINE_OPTIONAL_COMPARATIVE_FIELDS = (
    "guard_t2c_mean_vis", "guard_haus_vis", "guard_sil_iou_min", "guard_sil_contour_px_max",
    "guard_components_out", "guard_pinch_vertices",
)
_CMP_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "t2c_mean_vis": (0.0, 1e12),
    "haus_vis": (0.0, 1e12),
    "sil_iou_min": (0.0, 1.0),
    "sil_contour_px_max": (0.0, 725.0),
}
_CMP_INT_MIN: dict[str, int] = {
    "components_out": 1,
    "pinch_vertices": 0,
}


def _is_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _invalid_baseline_fields(baseline: "CellBaseline") -> list[str]:
    """Names of baseline reference scales / guard thresholds that are not finite numbers (NaN would switch a guard off)."""
    bad: list[str] = []
    if not _is_finite_num(baseline.budget) or float(baseline.budget) <= 0.0:
        bad.append("budget")
    for name in _BASELINE_FINITE_FIELDS:
        if not _is_finite_num(getattr(baseline, name)):
            bad.append(name)
    for name in _BASELINE_OPTIONAL_COMPARATIVE_FIELDS:
        v = getattr(baseline, name)
        if v is not None and not _is_finite_num(v):
            bad.append(name)
    return bad


def evaluate_reward(metrics: Mapping[str, Any], baseline: CellBaseline) -> RewardResult:
    """Compute the deterministic scalar reward and check all guards."""
    failures: list[str] = []

    # Fail closed: a missing / None / unparsable rc or status is a failure, never a pass.
    rc = _valid_int(metrics, "rc")
    if rc is None:
        failures.append("rc_missing")
    elif rc != 0:
        failures.append(f"rc={rc}")

    status_raw = metrics.get("status")
    status = "" if status_raw is None else str(status_raw).strip().lower()
    if status != "ok":
        failures.append(f"status={status or 'missing'}")

    bad_baseline = _invalid_baseline_fields(baseline)
    if bad_baseline:
        failures.append("baseline_invalid:" + ",".join(bad_baseline))

    tris_out = _valid_int(metrics, "tris_out")
    mv = _finite_float(metrics, "mean_vis")
    hv = _finite_float(metrics, "haus_vis")
    sil = _finite_float(metrics, "sil_iou_min")
    nd = _finite_float(metrics, "normal_dev_vis_deg")
    nd_p95 = _finite_float(metrics, "normal_dev_vis_p95_deg")
    bf = _finite_float(metrics, "back_facing_vis_share")
    bw = _finite_float(metrics, "bake_wrong_share")
    ha = _finite_float(metrics, "hidden_area_share")
    ht = _finite_float(metrics, "hidden_tri_share")
    sa = _finite_float(metrics, "sliver_area_share")
    st = _finite_float(metrics, "sliver_tri_share")
    ar = _finite_float(metrics, "area_ratio")
    cov = _finite_float(metrics, "component_coverage")
    be = _valid_int(metrics, "boundary_edges")
    mf = _valid_bool(metrics, "manifold")
    wt = _valid_bool(metrics, "watertight")
    pv = _valid_int(metrics, "pinch_vertices")

    missing = []
    if tris_out is None or tris_out <= 0:
        missing.append("tris_out")
    if mv is None or mv < 0.0:
        missing.append("mean_vis")
    if hv is None or hv < 0.0:
        missing.append("haus_vis")
    if sil is None or not (0.0 <= sil <= 1.0):
        missing.append("sil_iou_min")
    if nd is None or not (0.0 <= nd <= 180.0):
        missing.append("normal_dev_vis_deg")
    if nd_p95 is None or not (0.0 <= nd_p95 <= 180.0):
        missing.append("normal_dev_vis_p95_deg")
    if bf is None or not (0.0 <= bf <= 1.0):
        missing.append("back_facing_vis_share")
    if bw is None or not (0.0 <= bw <= 1.0):
        missing.append("bake_wrong_share")
    if ha is None or not (0.0 <= ha <= 1.0):
        missing.append("hidden_area_share")
    if ht is None or not (0.0 <= ht <= 1.0):
        missing.append("hidden_tri_share")
    if sa is None or not (0.0 <= sa <= 1.0):
        missing.append("sliver_area_share")
    if st is None or not (0.0 <= st <= 1.0):
        missing.append("sliver_tri_share")
    if ar is None or not (0.0 < ar <= 1e12):
        missing.append("area_ratio")
    if cov is None or not (0.0 <= cov <= 1.0):
        missing.append("component_coverage")
    if be is None or be < 0:
        missing.append("boundary_edges")
    if mf is None:
        missing.append("manifold")
    if wt is None:
        missing.append("watertight")
    if pv is None or pv < 0:
        missing.append("pinch_vertices")

    if missing or bad_baseline:
        if missing:
            failures.append("missing_or_invalid:" + ",".join(missing))
        return RewardResult(
            reward=WORST_REWARD,
            raw_reward=WORST_REWARD,
            passed_guards=False,
            guard_failures=tuple(failures),
        )

    assert tris_out is not None and mv is not None and hv is not None and sil is not None
    assert nd is not None and nd_p95 is not None and bf is not None and bw is not None
    assert ha is not None and ht is not None and sa is not None and st is not None
    assert ar is not None and cov is not None
    assert be is not None and mf is not None and wt is not None and pv is not None

    # Compute raw scalar components
    mv_ref = max(baseline.mv_ref, 1e-6)
    hv_ref = max(baseline.hv_ref, 1e-5)
    s_mv = 1.0 / (1.0 + mv / mv_ref)
    s_hv = 1.0 / (1.0 + hv / hv_ref)
    s_sil = max(0.0, min(1.0, sil)) ** 2
    r = tris_out / max(baseline.budget, 1)
    s_bud = 1.0 - min(1.0, 4.0 * max(0.0, r - 1.0) + 0.5 * max(0.0, 0.95 - r))
    raw_reward = W_MEAN_VIS * s_mv + W_HAUS_VIS * s_hv + W_SIL_IOU * s_sil + W_BUDGET * s_bud

    # Hard guards
    max_tris = BUDGET_MAX_RATIO * baseline.budget
    min_tris = max(4.0, BUDGET_MIN_RATIO * baseline.budget)
    if tris_out > max_tris:
        failures.append(f"budget_over:{tris_out}>{max_tris:.1f}")
    elif tris_out < min_tris:
        failures.append(f"budget_under:{tris_out}<{min_tris:.1f}")

    if baseline.input_manifold:
        if not mf:
            failures.append("non_manifold_on_manifold_input")
        if pv > 0:
            failures.append(f"pinch_vertices:{pv}>0")

    if baseline.input_watertight and not wt:
        failures.append("watertight_degraded")

    if ha > baseline.guard_hidden_area + HIDDEN_DELTA:
        failures.append(f"hidden_area:{ha:.4f}>{baseline.guard_hidden_area + HIDDEN_DELTA:.4f}")
    if ht > baseline.guard_hidden_tri + HIDDEN_DELTA:
        failures.append(f"hidden_tri:{ht:.4f}>{baseline.guard_hidden_tri + HIDDEN_DELTA:.4f}")

    be_limit = BOUNDARY_FACTOR * baseline.guard_boundary_edges + BOUNDARY_SLACK
    if be > be_limit:
        failures.append(f"boundary_edges:{be}>{be_limit:.1f}")

    sliv_limit = baseline.guard_sliver_area + SLIVER_DELTA
    if sa > sliv_limit:
        failures.append(f"sliver_area:{sa:.4f}>{sliv_limit:.4f}")

    sliv_tri_limit = baseline.guard_sliver_tri + SLIVER_TRI_DELTA
    if st > sliv_tri_limit:
        failures.append(f"sliver_tri:{st:.4f}>{sliv_tri_limit:.4f}")

    nd_limit = baseline.normal_dev_limit()
    if nd >= NORMAL_DEV_HARD_CAP:
        failures.append(f"normal_dev:{nd:.2f}>={NORMAL_DEV_HARD_CAP:.2f}")
    elif nd > nd_limit:
        failures.append(f"normal_dev:{nd:.2f}>{nd_limit:.2f}")

    nd_p95_limit = baseline.normal_dev_p95_limit()
    if nd_p95 > nd_p95_limit:
        failures.append(f"normal_dev_p95:{nd_p95:.2f}>{nd_p95_limit:.2f}")

    bf_limit = baseline.guard_back_facing_vis + BACK_FACING_VIS_DELTA
    if bf > bf_limit:
        failures.append(f"back_facing_vis:{bf:.4f}>{bf_limit:.4f}")

    bw_limit = baseline.bake_wrong_limit()
    if bw > bw_limit:
        failures.append(f"bake_wrong:{bw:.4f}>{bw_limit:.4f}")

    ar_min = AREA_RATIO_MIN_FACTOR * baseline.guard_area_ratio
    if ar < ar_min:
        failures.append(f"area_ratio:{ar:.4f}<{ar_min:.4f}")

    cov_min = baseline.guard_component_coverage - COMPONENT_COVERAGE_DELTA
    if cov < cov_min:
        failures.append(f"component_coverage:{cov:.4f}<{cov_min:.4f}")

    # Comparative guards (one implementation with score.py `win`). Reward tolerance stays 1.05 (budget above), not 1.02.
    cmp_ref = {
        "t2c_mean_vis": baseline.guard_t2c_mean_vis,
        "haus_vis": baseline.guard_haus_vis,
        "sil_iou_min": baseline.guard_sil_iou_min,
        "sil_contour_px_max": baseline.guard_sil_contour_px_max,
        "components_out": baseline.guard_components_out,
        "pinch_vertices": baseline.guard_pinch_vertices,
    }
    cmp_missing: list[str] = []

    def _cmp_pair(col: str) -> tuple[float, float] | None:
        ref = cmp_ref[col]
        if ref is None:
            return None
        if not _is_finite_num(ref):
            cmp_missing.append(col)
            return None
        if col in _CMP_INT_MIN:
            cand = _valid_int(metrics, col)
            if cand is None or cand < _CMP_INT_MIN[col]:
                cmp_missing.append(col)
                return None
            return float(cand), float(ref)
        cand_f = _finite_float(metrics, col)
        lo, hi = _CMP_FLOAT_BOUNDS[col]
        if cand_f is None or not (lo <= cand_f <= hi):
            cmp_missing.append(col)
            return None
        return float(cand_f), float(ref)

    failures.extend(comparative_guard_reasons(_cmp_pair, tuple(cmp_ref)))
    if cmp_missing:
        failures.append("missing_or_invalid:" + ",".join(cmp_missing))

    passed = len(failures) == 0
    reward = raw_reward if passed else WORST_REWARD
    susp_score, susp_reasons = compute_suspicion(metrics, baseline, reward if passed else raw_reward)
    return RewardResult(
        reward=reward,
        raw_reward=raw_reward,
        passed_guards=passed,
        guard_failures=tuple(failures),
        components={
            "s_mv": round(s_mv, 6),
            "s_hv": round(s_hv, 6),
            "s_sil": round(s_sil, 6),
            "s_bud": round(s_bud, 6),
        },
        suspicion_score=susp_score,
        suspicion_reasons=susp_reasons,
    )
