#!/usr/bin/env python3
"""Benchmark scorer, CSV writer, and ROUTER_v02 §5.5 win rule with P1 cross-check guards (FYM-L2b).

Calls `fymesher bench-score` (falling back to `fymesher info` for `boundary_edges` only when an older
binary omits it from `bench-score` JSON) sequentially under `timeout` + `prlimit --as` + `/usr/bin/time -v`.
All output paths are validated through `scripts/bench/_safety.py`.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import signal
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _safety import UnsafeDest, check_output_dir, check_output_file, fresh, safe_file  # noqa: E402
from baselines.arms import (  # noqa: E402
    DEFAULT_MEM_BYTES,
    DEFAULT_TIMEOUT_S,
    UV_MARGIN_PX,
    UV_TEXTURE_SIZE,
    WRITTEN_RCS,
    install_sigterm_handler,
    python_version_error,
    run_bounded,
)

CSV_SCHEMA = "fymesher.bench_csv/1"
RUN_MANIFEST_SCHEMA = "fymesher.bench_run/1"
CSV_HEADER_LINE = f"# schema: {CSV_SCHEMA}".encode("ascii")
TIMING_COLUMNS = ("wall_s", "peak_kb")
_INT_MAX = 2**53  # exact IEEE-754 float64 integer range; prevents float() OverflowError on huge ints

# ROUTER_v02 §5.1 columns + status + P1 / M2 exploit-guard columns (t2c_mean_vis, back_facing_vis_share,
# hidden_area_share, sliver_area_share, sliver_tri_share, area_out, area_ratio, component_coverage, boundary_edges).
CSV_COLUMNS = [
    "set",
    "item",
    "shape_id",
    "labels",
    "provenance",
    "truth",
    "budget",
    "arm",
    "module_version",
    "rc",
    "status",
    "tris_out",
    "mean_vis",
    "t2c_mean_vis",
    "haus_vis",
    "mean_all",
    "haus_all",
    "normal_dev_vis_deg",
    "normal_dev_vis_p95_deg",
    "back_facing_vis_share",
    "sil_iou_mean",
    "sil_iou_min",
    "sil_contour_px_mean",
    "sil_contour_px_max",
    "hidden_tri_share",
    "hidden_area_share",
    "sliver_area_share",
    "sliver_tri_share",
    "area_out",
    "area_ratio",
    "component_coverage",
    "manifold",
    "watertight",
    "pinch_vertices",
    "components_out",
    "boundary_edges",
    "quad_share",
    "singularities",
    "bake_miss_share",
    "bake_wrong_share",
    "bake_normal_err_deg",
    "bake_calibrated",
    "claimed_vis_area_share",
    "false_claim_vis_area_share",
    "pred_err",
    "dev_out_p99",
    "dev_out_max",
    "dev_in_p99",
    "dev_in_max",
    "excess_out_max",
    "excess_in_max",
    "guard",
    "degrader_calibrated",
    # FYM-INT309 UV row (uv_score.py); empty on geometry rows. seconds / peak RSS are wall_s / peak_kb.
    "texture_size",
    "margin_px",
    "uv_set",
    "faces",
    "degenerate_faces",
    "uv_flipped",
    "uv_overlap_faces",
    "uv_overlap_texels",
    "uv_out_of_bounds",
    "islands",
    "mirrored_islands",
    "tiny_islands",
    "stretch_l2",
    "stretch_linf",
    "angle_dist_mean",
    "seam_len_rel",
    "packing",
    "texels_used",
    "density_p5",
    "density_spread",
    "min_gap_px",
    "orphaned_textures",
    "wall_s",
    "peak_kb",
]


def _as_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        try:
            f = float(v)
        except OverflowError:
            return None
        return f if math.isfinite(f) else None
    if not isinstance(v, str):
        return None
    s = v.strip()
    if not s or s.lower() in ("nan", "null", "none", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"):
        return None
    try:
        f = float(s)
    except (ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _safe_repr(v: Any) -> str:
    if isinstance(v, int) and abs(v) > _INT_MAX:
        return "<oversized int>"
    try:
        s = repr(v)
    except ValueError:
        return "<unrepresentable>"
    return s if len(s) <= 80 else s[:77] + "..."


def _as_int(v: Any) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if abs(v) <= _INT_MAX else None
    if not isinstance(v, str):
        return None
    s = v.strip()
    if not s:
        return None
    try:
        iv = int(s)
    except ValueError:
        return None
    return iv if abs(iv) <= _INT_MAX else None


def _as_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if not isinstance(v, str):
        return None
    s = v.strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def _fmt_cell(col: str, v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return "NaN"
        if v == 0.0:
            v = 0.0
        if col == "wall_s":
            return f"{v:.3f}"
        return repr(v)
    return str(v)


BASELINE_ARMS = ("qem", "vclust", "vc_ours")
# FYM-INT309: arms whose candidate is judged by its UVs. They have no triangle budget: their rows carry budget 0.
# There is NO UV win rule (the threshold is the owner's): `win` and `class_verdict` read the rows and never pass one.
UV_ARMS = ("uv", "uv-wrap")
UV_BASELINE_ARMS = ("uv",)
UV_NO_RULE = "no UV win rule (the threshold is the owner's)"
# directions of the UV columns (the FYM-CHK285 spec), for `best_comparator`
UV_LOWER_INT = ("uv_flipped", "uv_overlap_faces", "uv_overlap_texels", "uv_out_of_bounds", "islands",
                "mirrored_islands", "tiny_islands")
UV_LOWER_FLOAT = ("stretch_l2", "stretch_linf", "angle_dist_mean", "seam_len_rel", "density_spread")
UV_HIGHER = ("packing", "texels_used", "density_p5")
# conditions the spec table marks "(gate)": reported as reasons; `min_gap_px` is null with a single island
UV_ZERO_GATES = ("uv_flipped", "uv_overlap_faces", "uv_out_of_bounds", "mirrored_islands", "orphaned_textures")
UV_MIN_GAP_PX = 2.0
VALID_TRUTHS = ("input", "design", "generated-no-truth", "pro-lod")
GUARD_TRUTHS = ("design", "generated-no-truth")
VALID_GUARDS = ("", "pass", "fail", "uncalibrated")

# ROUTER_v02 §5.4 two-sided excess-deviation guard constants (fractions of `d`, matching metrics.rs):
DEV_GUARD_INJ_MULT = 1.5
DEV_GUARD_MIN_G = 0.005
DEV_GUARD_UNCAL_G = 0.01
DEV_GUARD_P99_DIV = 3.0

# Named guard thresholds (single definition imported by scripts/search/reward.py):
NORMAL_DEV_DELTA = 5.0  # mean visible normal deviation slack over baseline (deg; P1 guard)
NORMAL_DEV_CAP = 45.0  # absolute cap on mean visible normal deviation (deg; blocks inside-out / ribs)
HIDDEN_DELTA = 0.05  # max increase in hidden triangle / area share over baseline (blocks folded pockets)
SLIVER_AREA_DELTA = 0.02  # max increase in sliver area share over baseline (P1 guard)
BOUNDARY_FACTOR = 1.10  # allowed multiplicative boundary-edge growth over baseline (blocks rim holes)
BOUNDARY_SLACK = 8  # additive boundary-edge slack for small open rims
NORMAL_DEV_P95_DELTA = 15.0  # max p95 normal deviation increase over baseline (deg; blocks local fold spikes)
NORMAL_DEV_P95_FLOOR = 60.0  # floor on p95 normal deviation threshold for clean baselines (deg)
BACK_FACING_VIS_DELTA = 0.02  # max increase in visible input back-facing share (blocks folds / poke-through)
BAKE_WRONG_DELTA = 0.05  # max increase in wrong-sheet bake hit share (blocks thin-sheet QEM fold-overs)
BAKE_WRONG_FLOOR = 0.25  # floor on wrong-sheet bake limit so coarse multi-part baselines do not false-reject
SLIVER_TRI_DELTA = 0.05  # max increase in < 2 deg sliver triangle count share (blocks needle count inflation)
AREA_RATIO_MIN_FACTOR = 0.80  # min output/input area ratio as a share of baseline's ratio (blocks part deletion)
AREA_RATIO_MAX_FACTOR = 1.25  # max output/input visible & total area ratio (1 / 0.80; blocks visible/hidden area bloat)
ABS_HAUS_VIS_CAP = 0.12  # absolute haus_vis cap (fraction of truth bbox diag) when comparator is absent (GLM-R8 F3)
ABS_SIL_IOU_MIN_FLOOR = 0.65  # absolute worst-view silhouette IoU floor when comparator is absent (GLM-R8 F3)
# FYM-RT5 (audit D7 P3-5) comparator-absent self-checks, derived from the set-v1 cells only (scripts/router/README.md
# "FYM-RT5 guards"): honest v1 arms max back-facing delta 0.169; min haus/mean 5.63 among honest arms with nd > 15 deg.
ABS_BACK_FACING_DELTA = 0.20  # max increase of the visible back-facing share over the input (blocks partly flipped shells)
ABS_UNIFORM_ERR_ND_DEG = 15.0  # uniform-error check applies only above this mean visible normal deviation (deg)
ABS_UNIFORM_ERR_HAUS_MEAN = 5.0  # haus_vis / mean_vis below this = error spread evenly (vertex noise), not simplification
COMPONENT_COVERAGE_DELTA = 0.05  # max drop in visible-area-weighted component coverage below baseline (dropped parts)

# Columns the win rule compares; a comparator row with any of them null or out of domain is not a valid comparator.
# hidden_area_share stays in OPTIONAL_LOWER_BETTER for old CSVs (see `allow_missing_hidden_area`, default False).
FLOAT_LOWER_BETTER = (
    "mean_vis",
    "t2c_mean_vis",
    "haus_vis",
    "sil_contour_px_max",
    "normal_dev_vis_deg",
    "normal_dev_vis_p95_deg",
    "back_facing_vis_share",
    "bake_wrong_share",
    "hidden_tri_share",
    "sliver_area_share",
    "sliver_tri_share",
)
INT_LOWER_BETTER = ("pinch_vertices", "components_out", "boundary_edges")
LOWER_BETTER = FLOAT_LOWER_BETTER + INT_LOWER_BETTER
HIGHER_BETTER = ("sil_iou_min", "component_coverage")
CLOSEST_TO_ONE = ("area_ratio",)
BOOL_BETTER_TRUE = ("manifold", "watertight")
OPTIONAL_LOWER_BETTER = ("hidden_area_share",)


def area_ratio_visible(row: Mapping[str, Any], selfrow: Mapping[str, Any]) -> float | None:
    """FYM-MP1: output visible area / input visible area, from the scorer's own columns:
    `area_ratio * (1 - hidden_area_share(row)) / (1 - hidden_area_share(selfrow))`, `selfrow` = the input scored
    against itself. `area_ratio` compares with the TOTAL input area, so an output that correctly drops hidden
    interior (30 % of the input area on the flight helmet) fails it; this one does not. Dropping a VISIBLE part still
    lowers it (the output's visible area falls, its hidden share does not compensate). None when any of the three
    columns is missing / non-finite / out of range, or the input has no visible area: callers then fall back to
    the old total-area `area_ratio`, which stays unchanged."""
    def num(v: Any) -> float | None:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None
    ar, ho, hi = num(row.get("area_ratio")), num(row.get("hidden_area_share")), num(selfrow.get("hidden_area_share"))
    if ar is None or ho is None or hi is None or ar < 0 or not 0.0 <= ho <= 1.0 or not 0.0 <= hi < 1.0:
        return None
    return ar * (1.0 - ho) / (1.0 - hi)


def abs_shape_guard_reasons(row: Mapping[str, Any]) -> list[str]:
    """FYM-I3 (reconciling FYM-MP1v and FYM-RT3 / GLM-R8 F3): single input-anchored shape guard
    when no comparator anchors the guards (dropped comparator, static mode, --want quads).

    Fails closed when `haus_vis` or `sil_iou_min` is missing/non-finite, or when
    `haus_vis > ABS_HAUS_VIS_CAP` (0.12) OR `sil_iou_min < ABS_SIL_IOU_MIN_FLOOR` (0.65).
    """
    out: list[str] = []
    hv = _as_float(row.get("haus_vis"))
    if hv is None:
        out.append("haus_vis missing")
    elif hv > ABS_HAUS_VIS_CAP:
        out.append(f"haus_vis {hv:.4f} > {ABS_HAUS_VIS_CAP}")
    sil = _as_float(row.get("sil_iou_min"))
    if sil is None:
        out.append("sil_iou_min missing")
    elif sil < ABS_SIL_IOU_MIN_FLOOR:
        out.append(f"sil_iou_min {sil:.4f} < {ABS_SIL_IOU_MIN_FLOOR}")
    return out


def abs_selfcheck_guard_reasons(row: Mapping[str, Any], selfrow: Mapping[str, Any]) -> list[str]:
    """FYM-RT5 (audit D7 P3-5): two self-checks for when no comparator anchors the guards (static `--no-arbiter`,
    `--want quads`, dropped comparator), next to `abs_shape_guard_reasons`:

    - back-facing: `back_facing_vis_share - input's > ABS_BACK_FACING_DELTA` (0.20): a partly flipped shell;
    - uniform error: `normal_dev_vis_deg > ABS_UNIFORM_ERR_ND_DEG` (15) AND `haus_vis < ABS_UNIFORM_ERR_HAUS_MEAN
      (5) * mean_vis`: simplification concentrates its error where features were removed (worst >= 5.6 x mean on
      every honest v1 arm with nd > 15 deg), vertex noise spreads it evenly (2 %-of-bbox noise: 4.1 to 6.4 x).
    A missing column skips its check (the usable-row and shape guards already fail closed on mean_vis / haus_vis)."""
    out: list[str] = []
    bf, bf_in = _as_float(row.get("back_facing_vis_share")), _as_float(selfrow.get("back_facing_vis_share"))
    if bf is not None and bf - (bf_in or 0.0) > ABS_BACK_FACING_DELTA:
        out.append(f"back_facing_vis_share {bf:.4f} > input {bf_in or 0.0:.4g} + {ABS_BACK_FACING_DELTA}")
    nd, hv, mv = (_as_float(row.get(c)) for c in ("normal_dev_vis_deg", "haus_vis", "mean_vis"))
    if nd is not None and hv is not None and mv is not None and nd > ABS_UNIFORM_ERR_ND_DEG \
            and hv < ABS_UNIFORM_ERR_HAUS_MEAN * mv:
        out.append(f"uniform error: haus_vis {hv:.4g} < {ABS_UNIFORM_ERR_HAUS_MEAN} * mean_vis {mv:.4g} "
                   f"with normal_dev_vis_deg {nd:.1f} > {ABS_UNIFORM_ERR_ND_DEG} (vertex noise)")
    return out


_INT_MIN: dict[str, int] = {
    "pinch_vertices": 0,
    "components_out": 1,
    "boundary_edges": 0,
}
_FLOAT_MAX: dict[str, float] = {
    "mean_vis": 1e12,
    "t2c_mean_vis": 1e12,
    "haus_vis": 1e12,
    "sil_iou_min": 1.0,
    "sil_contour_px_max": 725.0,  # 512x512 frame diagonal is 724.08 px
    "hidden_tri_share": 1.0,
    "hidden_area_share": 1.0,
    "sliver_area_share": 1.0,
    "sliver_tri_share": 1.0,
    "normal_dev_vis_deg": 180.0,
    "normal_dev_vis_p95_deg": 180.0,
    "back_facing_vis_share": 1.0,
    "bake_wrong_share": 1.0,
    "area_ratio": 1e12,
    "component_coverage": 1.0,
}
_FLOAT_STRICT_POS = frozenset({"area_ratio"})


def _nonneg(v: Any, upper: float | None = None, *, strict_pos: bool = False) -> float | None:
    """Finite and >= 0 (or > 0 when strict_pos; and <= upper when given), else None."""
    f = _as_float(v)
    if f is None or (f <= 0.0 if strict_pos else f < 0.0):
        return None
    if upper is not None and f > upper:
        return None
    return f


def _col_metric(col: str, v: Any) -> int | float | None:
    """Parse a compared numeric column with its exact type (int vs float) and domain bounds."""
    if col in _INT_MIN:
        iv = _as_int(v)
        return iv if (iv is not None and _INT_MIN[col] <= iv <= _INT_MAX) else None
    return _nonneg(v, _FLOAT_MAX.get(col), strict_pos=(col in _FLOAT_STRICT_POS))


def _clean_id(v: Any) -> str | None:
    if not isinstance(v, str):
        return None
    s = v.strip()
    return s if s else None


def _clean_truth(v: Any) -> str | None:
    if not isinstance(v, str):
        return None
    s = v.strip().lower()
    return s if s in VALID_TRUTHS else None


def _clean_guard(v: Any) -> str | None:
    if v is None:
        return ""
    if not isinstance(v, str):
        return None
    s = v.strip().lower()
    return s if s in VALID_GUARDS else None


def _is_absent_cell(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "")


def _uv_metric(col: str, v: Any) -> int | float | None:
    if col in UV_LOWER_INT:
        iv = _as_int(v)
        return iv if iv is not None and iv >= 0 else None
    return _nonneg(v, 1e12)


def uv_row_reasons(row: Mapping[str, Any], comparator_row: Mapping[str, Any]) -> list[str]:
    """Why a UV row is not a win: unusable rows, identity mismatch, broken spec gates, and always `UV_NO_RULE`."""
    reasons = _valid_row(row)
    bad = _valid_row(comparator_row)
    if bad:
        reasons.append("comparator unusable: " + ", ".join(bad))
    for key in ("item", "set", "truth"):
        a, b = _clean_id(row.get(key)), _clean_id(comparator_row.get(key))
        if a is None or b is None or a != b:
            reasons.append(f"comparator {key} {_safe_repr(comparator_row.get(key))} != {_safe_repr(row.get(key))}")
    for col in UV_ZERO_GATES:
        v = _as_int(row.get(col))
        if v is not None and v > 0:
            reasons.append(f"{col} {v} > 0 (gate)")
    gap = _as_float(row.get("min_gap_px"))
    if gap is not None and gap < UV_MIN_GAP_PX:
        reasons.append(f"min_gap_px {gap:.3g} < {UV_MIN_GAP_PX:g} (gate)")
    return reasons + [UV_NO_RULE]


def _valid_row(r: Mapping[str, Any], budget_tolerance: float = 1.02) -> list[str]:
    """Why `r` is not a usable scored row (empty list = usable): rc in WRITTEN_RCS, status ok, budget > 0, 0 < tris_out <= cap."""
    bad: list[str] = []
    rc = _as_int(r.get("rc"))
    is_uv = _clean_id(r.get("arm")) in UV_ARMS or str(r.get("arm") or "").startswith("best_C(uv")
    if rc not in WRITTEN_RCS:
        bad.append(f"rc={rc if rc is not None else _safe_repr(r.get('rc'))} != 0")
    raw_status = r.get("status")
    status = raw_status.strip().lower() if isinstance(raw_status, str) else ""
    if status != "ok":
        bad.append(f"status={status or 'missing'}")
    budget = _as_int(r.get("budget"))
    tris_out = _as_int(r.get("tris_out"))
    if is_uv:
        bad.extend(f"{c} missing or invalid" for c in UV_LOWER_INT + UV_LOWER_FLOAT + UV_HIGHER
                   if _uv_metric(c, r.get(c)) is None)
    elif budget is None or budget <= 0:
        bad.append("budget missing, <= 0, or out of range")
    elif tris_out is None or tris_out <= 0:
        bad.append("tris_out missing, <= 0, or out of range")
    elif tris_out > budget_tolerance * budget:
        bad.append(f"tris_out {tris_out} > {budget_tolerance} * budget ({budget})")
    if _clean_guard(r.get("guard")) is None:
        bad.append(f"guard invalid ({_safe_repr(r.get('guard'))})")
    return bad


def best_comparator(
    rows: Sequence[Mapping[str, Any]],
    *,
    item: str,
    budget: int,
    set_name: str | None = None,
    arms: Sequence[str] = BASELINE_ARMS,
    budget_tolerance: float = 1.02,
) -> dict[str, Any] | None:
    """ROUTER_v02 §5.5 `best_C(b)`: the best baseline per item, budget and METRIC, as one composite row.

    Only usable rows count (rc 0, status ok, within 1.02 x budget, valid guard != fail, every compared column present
    and within domain); a failed, over-budget or malformed baseline row is skipped, never compared against. Refuses
    ambiguous pools spanning multiple sets or truth types. Lower-is-better columns take the minimum, `sil_iou_min` the
    maximum, `manifold` / `watertight` are true when any usable baseline is. `hidden_area_share` is the minimum over
    the rows that carry it (null when none does). Returns None when no baseline row is usable.
    """
    clean_item = _clean_id(item)
    clean_budget = _as_int(budget)
    uv = bool(arms) and all(a in UV_ARMS for a in arms)
    if clean_item is None or clean_budget is None or clean_budget < 0 or (clean_budget == 0) != uv:
        return None
    clean_want_set: str | None = None
    if set_name is not None:
        clean_want_set = _clean_id(set_name)
        if clean_want_set is None:
            return None
    want = set(arms)
    usable: list[Mapping[str, Any]] = []
    seen_sets: set[str | None] = set()
    seen_truths: set[str | None] = set()
    for r in rows:
        raw_arm = _clean_id(r.get("arm"))
        if raw_arm is None or raw_arm not in want:
            continue
        if _clean_id(r.get("item")) != clean_item or _as_int(r.get("budget")) != clean_budget:
            continue
        row_set = _clean_id(r.get("set"))
        if row_set is None:
            continue
        if clean_want_set is not None and row_set != clean_want_set:
            continue
        row_truth = _clean_truth(r.get("truth"))
        if row_truth is None:
            continue
        if _valid_row(r, budget_tolerance) or _clean_guard(r.get("guard")) == "fail":
            continue
        if uv:
            seen_sets.add(row_set)
            seen_truths.add(row_truth)
            usable.append(r)
            continue
        if any(_col_metric(c, r.get(c)) is None for c in LOWER_BETTER + HIGHER_BETTER + CLOSEST_TO_ONE):
            continue
        if any(_as_bool(r.get(c)) is None for c in BOOL_BETTER_TRUE):
            continue
        if any(not _is_absent_cell(r.get(c)) and _col_metric(c, r.get(c)) is None for c in OPTIONAL_LOWER_BETTER):
            continue
        seen_sets.add(row_set)
        seen_truths.add(row_truth)
        usable.append(r)
    if not usable or len(seen_sets) > 1 or len(seen_truths) > 1:
        return None
    only_set = next(iter(seen_sets))
    only_truth = next(iter(seen_truths))
    comp: dict[str, Any] = {
        "item": clean_item,
        "budget": clean_budget,
        "arm": "best_C(" + "+".join(sorted({str(r.get("arm")).strip() for r in usable})) + ")",
        "rc": 0,
        "status": "ok",
        "tris_out": max(_as_int(r.get("tris_out")) or 0 for r in usable),
    }
    if only_set is not None:
        comp["set"] = only_set
    if only_truth is not None:
        comp["truth"] = only_truth
    if uv:
        del comp["tris_out"]
        for c in UV_LOWER_INT + UV_LOWER_FLOAT:
            comp[c] = min(_uv_metric(c, r.get(c)) for r in usable)  # type: ignore[type-var]
        for c in UV_HIGHER:
            comp[c] = max(_uv_metric(c, r.get(c)) for r in usable)  # type: ignore[type-var]
        return comp
    for c in LOWER_BETTER:
        comp[c] = min(_col_metric(c, r.get(c)) for r in usable)  # type: ignore[type-var]
    for c in HIGHER_BETTER:
        comp[c] = max(_col_metric(c, r.get(c)) for r in usable)  # type: ignore[type-var]
    for c in CLOSEST_TO_ONE:
        vals_one = [float(_col_metric(c, r.get(c))) for r in usable]  # type: ignore[arg-type]
        comp[c] = min(vals_one, key=lambda x: (abs(x - 1.0), -x))
    for c in BOOL_BETTER_TRUE:
        comp[c] = any(_as_bool(r.get(c)) for r in usable)
    for c in OPTIONAL_LOWER_BETTER:
        vals = [_col_metric(c, r.get(c)) for r in usable if not _is_absent_cell(r.get(c))]
        comp[c] = min(vals) if vals else None  # type: ignore[type-var]
    return comp


_COMPARATIVE_GUARD_COLS = frozenset(
    {"t2c_mean_vis", "haus_vis", "sil_iou_min", "sil_contour_px_max", "pinch_vertices", "components_out"}
)


def comparative_guard_reasons(
    pair: Callable[[str], tuple[float, float] | None],
    cols: Sequence[str],
    *,
    t2c_ratio: float = 1.01,
    max_haus_ratio: float = 1.10,
    sil_iou_tol: float = 0.01,
    sil_contour_tol: float = 1.0,
) -> list[str]:
    """The candidate-vs-comparator guards that `win` and scripts/search/reward.py share (one implementation).

    `pair(col)` returns `(candidate, comparator)` or None when either value is unusable (the caller records that);
    only the columns named in `cols` are checked, in that order. Returns the violated-guard reasons.
    """
    out: list[str] = []
    for col in cols:
        if col not in _COMPARATIVE_GUARD_COLS:
            raise ValueError(f"unknown comparative guard column: {col!r}")
        p = pair(col)
        if p is None:
            continue
        c, k = p
        if isinstance(c, bool) or isinstance(k, bool) or not (math.isfinite(float(c)) and math.isfinite(float(k))):
            out.append(f"{col} non-finite or invalid")
            continue
        if col == "t2c_mean_vis" and c > t2c_ratio * k:
            out.append(f"t2c_mean_vis {c:.6g} > {t2c_ratio} * {k:.6g}")
        elif col == "haus_vis" and c > max_haus_ratio * k:
            out.append(f"haus_vis {c:.6g} > {max_haus_ratio} * {k:.6g}")
        elif col == "sil_iou_min" and c < k - sil_iou_tol:
            out.append(f"sil_iou_min {c:.4f} < {k - sil_iou_tol:.4f}")
        elif col == "sil_contour_px_max" and c > k + sil_contour_tol:
            out.append(f"sil_contour_px_max {c:.3f} > {k + sil_contour_tol:.3f}")
        elif col == "pinch_vertices" and c > k:
            out.append(f"pinch_vertices {int(c)} > {int(k)}")
        elif col == "components_out" and c > k:
            out.append(f"components_out {int(c)} > {int(k)}")
    return out


def read_delta_inj(log_path: Path | str | None) -> float | None:
    """Read `max_displacement_bound.total_rel` (fraction of `d`) from a `degrade.py` log JSON; None if absent/invalid."""
    if not log_path:
        return None
    p = Path(log_path)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        val = doc["max_displacement_bound"]["total_rel"]
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError):
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if (math.isfinite(f) and f >= 0.0) else None


def deviation_guard(
    row: Mapping[str, Any],
    unreg_row: Mapping[str, Any] | None,
    *,
    delta_inj: float | None = None,
    degrader_calibrated: bool | None = None,
    budget_tolerance: float = 1.02,
) -> dict[str, Any]:
    """ROUTER_v02 §5.4 two-sided excess-deviation guard of `row` relative to `unreg_row` at the same budget.

    Mirrors `fymesher_core::metrics::deviation_guard`:
    - `excess_* = dev_*(arm) - dev_*(unreg)` (signed; negative excess passes).
    - On `design` with finite `delta_inj >= 0`: `g = max(1.5 * delta_inj, 0.005)`, P99 excesses `<= g / 3`.
    - On `generated-no-truth` with `degrader_calibrated=True` and finite `delta_inj >= 0`: same formula.
    - On `generated-no-truth` with `degrader_calibrated` false/absent: checks `g = 0.01 d` (P99 `<= g / 3`);
      rows exceeding that return `guard="fail"`, rows within it return `guard="uncalibrated"` until L14 lands.
    - When `delta_inj` is absent on `design` or calibrated `generated-no-truth`, no threshold is invented:
      unusable rows / invalid `dev_*` return `guard="fail"`, otherwise `guard="uncalibrated"`.
    - On `input` / `pro-lod`, returns `guard=""` with `None` excesses and limits.
    """
    if delta_inj is not None:
        if isinstance(delta_inj, bool) or not isinstance(delta_inj, (int, float)):
            raise ValueError(f"delta_inj must be a finite non-negative number (got {_safe_repr(delta_inj)})")
        delta_inj = float(delta_inj)
        if not math.isfinite(delta_inj) or delta_inj < 0.0:
            raise ValueError(f"delta_inj must be a finite non-negative number (got {delta_inj})")
    if degrader_calibrated is not None and not isinstance(degrader_calibrated, bool):
        raise ValueError(f"degrader_calibrated must be bool or None (got {_safe_repr(degrader_calibrated)})")

    empty: dict[str, Any] = {
        "excess_out_p99": None,
        "excess_out_max": None,
        "excess_in_p99": None,
        "excess_in_max": None,
        "g": None,
        "p99_limit": None,
        "guard": "",
        "reasons": [],
    }
    truth = _clean_truth(row.get("truth"))
    if truth is None:
        return dict(empty, guard="fail", reasons=["truth missing or invalid"])
    if truth not in GUARD_TRUTHS:
        return empty

    cal = degrader_calibrated if degrader_calibrated is not None else _as_bool(row.get("degrader_calibrated"))
    if truth == "design":
        if delta_inj is not None:
            g: float | None = max(DEV_GUARD_INJ_MULT * delta_inj, DEV_GUARD_MIN_G)
            p99_lim: float | None = g / DEV_GUARD_P99_DIV
            force_uncal = False
        else:
            g, p99_lim, force_uncal = None, None, True
    else:  # generated-no-truth
        if cal is not True:
            g = DEV_GUARD_UNCAL_G
            p99_lim = g / DEV_GUARD_P99_DIV
            force_uncal = True
        elif delta_inj is not None:
            g = max(DEV_GUARD_INJ_MULT * delta_inj, DEV_GUARD_MIN_G)
            p99_lim = g / DEV_GUARD_P99_DIV
            force_uncal = False
        else:
            g, p99_lim, force_uncal = None, None, True

    if unreg_row is None:
        return dict(empty, g=g, p99_limit=p99_lim, guard="fail", reasons=["no usable unreg row"])

    reasons: list[str] = []
    bad_metric = False
    for r_bad in _valid_row(row, budget_tolerance):
        reasons.append(r_bad)
        bad_metric = True
    for u_bad in _valid_row(unreg_row, budget_tolerance):
        reasons.append(f"unreg unusable: {u_bad}")
        bad_metric = True
    if _as_int(row.get("budget")) != _as_int(unreg_row.get("budget")):
        reasons.append(f"unreg budget {_safe_repr(unreg_row.get('budget'))} != {_safe_repr(row.get('budget'))}")
        bad_metric = True
    for key in ("item", "set"):
        a, b = _clean_id(row.get(key)), _clean_id(unreg_row.get(key))
        if a is None or b is None or a != b:
            reasons.append(f"unreg {key} {_safe_repr(unreg_row.get(key))} != {_safe_repr(row.get(key))}")
            bad_metric = True
    ut = _clean_truth(unreg_row.get("truth"))
    if ut is None or ut != truth:
        reasons.append(f"unreg truth {_safe_repr(unreg_row.get('truth'))} != {_safe_repr(row.get('truth'))}")
        bad_metric = True

    excess: dict[str, float | None] = {}
    for ex_col, dev_col in (
        ("excess_out_max", "dev_out_max"),
        ("excess_in_max", "dev_in_max"),
        ("excess_out_p99", "dev_out_p99"),
        ("excess_in_p99", "dev_in_p99"),
    ):
        a = _nonneg(row.get(dev_col), 1e12)
        u = _nonneg(unreg_row.get(dev_col), 1e12)
        if a is None:
            reasons.append(f"{dev_col} missing, non-finite, or negative on candidate")
            bad_metric = True
        if u is None:
            reasons.append(f"{dev_col} missing, non-finite, or negative on unreg")
            bad_metric = True
        if a is not None and u is not None:
            diff = a - u
            if math.isfinite(diff):
                excess[ex_col] = diff
            else:
                excess[ex_col] = None
                reasons.append(f"{ex_col} is not finite")
                bad_metric = True
        else:
            excess[ex_col] = None

    if bad_metric:
        guard = "fail"
    elif g is not None and p99_lim is not None:
        for ex_col, lim in (
            ("excess_out_max", g),
            ("excess_in_max", g),
            ("excess_out_p99", p99_lim),
            ("excess_in_p99", p99_lim),
        ):
            val = excess[ex_col]
            if val is None or val > lim:
                reasons.append(f"{ex_col} {val:.6f} > {lim:.6f}" if val is not None else f"{ex_col} missing")
        if reasons:
            guard = "fail"
        elif force_uncal:
            reasons.append(f"degrader_calibrated is false on generated-no-truth (within uncalibrated g = {DEV_GUARD_UNCAL_G} d)")
            guard = "uncalibrated"
        else:
            guard = "pass"
    else:
        reasons.append(f"missing delta_inj for {truth} deviation guard")
        guard = "uncalibrated"

    return {
        "excess_out_p99": excess["excess_out_p99"],
        "excess_out_max": excess["excess_out_max"],
        "excess_in_p99": excess["excess_in_p99"],
        "excess_in_max": excess["excess_in_max"],
        "g": g,
        "p99_limit": p99_lim,
        "guard": guard,
        "reasons": reasons,
    }


def apply_deviation_guards(
    rows: Sequence[dict[str, Any]],
    unreg_by_arm: Mapping[str, str],
    *,
    delta_inj_by_item: Mapping[Any, float | None] | None = None,
    budget_tolerance: float = 1.02,
) -> None:
    """Populate `excess_out_max`, `excess_in_max`, and `guard` in place for paired `design` / `generated-no-truth` rows.

    Only rows whose `arm` is in `unreg_by_arm` and whose `truth` is in `GUARD_TRUTHS` are updated; all other rows
    stay untouched. A missing or ambiguous matching unreg row fails closed (`guard="fail"`, `excess_*=None`).
    """
    if not unreg_by_arm:
        return
    unreg_names = set(unreg_by_arm.values())
    index: dict[tuple[str, str, str, int, str], list[dict[str, Any]]] = {}
    for r in rows:
        arm = _clean_id(r.get("arm"))
        if arm not in unreg_names:
            continue
        sn, it, tr, bd = _clean_id(r.get("set")), _clean_id(r.get("item")), _clean_truth(r.get("truth")), _as_int(r.get("budget"))
        if sn is None or it is None or tr is None or bd is None:
            continue
        index.setdefault((sn, it, tr, bd, arm), []).append(r)

    di_map = delta_inj_by_item or {}
    for r in rows:
        arm = _clean_id(r.get("arm"))
        if arm is None or arm not in unreg_by_arm:
            continue
        tr = _clean_truth(r.get("truth"))
        if tr not in GUARD_TRUTHS:
            continue
        sn, it, bd = _clean_id(r.get("set")), _clean_id(r.get("item")), _as_int(r.get("budget"))
        unreg_arm = unreg_by_arm[arm]
        matches = index.get((sn, it, tr, bd, unreg_arm), []) if (sn is not None and it is not None and bd is not None) else []
        unreg_row = matches[0] if len(matches) == 1 else None
        if (sn, it) in di_map:
            di = di_map[(sn, it)]
        else:
            di = di_map.get(it) if it is not None else None
        res = deviation_guard(r, unreg_row, delta_inj=di, budget_tolerance=budget_tolerance)
        r["excess_out_max"] = res["excess_out_max"]
        r["excess_in_max"] = res["excess_in_max"]
        r["guard"] = res["guard"]


def win(
    row: Mapping[str, Any],
    comparator_row: Mapping[str, Any] | None,
    *,
    budget_tolerance: float = 1.02,
    win_ratio: float = 0.95,
    max_haus_ratio: float = 1.10,
    sil_iou_tol: float = 0.01,
    sil_contour_tol: float = 1.0,
    normal_dev_delta: float = NORMAL_DEV_DELTA,
    normal_dev_cap: float = NORMAL_DEV_CAP,
    normal_dev_p95_delta: float = NORMAL_DEV_P95_DELTA,
    normal_dev_p95_floor: float = NORMAL_DEV_P95_FLOOR,
    back_facing_vis_delta: float = BACK_FACING_VIS_DELTA,
    bake_wrong_delta: float = BAKE_WRONG_DELTA,
    bake_wrong_floor: float = BAKE_WRONG_FLOOR,
    hidden_delta: float = HIDDEN_DELTA,
    sliver_delta: float = SLIVER_AREA_DELTA,
    sliver_tri_delta: float = SLIVER_TRI_DELTA,
    area_ratio_min_factor: float = AREA_RATIO_MIN_FACTOR,
    component_coverage_delta: float = COMPONENT_COVERAGE_DELTA,
    boundary_factor: float = BOUNDARY_FACTOR,
    boundary_slack: int = BOUNDARY_SLACK,
    t2c_ratio: float = 1.01,
    allow_missing_hidden_area: bool = False,
    require_deviation_guard: bool = True,
) -> tuple[bool, list[str]]:
    """ROUTER_v02 §5.5 per-item, per-budget comparison with the P1 cross-check guards. FAIL-CLOSED.

    Returns `(passed, reasons)`; `passed` is True iff `reasons` is empty. Accepts typed dicts or `csv.DictReader`
    rows. Every compared column must be present, properly typed (int for counts, bool for topology flags, finite float
    for distances/shares/angles) and within domain on BOTH rows: a null / NaN / negative / wrong-type value refuses
    the win instead of skipping its guard. The comparator must itself be a usable row (rc 0, status ok, within
    1.02 x budget, valid guard != fail) of the same item, set, truth and budget; pick it with `best_comparator`
    (§5.5 best_C, per metric). `allow_missing_hidden_area=True` lets a row pair where NEITHER side carries
    `hidden_area_share` through the hidden-area guard only (old CSVs written before FYM-L2c also lack
    `sliver_area_share`, which has no such switch, so they still never win); by default that refuses.
    `require_deviation_guard=True` (§5.5 rule 7) refuses any `design` / `generated-no-truth` row whose
    `guard` is not `pass` (the 5.4 guard is not evaluated yet: `uncalibrated` or empty is not a pass).
    """
    reasons: list[str] = []
    if comparator_row is None:
        return False, ["no usable comparator row"]
    if _clean_id(row.get("arm")) in UV_ARMS:
        return False, uv_row_reasons(row, comparator_row)

    reasons.extend(_valid_row(row, budget_tolerance))
    comp_bad = _valid_row(comparator_row, budget_tolerance)
    if _clean_guard(comparator_row.get("guard")) == "fail":
        comp_bad.append("deviation guard failed")
    if comp_bad:
        reasons.append("comparator unusable: " + ", ".join(comp_bad))
    if _as_int(row.get("budget")) != _as_int(comparator_row.get("budget")):
        reasons.append(f"comparator budget {_safe_repr(comparator_row.get('budget'))} != {_safe_repr(row.get('budget'))}")
    for key in ("item", "set"):
        a, b = _clean_id(row.get(key)), _clean_id(comparator_row.get(key))
        if a is None or b is None or a != b:
            reasons.append(f"comparator {key} {_safe_repr(comparator_row.get(key))} != {_safe_repr(row.get(key))}")
    tc, tk = _clean_truth(row.get("truth")), _clean_truth(comparator_row.get("truth"))
    truth = tc or tk or ""
    if tc is None or tk is None or tc != tk:
        reasons.append(f"comparator truth {_safe_repr(comparator_row.get('truth'))} != {_safe_repr(row.get('truth'))}")

    def pair(col: str) -> tuple[float, float] | None:
        c = _col_metric(col, row.get(col))
        k = _col_metric(col, comparator_row.get(col))
        if c is None:
            reasons.append(f"{col} missing, invalid or out of range")
        if k is None:
            reasons.append(f"comparator {col} missing, invalid or out of range")
        return (float(c), float(k)) if (c is not None and k is not None) else None

    # Primary metric: mean_vis < 0.95 * comparator (§5.5 rule 3, per item).
    p = pair("mean_vis")
    if p is not None:
        if p[1] <= 0.0:
            reasons.append("comparator mean_vis <= 0")
        elif not (p[0] < win_ratio * p[1]):
            reasons.append(f"mean_vis ratio {p[0] / p[1]:.4f} >= {win_ratio}")

    # P1 cross-check t2c_mean_vis + §5.5 rule 5 "never much worse" (shared with scripts/search/reward.py).
    reasons.extend(
        comparative_guard_reasons(
            pair, ("t2c_mean_vis", "haus_vis", "sil_iou_min", "sil_contour_px_max"),
            t2c_ratio=t2c_ratio, max_haus_ratio=max_haus_ratio, sil_iou_tol=sil_iou_tol, sil_contour_tol=sil_contour_tol,
        )
    )

    # P1 cross-check: normal_dev_vis_deg <= min(comparator + 5, 45).
    p = pair("normal_dev_vis_deg")
    if p is not None:
        nd_limit = min(p[1] + normal_dev_delta, normal_dev_cap)
        if p[0] > nd_limit:
            reasons.append(f"normal_dev_vis_deg {p[0]:.3f} > {nd_limit:.3f}")

    # M2 exploit guard: p95 visible normal deviation <= max(comparator + 15, 60) deg.
    p = pair("normal_dev_vis_p95_deg")
    if p is not None:
        p95_limit = max(p[1] + normal_dev_p95_delta, normal_dev_p95_floor)
        if p[0] > p95_limit:
            reasons.append(f"normal_dev_vis_p95_deg {p[0]:.3f} > {p95_limit:.3f}")

    # M2 exploit guard: visible input back-facing share <= comparator + 0.02.
    p = pair("back_facing_vis_share")
    if p is not None and p[0] > p[1] + back_facing_vis_delta:
        reasons.append(f"back_facing_vis_share {p[0]:.4f} > {p[1] + back_facing_vis_delta:.4f}")

    # M2 exploit guard: wrong-sheet bake hit share <= max(comparator + 0.05, 0.25).
    p = pair("bake_wrong_share")
    if p is not None:
        bw_limit = max(p[1] + bake_wrong_delta, bake_wrong_floor)
        if p[0] > bw_limit:
            reasons.append(f"bake_wrong_share {p[0]:.4f} > {bw_limit:.4f}")

    # P1 cross-check: hidden_tri_share and hidden_area_share <= comparator + 0.05.
    p = pair("hidden_tri_share")
    if p is not None and p[0] > p[1] + hidden_delta:
        reasons.append(f"hidden_tri_share {p[0]:.4f} > {p[1] + hidden_delta:.4f}")
    ha_c, ha_k = row.get("hidden_area_share"), comparator_row.get("hidden_area_share")
    both_absent = _is_absent_cell(ha_c) and _is_absent_cell(ha_k)
    if not (both_absent and allow_missing_hidden_area):
        p = pair("hidden_area_share")
        if p is not None and p[0] > p[1] + hidden_delta:
            reasons.append(f"hidden_area_share {p[0]:.4f} > {p[1] + hidden_delta:.4f}")

    # P1 cross-check + M2 exploit guard: sliver_area_share <= comp + 0.02 and sliver_tri_share <= comp + 0.05.
    p = pair("sliver_area_share")
    if p is not None and p[0] > p[1] + sliver_delta:
        reasons.append(f"sliver_area_share {p[0]:.4f} > {p[1] + sliver_delta:.4f}")
    p = pair("sliver_tri_share")
    if p is not None and p[0] > p[1] + sliver_tri_delta:
        reasons.append(f"sliver_tri_share {p[0]:.4f} > {p[1] + sliver_tri_delta:.4f}")

    # M2 exploit guard: area_ratio >= 0.80 * comp and component_coverage >= comp - 0.05.
    p = pair("area_ratio")
    if p is not None:
        ar_min = area_ratio_min_factor * p[1]
        if p[0] < ar_min:
            reasons.append(f"area_ratio {p[0]:.4f} < {ar_min:.4f}")
    p = pair("component_coverage")
    if p is not None:
        cov_min = p[1] - component_coverage_delta
        if p[0] < cov_min:
            reasons.append(f"component_coverage {p[0]:.4f} < {cov_min:.4f}")

    # §5.5 rule 6 + P1 cross-check: topology never worse.
    for col in ("manifold", "watertight"):
        c, k = _as_bool(row.get(col)), _as_bool(comparator_row.get(col))
        if c is None or k is None:
            reasons.append(f"{col} missing on {'candidate' if c is None else 'comparator'}")
        elif k and not c:
            reasons.append(f"{col} degraded")
    reasons.extend(comparative_guard_reasons(pair, ("pinch_vertices", "components_out")))
    p = pair("boundary_edges")
    if p is not None:
        be_limit = boundary_factor * p[1] + boundary_slack
        if p[0] > be_limit:
            reasons.append(f"boundary_edges {int(p[0])} > {be_limit:.2f}")

    # §5.4 / §5.5 rule 7: the deviation guard on design / generated-no-truth items.
    gc = _clean_guard(row.get("guard"))
    if gc == "fail":
        reasons.append("deviation guard failed")
    elif require_deviation_guard and (truth in GUARD_TRUTHS or gc == "uncalibrated") and gc != "pass":
        reasons.append(f"deviation guard not evaluated on truth={truth or 'uncalibrated'} (guard={gc or 'empty'})")

    return (len(reasons) == 0, reasons)


# ROUTER_v02 §5.5 class-level rules 1-4 and 8 (starting values of the spec; changing them is the owner's call).
CLASS_MIN_SHAPES = 40  # rule 1: distinct shapes
CLASS_COVERAGE_MEDIAN = 0.5  # rule 2: median claimed visible-area share over the shapes
CLASS_COVERAGE_FLOOR = 0.2  # rule 2: per-shape floor ...
CLASS_COVERAGE_FLOOR_SHARE = 0.80  # ... reached on at least this share of the shapes
CLASS_WIN_LOG = math.log(0.95)  # rule 3: a shape wins when score_s is below this
CLASS_TIE_LOG = math.log(1.01)  # rule 3: |score_s| below this is a tie (noise floor)
CLASS_WIN_SHARE = 0.70  # rule 3: share of ALL shapes (ties included) that must win
CLASS_ALPHA = 0.05  # rule 4: one-sided exact binomial sign test
CLASS_BOOTSTRAP = 10_000  # rule 4: resamples over shapes, seed 0
CLASS_SPEARMAN_MIN = 0.6  # rule 8


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman rank correlation with average ranks for ties; None below 3 points or on a constant input."""

    def ranks(vs: Sequence[float]) -> list[float]:
        order = sorted(range(len(vs)), key=vs.__getitem__)
        out = [0.0] * len(vs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vs[order[j + 1]] == vs[order[i]]:
                j += 1
            for k in order[i : j + 1]:
                out[k] = (i + j) / 2.0
            i = j + 1
        return out

    if len(xs) < 3:
        return None
    a, b = ranks(xs), ranks(ys)
    mean = (len(xs) - 1) / 2.0
    num = sum((x - mean) * (y - mean) for x, y in zip(a, b))
    den = math.sqrt(sum((x - mean) ** 2 for x in a) * sum((y - mean) ** 2 for y in b))
    return num / den if den > 0.0 else None


def _class_mean_vis(r: Mapping[str, Any]) -> tuple[float, str] | None:
    """`(mean_vis, truth)` of a usable row for the class rules, else None. Only the columns rule 3 reads are required:
    a baseline is never dropped for lacking a guard column, which would make the comparison easier."""
    mv, truth = _col_metric("mean_vis", r.get("mean_vis")), _clean_truth(r.get("truth"))
    if _valid_row(r) or _clean_guard(r.get("guard")) == "fail" or truth is None or mv is None:
        return None
    return float(mv), truth


def class_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    without: str | None = None,
    comparators: Sequence[str] = BASELINE_ARMS,
    alpha: float = CLASS_ALPHA,
) -> dict[str, Any]:
    """ROUTER_v02 §5.5 rules 1-4 and 8 for `arm` (R+M) on the scored rows of ONE class. FAIL-CLOSED.

    `rows` holds every arm's rows of the class's items. Per cell `(set, item, budget)`,
    `r = mean_vis(arm) / min(mean_vis(without), mean_vis(best_C))`; per `shape_id`, `score_s = median(log r)`.
    A cell where the arm or a required comparator is absent, unusable or unguarded makes its whole shape a
    loss (`score_s = +inf`), never a skip. Returns a dict with `verdict` in `pass` / `fail` /
    `insufficient evidence` (fewer than 40 distinct shapes), `reasons` and the numbers behind them.
    Rules 5-7 (never much worse, topology, the class-level guard) are NOT evaluated here.
    """
    if arm in comparators or arm == without:
        raise ValueError(f"arm {arm!r} cannot be its own comparator")
    wanted = {arm, *comparators} | ({without} if without else set())
    cells: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    anonymous = 0
    for r in rows:
        if _clean_id(r.get("arm")) not in wanted:
            continue
        key = (_clean_id(r.get("set")), _clean_id(r.get("item")), _as_int(r.get("budget")))
        if None in key:
            anonymous += 1
            continue
        cells.setdefault(key, []).append(r)  # type: ignore[arg-type]

    logs: dict[str, list[float]] = {}
    covers: dict[str, list[float]] = {}
    preds: list[float | None] = []
    hauses: list[float | None] = []
    unscored = 0
    for (set_name, item, budget), group in sorted(cells.items()):
        shapes = {_clean_id(r.get("shape_id")) for r in group}
        shape = next(iter(shapes)) if len(shapes) == 1 else None
        if shape is None:
            anonymous += 1
            continue
        mine = [r for r in group if _clean_id(r.get("arm")) == arm]
        row = mine[0] if len(mine) == 1 else None
        cover = _nonneg(row.get("claimed_vis_area_share"), 1.0) if row is not None else None
        covers.setdefault(shape, []).append(0.0 if cover is None else cover)

        sides = [tuple(comparators)] + ([(without,)] if without else [])
        found = [[v for r in group if _clean_id(r.get("arm")) in side and (v := _class_mean_vis(r)) is not None]
                 for side in sides]
        score_cell = math.inf
        mine_mv = _class_mean_vis(row) if row is not None else None
        if mine_mv is not None and all(found):
            truth, guard = _clean_truth(row.get("truth")), _clean_guard(row.get("guard"))  # type: ignore[union-attr]
            base_mv, base_truths = min(v for f in found for v, _ in f), {t for f in found for _, t in f}
            guarded = guard == "pass" or (truth not in GUARD_TRUTHS and guard != "uncalibrated")
            # mean_vis 0 (exact) has no log ratio: the cell stays a loss, as in `win()`.
            if base_truths == {truth} == {mine_mv[1]} and guarded and mine_mv[0] > 0.0 and base_mv > 0.0:
                score_cell = math.log(mine_mv[0]) - math.log(base_mv)
        logs.setdefault(shape, []).append(score_cell)
        if math.isfinite(score_cell):
            preds.append(_nonneg(row.get("pred_err")))  # type: ignore[union-attr]
            hauses.append(_nonneg(row.get("haus_vis")))  # type: ignore[union-attr]
        else:
            unscored += 1

    n = len(logs)
    # One unscorable variant loses the shape: rule 5 is not evaluated here, so a median must not hide a failure.
    scores = [math.inf if math.inf in logs[s] else statistics.median(logs[s]) for s in sorted(logs)]
    cover_by_shape = [min(covers[s]) for s in sorted(logs)]
    ties = sum(1 for s in scores if abs(s) < CLASS_TIE_LOG)
    wins = sum(1 for s in scores if s < CLASS_WIN_LOG)
    nontied = n - ties
    sign_p = sum(math.comb(nontied, k) for k in range(wins, nontied + 1)) / 2**nontied
    ci: tuple[float, float] | None = None
    if n:
        rng = random.Random(0)
        meds = sorted(statistics.median(rng.choices(scores, k=n)) for _ in range(CLASS_BOOTSTRAP))
        ci = (meds[int(0.025 * CLASS_BOOTSTRAP)], meds[math.ceil(0.975 * CLASS_BOOTSTRAP)])
    rho = None
    if preds and all(v is not None for v in preds + hauses):
        rho = _spearman(preds, hauses)  # type: ignore[arg-type]
    cov_median = statistics.median(cover_by_shape) if n else None
    cov_share = sum(1 for c in cover_by_shape if c >= CLASS_COVERAGE_FLOOR) / n if n else None
    win_share = wins / n if n else None

    reasons: list[str] = [UV_NO_RULE] if arm in UV_ARMS else []
    if n < CLASS_MIN_SHAPES:
        reasons.append(f"rule 1: {n} distinct shapes < {CLASS_MIN_SHAPES}")
    if anonymous:
        reasons.append(f"rule 1: {anonymous} rows / cells without set, item, budget or one shape_id")
    if cov_median is None or cov_median < CLASS_COVERAGE_MEDIAN or cov_share < CLASS_COVERAGE_FLOOR_SHARE:  # type: ignore[operator]
        reasons.append(f"rule 2: coverage median {cov_median} (need >= {CLASS_COVERAGE_MEDIAN}), "
                       f">= {CLASS_COVERAGE_FLOOR} on {cov_share} of shapes (need >= {CLASS_COVERAGE_FLOOR_SHARE})")
    if win_share is None or win_share < CLASS_WIN_SHARE:
        reasons.append(f"rule 3: win share {wins}/{n} < {CLASS_WIN_SHARE}")
    if not sign_p < alpha:
        reasons.append(f"rule 4: sign test p={sign_p:.4g} >= {alpha} ({wins} wins of {nontied} non-tied)")
    if ci is None or not ci[1] < 0.0:
        reasons.append(f"rule 4: bootstrap 95 % CI of the median score {ci} is not entirely below 0")
    if rho is None:
        reasons.append("rule 8: prediction check not computable (pred_err / haus_vis missing, constant or < 3 rows)")
    elif rho < CLASS_SPEARMAN_MIN:
        reasons.append(f"rule 8: prediction check Spearman {rho:.3f} < {CLASS_SPEARMAN_MIN}")

    short_by = max(0, CLASS_MIN_SHAPES - n)
    return {
        "verdict": "insufficient evidence" if short_by else ("fail" if reasons else "pass"),
        "reasons": reasons,
        "arm": arm,
        "without": without,
        "comparators": sorted({_clean_id(r.get("arm")) for g in cells.values() for r in g} & set(comparators)),
        "cells": len(cells),
        "unscored_cells": unscored,
        "shapes": n,
        "short_by": short_by,
        "wins": wins,
        "ties": ties,
        "win_share": win_share,
        "coverage_median": cov_median,
        "coverage_share": cov_share,
        "sign_p": sign_p,
        "median_score": statistics.median(scores) if n else None,
        "ci": ci,
        "spearman": rho,
    }


def format_class_line(name: str, v: Mapping[str, Any]) -> str:
    """One summary line for a `class_verdict` result."""

    def num(x: Any, spec: str = ".3f") -> str:
        return "n/a" if x is None else format(x, spec)

    ci = "n/a" if v["ci"] is None else f"[{v['ci'][0]:.3f},{v['ci'][1]:.3f}]"
    vs = "+".join(v["comparators"]) or "none"
    short = f" ({v['short_by']} short)" if v["short_by"] else ""
    return (
        f"class {name}: {v['arm']} vs {vs} (R-M={v['without'] or 'none'}) cells={v['cells']} "
        f"unscored={v['unscored_cells']} shapes={v['shapes']} coverage median={num(v['coverage_median'])} "
        f"floor share={num(v['coverage_share'])} win share={num(v['win_share'])} ({v['wins']} wins, {v['ties']} ties) "
        f"sign p={num(v['sign_p'], '.3g')} median CI95={ci} prediction rho={num(v['spearman'])} "
        f"-> {v['verdict'].upper()}{short} [rules 1-4, 8 only]"
    )


def rows_by_class(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """Group rows by every label in their `;`-separated `labels` cell, classes sorted."""
    out: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        labels = {t.strip() for t in str(r.get("labels") or "").split(";") if t.strip()}
        for label in labels or {"(unlabelled)"}:
            out.setdefault(label, []).append(r)
    return dict(sorted(out.items()))


def class_summary_lines(rows: Sequence[Mapping[str, Any]], *, arms: Sequence[str]) -> list[str]:
    """One line per class and non-baseline arm in `arms`, each judged against the baseline arms."""
    candidates = [a for a in dict.fromkeys(arms) if a not in BASELINE_ARMS + UV_BASELINE_ARMS]
    return [
        format_class_line(name, class_verdict(group, arm=a,
                                              comparators=UV_BASELINE_ARMS if a in UV_ARMS else BASELINE_ARMS))
        for name, group in rows_by_class(rows).items()
        for a in candidates
    ]


def _empty_row(entry: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {col: None for col in CSV_COLUMNS}
    for k in ("set", "item", "shape_id", "labels", "provenance", "truth", "budget", "arm", "module_version",
              "rc", "status", "degrader_calibrated", "wall_s", "peak_kb"):
        if k in entry:
            row[k] = entry[k]
    if row["truth"] in ("design", "generated-no-truth") and row["degrader_calibrated"] is False:
        row["guard"] = "uncalibrated"
    return row


def _probe_boundary_edges(
    candidate: Path,
    *,
    fymesher_bin: str,
    info_json_path: Path | None,
    time_file: Path,
    timeout_s: int,
    mem_bytes: int,
) -> tuple[int | None, int]:
    res = run_bounded([fymesher_bin, "info", str(candidate)], time_file, timeout_s=timeout_s, mem_bytes=mem_bytes)
    if info_json_path is not None:
        info_json_path.parent.mkdir(parents=True, exist_ok=True)
        fresh(info_json_path).write_text(res.stdout or json.dumps({"stderr": res.stderr[-2000:]}), encoding="utf-8")
    if res.rc != 0 or res.stdout_truncated:
        return None, res.rc if res.rc != 0 else 2
    try:
        doc = json.loads(res.stdout)
        val = doc["topology"]["boundary_edges"]
        iv = _as_int(val)
        return (iv, 0) if (iv is not None and iv >= 0) else (None, 2)
    except (ValueError, KeyError, TypeError):
        return None, 2


def _parse_delta_inj_value(val: Any, what: str = "delta_inj") -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{what} must be a finite non-negative number (got {_safe_repr(val)})")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{what} must be a finite non-negative number (got {f})")
    return f


def _check_unreg_by_arm(raw: Any, what: str = "unreg_by_arm") -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{what} must be a mapping of arm -> unreg_arm")
    out: dict[str, str] = {}
    for k, v in raw.items():
        arm = _clean_id(k)
        unreg_arm = _clean_id(v)
        if arm is None or unreg_arm is None:
            raise ValueError(f"{what} entries must map non-empty arm names (got {_safe_repr(k)}: {_safe_repr(v)})")
        out[arm] = unreg_arm
    return out


def _parse_unreg_arm_args(specs: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in specs or ():
        if "=" not in str(raw):
            raise ValueError(f"invalid --unreg-arm {_safe_repr(raw)} (expected ARM=UNREG)")
        left, right = str(raw).split("=", 1)
        arm, unreg_arm = _clean_id(left), _clean_id(right)
        if arm is None or unreg_arm is None:
            raise ValueError(f"invalid --unreg-arm {_safe_repr(raw)} (expected non-empty ARM=UNREG)")
        if arm in out and out[arm] != unreg_arm:
            raise ValueError(f"conflicting --unreg-arm for {arm!r}: {out[arm]!r} vs {unreg_arm!r}")
        out[arm] = unreg_arm
    return out


def _parse_delta_inj_map(raw: Any, what: str = "delta_inj_by_item") -> dict[Any, float | None]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{what} must be a mapping of item -> delta_inj")
    return {k: _parse_delta_inj_value(v, f"{what}[{_safe_repr(k)}]") for k, v in raw.items()}


def _entry_delta_inj(entry: Mapping[str, Any]) -> tuple[float | None, bool]:
    if "delta_inj" in entry and entry["delta_inj"] is not None:
        try:
            return _parse_delta_inj_value(entry["delta_inj"], "delta_inj"), True
        except ValueError:
            return None, False
    if entry.get("log"):
        return read_delta_inj(entry.get("log")), True
    return None, True


def _score_uv_entry(
    entry: Mapping[str, Any],
    row: dict[str, Any],
    ref_path: Path,
    cand_path: Path,
    *,
    out_root: Path,
    timeout_s: int,
    mem_bytes: int,
) -> dict[str, Any]:
    """The UV columns of a `UV_ARMS` entry, measured by `uv_score.py` in a bounded child (needs numpy + scipy)."""
    work_rel = tuple(entry.get("work_rel") or ("score", str(entry.get("item", "item")), str(entry.get("arm", "arm"))))
    score_time = safe_file(out_root, *work_rel, "score.time")
    score_json = safe_file(out_root, *work_rel, "score.json")
    cmd = [sys.executable, str(BENCH_DIR / "uv_score.py"), str(cand_path), "--reference", str(ref_path),
           "--texture-size", str(UV_TEXTURE_SIZE), "--margin-px", str(UV_MARGIN_PX)]
    res = run_bounded(cmd, score_time, timeout_s=timeout_s, mem_bytes=mem_bytes)
    score_json.parent.mkdir(parents=True, exist_ok=True)
    fresh(score_json).write_text(res.stdout or json.dumps({"stderr": res.stderr[-2000:]}), encoding="utf-8")
    row["guard"] = ""  # the deviation guard is about geometry, which a UV arm does not change
    try:
        doc = json.loads(res.stdout) if res.rc == 0 and not res.stdout_truncated else None
    except ValueError:
        doc = None
    if not isinstance(doc, dict):
        row["rc"] = res.rc or 2
        row["status"] = "score_timeout" if res.rc == 124 else "score_error"
        return row
    row.update({k: v for k, v in doc.items() if k in CSV_COLUMNS})
    return row


def score_entry(
    entry: Mapping[str, Any],
    *,
    fymesher_bin: str,
    out_root: Path,
    samples: int = 200_000,
    seed: int = 1,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_bytes: int = DEFAULT_MEM_BYTES,
    meta_out: dict[str, Any] | None = None,
    unreg: Path | str | None = None,
    delta_inj: float | None = None,
) -> dict[str, Any]:
    """Score one completed `(item, arm, budget)` entry via `fymesher bench-score` (with `fymesher info` fallback).

    Failed arms or broken candidates always yield a row with a status and never crash.
    """
    row = _empty_row(entry)
    arm_rc = _as_int(entry.get("rc"))
    arm_status = str(entry.get("status") or "").strip()
    cand_raw = entry.get("candidate")
    ref_raw = entry.get("reference")

    if arm_rc not in WRITTEN_RCS or arm_status != "ok" or not cand_raw or not ref_raw:
        if not row["status"] or (arm_rc not in WRITTEN_RCS and arm_status == "ok"):
            row["status"] = "arm_error" if arm_rc not in WRITTEN_RCS else "missing_output"
        return row

    cand_path = Path(cand_raw)
    ref_path = Path(ref_raw)
    if not cand_path.is_file():
        row["status"] = "missing_output"
        return row
    if not ref_path.is_file():
        row["rc"] = 2
        row["status"] = "missing_reference"
        return row

    if _clean_id(entry.get("arm")) in UV_ARMS:
        return _score_uv_entry(entry, row, ref_path, cand_path, out_root=out_root, timeout_s=timeout_s,
                               mem_bytes=mem_bytes)

    entry_truth = _clean_truth(entry.get("truth"))
    design_raw = entry.get("design")
    if design_raw and entry_truth == "generated-no-truth":
        row["rc"] = 2
        row["status"] = "truth_mismatch"
        row["guard"] = "fail"
        return row
    want_truth = "design" if design_raw else ("generated-no-truth" if entry_truth == "generated-no-truth" else "input")

    work_rel = tuple(entry.get("work_rel") or ("score", str(entry.get("item", "item")), str(entry.get("arm", "arm"))))
    score_time = safe_file(out_root, *work_rel, "score.time")
    score_json = safe_file(out_root, *work_rel, "score.json")
    info_time = safe_file(out_root, *work_rel, "info.time")
    info_json = safe_file(out_root, *work_rel, "info.json")

    cmd = [
        fymesher_bin,
        "bench-score",
        str(ref_path),
        str(cand_path),
        "--samples",
        str(int(samples)),
        "--seed",
        str(int(seed)),
        "--json",
    ]
    if design_raw:
        design_path = Path(design_raw)
        if not design_path.is_file():
            # Never fall back to scoring against the degraded reference while the row still says truth=design.
            row["rc"] = 2
            row["status"] = "missing_design"
            return row
        cmd.extend(["--design", str(design_path)])
    elif want_truth == "generated-no-truth":
        cmd.append("--generated-no-truth")

    unreg_raw = (unreg if unreg is not None else entry.get("unreg")) if want_truth in GUARD_TRUTHS else None
    if unreg_raw:
        unreg_path = Path(unreg_raw)
        if not unreg_path.is_file():
            row["rc"] = 2
            row["status"] = "missing_unreg"
            row["guard"] = "fail"
            return row
        if delta_inj is not None:
            try:
                di = _parse_delta_inj_value(delta_inj, "delta_inj")
            except ValueError:
                row["rc"] = 2
                row["status"] = "score_error"
                row["guard"] = "fail"
                return row
        else:
            di, di_ok = _entry_delta_inj(entry)
            if not di_ok:
                row["rc"] = 2
                row["status"] = "score_error"
                row["guard"] = "fail"
                return row
        cmd.extend(["--unreg", str(unreg_path)])
        if di is not None:
            cmd.extend(["--delta-inj", repr(di)])
        if entry.get("degrader_calibrated") is True:
            cmd.append("--degrader-calibrated")

    res = run_bounded(cmd, score_time, timeout_s=timeout_s, mem_bytes=mem_bytes)
    score_json.parent.mkdir(parents=True, exist_ok=True)
    fresh(score_json).write_text(res.stdout or json.dumps({"stderr": res.stderr[-2000:]}), encoding="utf-8")

    if res.rc != 0:
        row["rc"] = res.rc
        row["status"] = "score_timeout" if res.rc == 124 else "score_error"
        if unreg_raw:
            row["guard"] = "fail"
        return row
    if res.stdout_truncated:
        row["rc"] = 2
        row["status"] = "score_bad_json"
        if unreg_raw:
            row["guard"] = "fail"
        return row

    try:
        doc = json.loads(res.stdout)
    except ValueError:
        row["rc"] = 2
        row["status"] = "score_bad_json"
        if unreg_raw:
            row["guard"] = "fail"
        return row

    if str(doc.get("truth") or "") != want_truth:
        row["rc"] = 2
        row["status"] = "truth_mismatch"
        if unreg_raw:
            row["guard"] = "fail"
        return row

    bs_status = str(doc.get("status") or "ok")
    row["status"] = bs_status
    row["tris_out"] = _as_int(doc.get("tris_out"))
    if bs_status != "ok":
        if unreg_raw:
            row["guard"] = "fail"
        return row

    metrics = doc.get("metrics") or {}
    t2c = doc.get("truth_to_candidate") or {}

    for col in (
        "mean_vis",
        "haus_vis",
        "mean_all",
        "haus_all",
        "normal_dev_vis_deg",
        "normal_dev_vis_p95_deg",
        "back_facing_vis_share",
        "sil_iou_mean",
        "sil_iou_min",
        "sil_contour_px_mean",
        "sil_contour_px_max",
        "hidden_tri_share",
        "hidden_area_share",
        "sliver_area_share",
        "sliver_tri_share",
        "area_out",
        "area_ratio",
        "component_coverage",
        "manifold",
        "watertight",
        "pinch_vertices",
        "components_out",
        "bake_miss_share",
        "bake_wrong_share",
        "bake_normal_err_deg",
        "bake_calibrated",
        "dev_out_p99",
        "dev_out_max",
        "dev_in_p99",
        "dev_in_max",
    ):
        if col in metrics:
            row[col] = metrics[col]

    row["t2c_mean_vis"] = t2c.get("mean_vis")

    if unreg_raw:
        dg = doc.get("deviation_guard")
        unreg_status = doc.get("unreg_status")
        if not isinstance(dg, dict) or (unreg_status is not None and str(unreg_status) != "ok"):
            row["excess_out_max"] = None
            row["excess_in_max"] = None
            row["guard"] = "fail"
        else:
            ex_o = _as_float(dg.get("excess_out_max"))
            ex_i = _as_float(dg.get("excess_in_max"))
            g_val = _clean_guard(dg.get("guard"))
            row["excess_out_max"] = ex_o
            row["excess_in_max"] = ex_i
            if g_val not in ("pass", "fail", "uncalibrated") or (g_val == "pass" and (ex_o is None or ex_i is None)):
                row["guard"] = "fail"
            else:
                row["guard"] = g_val

    # Use boundary_edges from bench-score JSON (emitted since FYM-L2c); fall back to `fymesher info` for old binaries.
    if metrics.get("boundary_edges") is not None:
        if meta_out is not None:
            meta_out["boundary_edges_source"] = "bench-score"
        be_val = _as_int(metrics.get("boundary_edges"))
        if be_val is None or be_val < 0:
            # A malformed native value (negative, fractional, bool, non-numeric) is a broken bench-score row:
            # never kept, never silently re-measured with `fymesher info`.
            row["boundary_edges"] = None
            row["rc"] = 2
            row["status"] = "score_bad_json"
            if unreg_raw:
                row["guard"] = "fail"
            return row
        row["boundary_edges"] = be_val
    else:
        be_val, info_rc = _probe_boundary_edges(
            cand_path,
            fymesher_bin=fymesher_bin,
            info_json_path=info_json,
            time_file=info_time,
            timeout_s=timeout_s,
            mem_bytes=mem_bytes,
        )
        row["boundary_edges"] = be_val
        if meta_out is not None:
            meta_out["boundary_edges_source"] = "fymesher-info-fallback"
        if row["boundary_edges"] is None:
            row["rc"] = info_rc if info_rc != 0 else 2
            row["status"] = "info_timeout" if info_rc == 124 else "info_error"
            if unreg_raw:
                row["guard"] = "fail"

    return row


def _resolve_path(path: Path | str, what: str) -> Path:
    try:
        return Path(path).expanduser().resolve()
    except (RuntimeError, OSError) as e:
        raise UnsafeDest(f"unsafe {what} {str(path)[:200]!r}: cannot be resolved ({e})") from None


def _same_path(a: Path, b: Path) -> bool:
    if a == b:
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _is_harness_csv(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            first = fh.readline(256)
    except OSError:
        return False
    return first.rstrip(b"\r\n") == CSV_HEADER_LINE


def _is_harness_manifest(path: Path) -> bool:
    try:
        if path.stat().st_size > 64 * 1024 * 1024:
            return False
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("schema") == RUN_MANIFEST_SCHEMA


def _check_replaceable_csv(path: Path, what: str = "--out") -> None:
    """Refuse to unlink or overwrite an existing path unless it is a single-link harness CSV."""
    if path.is_symlink():
        raise UnsafeDest(f"unsafe {what} {path}: it is a symlink (not followed)")
    if not path.exists():
        return
    if not path.is_file() or path.stat().st_nlink > 1:
        raise UnsafeDest(f"unsafe {what} {path}: not a regular, single-link file")
    if not _is_harness_csv(path):
        raise UnsafeDest(
            f"unsafe {what} {path}: existing file is not a harness CSV "
            f"(first line is not '# schema: {CSV_SCHEMA}'); refusing to overwrite"
        )


def _check_replaceable_manifest(path: Path, what: str = "--out") -> None:
    """Refuse to unlink or overwrite an existing run_manifest.json unless it carries the harness schema key."""
    if path.is_symlink():
        raise UnsafeDest(f"unsafe {what} {path}: it is a symlink (not followed)")
    if not path.exists():
        return
    if not path.is_file() or path.stat().st_nlink > 1:
        raise UnsafeDest(f"unsafe {what} {path}: not a regular, single-link file")
    if not _is_harness_manifest(path):
        raise UnsafeDest(
            f"unsafe {what} {path}: existing file is not a harness run_manifest.json "
            f"(missing schema {RUN_MANIFEST_SCHEMA!r}); refusing to overwrite"
        )


def _entry_protected_paths(entries: Sequence[Mapping[str, Any]]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        for key in ("reference", "design", "candidate", "run_json", "unreg", "log"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                out.append((f"manifest entry {key}", Path(val)))
    return out


def _check_csv_not_protected(
    target: Path,
    *,
    what: str,
    out_root: Path,
    data_dir: Path | None = None,
    input_manifest: Path | None = None,
    protected_files: Sequence[tuple[str, Path]] = (),
) -> None:
    """Refuse a CSV target that collides with inputs or the run's own files (symlinks and '..' resolved). Pure."""
    resolved = _resolve_path(target, what)
    root = _resolve_path(out_root, what)
    if input_manifest is not None:
        im = _resolve_path(input_manifest, what)
        if _same_path(resolved, im):
            raise UnsafeDest(f"unsafe {what} {target}: equals the input manifest {im}")
    if data_dir is not None:
        dd = _resolve_path(data_dir, what)
        if resolved == dd or resolved.is_relative_to(dd):
            raise UnsafeDest(f"unsafe {what} {target}: resolves inside the read-only dataset directory {dd}")
    run_man = root / "run_manifest.json"
    run_man_partial = root / "run_manifest.json.partial"
    if _same_path(resolved, run_man) or _same_path(resolved, run_man_partial):
        raise UnsafeDest(f"unsafe {what} {target}: equals the run manifest {run_man}")
    outputs_dir = _resolve_path(root / "outputs", what)
    if resolved == outputs_dir or resolved.is_relative_to(outputs_dir):
        raise UnsafeDest(f"unsafe {what} {target}: lies under the run outputs directory {outputs_dir}")
    for label, p in protected_files:
        rp = _resolve_path(p, what)
        if _same_path(resolved, rp):
            raise UnsafeDest(f"unsafe {what} {target}: equals {label} {rp}")


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    provenance: Sequence[tuple[str, str]] = (),
    out_root: Path | None = None,
) -> Path:
    """Write a deterministic CSV with `# key: value` provenance lines and `CSV_COLUMNS`."""
    target = _csv_target(path, out_root)
    partial = _partial_of(target, out_root)
    _check_replaceable_csv(target, "--out")
    _check_replaceable_csv(partial, "--out")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with fresh(partial).open("w", encoding="utf-8", newline="") as fh:
            fh.write(f"# schema: {CSV_SCHEMA}\n")
            for k, v in provenance:
                fh.write(f"# {k}: {v}\n")
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({c: _fmt_cell(c, r.get(c)) for c in CSV_COLUMNS})
        fresh(target)
        os.replace(partial, target)  # atomic: a reader sees the old file, no file, or the complete new one
    except BaseException:
        if partial != target and (partial.is_symlink() or partial.is_file()):
            partial.unlink(missing_ok=True)
        raise
    return target


def _csv_target(path: Path, out_root: Path | None, what: str = "--out") -> Path:
    """The checked CSV target (inside an accepted out_root via safe_file, else check_output_file). Pure."""
    p = Path(path).expanduser()
    if p.is_symlink():
        raise UnsafeDest(f"unsafe {what} {p}: it is a symlink (not followed)")
    if p.exists() and (not p.is_file() or p.stat().st_nlink > 1):
        raise UnsafeDest(f"unsafe {what} {p}: not a regular, single-link file")
    resolved = _resolve_path(p, what)
    if out_root is not None:
        root = _resolve_path(out_root, what)
        if resolved == root:
            raise UnsafeDest(f"unsafe {what} {p}: equals output directory {root}")
        if resolved.is_relative_to(root):
            return safe_file(root, *resolved.relative_to(root).parts)
    check_output_file(p, what)
    return resolved


def _partial_of(target: Path, out_root: Path | None, what: str = "--out") -> Path:
    return _csv_target(target.with_name(target.name + ".partial"), out_root, what=what)


def read_csv(path: Path) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Read a benchmark CSV written by `write_csv`, returning `(provenance, rows)`."""
    meta: list[tuple[str, str]] = []
    body: list[str] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            k, _, v = ln[1:].strip().partition(":")
            meta.append((k.strip(), v.strip()))
        elif ln.strip():
            body.append(ln)
    return meta, list(csv.DictReader(body))


def strip_timing_columns(csv_text: str) -> str:
    """Return CSV text with `wall_s` and `peak_kb` columns removed (for determinism checks)."""
    out_lines: list[str] = []
    body: list[str] = []
    for ln in csv_text.splitlines():
        if ln.startswith("#"):
            out_lines.append(ln)
        elif ln.strip():
            body.append(ln)
    if not body:
        return "\n".join(out_lines) + ("\n" if out_lines else "")
    reader = csv.DictReader(body)
    keep_cols = [c for c in (reader.fieldnames or []) if c not in TIMING_COLUMNS]
    buf = io.StringIO()
    for ln in out_lines:
        buf.write(ln + "\n")
    writer = csv.DictWriter(buf, fieldnames=keep_cols, lineterminator="\n")
    writer.writeheader()
    for row in reader:
        writer.writerow({c: row.get(c, "") for c in keep_cols})
    return buf.getvalue()


def score_run_dir(
    run_dir: Path,
    *,
    fymesher_bin: str,
    csv_out: Path | None = None,
    samples: int = 200_000,
    seed: int = 1,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_bytes: int = DEFAULT_MEM_BYTES,
    unreg_by_arm: Mapping[str, str] | None = None,
    delta_inj_by_item: Mapping[Any, float | None] | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    """Score every entry recorded in `<run_dir>/run_manifest.json` and write the CSV."""
    root = check_output_dir(run_dir, "--run-dir")
    manifest_path = safe_file(root, "run_manifest.json")
    target = _csv_target(csv_out if csv_out is not None else root / "scores.csv", root, what="--out")
    partial = _partial_of(target, root, what="--out")
    for p in (target, partial):
        _check_csv_not_protected(p, what="--out", out_root=root)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"missing {manifest_path} (run.py did not finish or --run-dir is not a completed run directory)"
        )
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{manifest_path}: expected a JSON object")
    entries = doc.get("entries", [])

    resolved_unreg_by_arm: dict[str, str] = {}
    if doc.get("unreg_by_arm") is not None:
        resolved_unreg_by_arm.update(_check_unreg_by_arm(doc["unreg_by_arm"], "run_manifest.unreg_by_arm"))
    explicit_unreg_by_arm = _check_unreg_by_arm(unreg_by_arm, "unreg_by_arm") if unreg_by_arm is not None else {}
    resolved_unreg_by_arm.update(explicit_unreg_by_arm)
    for entry in entries:
        if not isinstance(entry, Mapping) or "unreg_arm" not in entry or entry["unreg_arm"] is None:
            continue
        arm = _clean_id(entry.get("arm"))
        ua = _clean_id(entry["unreg_arm"])
        if arm is None or ua is None:
            raise ValueError(
                f"{manifest_path}: entry unreg_arm must pair non-empty arm names "
                f"(got {_safe_repr(entry.get('arm'))}: {_safe_repr(entry['unreg_arm'])})"
            )
        if arm in explicit_unreg_by_arm:
            continue
        if arm in resolved_unreg_by_arm and resolved_unreg_by_arm[arm] != ua:
            raise ValueError(
                f"{manifest_path}: conflicting unreg_arm for {arm!r}: {resolved_unreg_by_arm[arm]!r} vs {ua!r}"
            )
        resolved_unreg_by_arm[arm] = ua

    resolved_delta_inj: dict[Any, float | None] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        sn, it = _clean_id(entry.get("set")), _clean_id(entry.get("item"))
        if sn is None or it is None:
            continue
        di, di_ok = _entry_delta_inj(entry)
        if not di_ok or di is None:
            continue
        key = (sn, it)
        if key in resolved_delta_inj and resolved_delta_inj[key] != di:
            raise ValueError(
                f"{manifest_path}: conflicting delta_inj for {key!r}: {resolved_delta_inj[key]} vs {di}"
            )
        resolved_delta_inj[key] = di
    manifest_di_map = (
        _parse_delta_inj_map(doc["delta_inj_by_item"], "run_manifest.delta_inj_by_item")
        if doc.get("delta_inj_by_item") is not None
        else {}
    )
    resolved_delta_inj.update(manifest_di_map)
    explicit_di_map = (
        _parse_delta_inj_map(delta_inj_by_item, "delta_inj_by_item")
        if delta_inj_by_item is not None
        else {}
    )
    resolved_delta_inj.update(explicit_di_map)

    raw_data_dir = doc.get("data_dir")
    raw_in_manifest = doc.get("manifest")
    protected_files = _entry_protected_paths(entries)
    for p in (target, partial):
        _check_csv_not_protected(
            p,
            what="--out",
            out_root=root,
            data_dir=Path(raw_data_dir) if isinstance(raw_data_dir, str) and raw_data_dir else None,
            input_manifest=Path(raw_in_manifest) if isinstance(raw_in_manifest, str) and raw_in_manifest else None,
            protected_files=protected_files,
        )
    _check_replaceable_csv(target, "--out")
    _check_replaceable_csv(partial, "--out")
    for stale in (target, partial):
        if stale.exists():
            stale.unlink()

    unreg_names = set(resolved_unreg_by_arm.values())
    unreg_entries: dict[tuple[str, str, str, int, str], list[Mapping[str, Any]]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        arm = _clean_id(entry.get("arm"))
        if arm not in unreg_names:
            continue
        sn, it, tr, bd = (
            _clean_id(entry.get("set")),
            _clean_id(entry.get("item")),
            _clean_truth(entry.get("truth")),
            _as_int(entry.get("budget")),
        )
        if sn is None or it is None or tr is None or bd is None:
            continue
        unreg_entries.setdefault((sn, it, tr, bd, arm), []).append(entry)

    rows: list[dict[str, Any]] = []
    be_sources: set[str] = set()
    explicit_unreg_indices: set[int] = set()
    cli_failed_guard_indices: set[int] = set()
    for idx, entry in enumerate(entries):
        entry_meta: dict[str, Any] = {}
        sn, it, tr, bd, arm = (
            _clean_id(entry.get("set")),
            _clean_id(entry.get("item")),
            _clean_truth(entry.get("truth")),
            _as_int(entry.get("budget")),
            _clean_id(entry.get("arm")),
        )
        explicit_unreg = entry.get("unreg")
        paired_unreg: str | None = None
        if not explicit_unreg and arm in resolved_unreg_by_arm and tr in GUARD_TRUTHS:
            matches = (
                unreg_entries.get((sn, it, tr, bd, resolved_unreg_by_arm[arm]), [])
                if (sn is not None and it is not None and bd is not None)
                else []
            )
            if len(matches) == 1:
                ue = matches[0]
                if (
                    _as_int(ue.get("rc")) in WRITTEN_RCS
                    and str(ue.get("status") or "").strip() == "ok"
                    and ue.get("candidate")
                    and Path(ue["candidate"]).is_file()
                ):
                    paired_unreg = str(ue["candidate"])
        entry_di_override: float | None = None
        if (sn, it) in explicit_di_map:
            entry_di_override = explicit_di_map[(sn, it)]
        elif it is not None and it in explicit_di_map:
            entry_di_override = explicit_di_map[it]
        elif (sn, it) in manifest_di_map and ("delta_inj" not in entry or entry["delta_inj"] is None):
            entry_di_override = manifest_di_map[(sn, it)]
        elif it is not None and it in manifest_di_map and ("delta_inj" not in entry or entry["delta_inj"] is None):
            entry_di_override = manifest_di_map[it]
        elif ("delta_inj" not in entry or entry["delta_inj"] is None) and not entry.get("log"):
            entry_di_override = resolved_delta_inj.get((sn, it)) if (sn is not None and it is not None) else None
        row = score_entry(
            entry,
            fymesher_bin=fymesher_bin,
            out_root=root,
            samples=samples,
            seed=seed,
            timeout_s=timeout_s,
            mem_bytes=mem_bytes,
            meta_out=entry_meta,
            unreg=paired_unreg,
            delta_inj=entry_di_override,
        )
        if explicit_unreg and tr in GUARD_TRUTHS:
            explicit_unreg_indices.add(idx)
        elif paired_unreg and row.get("guard") == "fail":
            cli_failed_guard_indices.add(idx)
        rows.append(row)
        if "boundary_edges_source" in entry_meta:
            be_sources.add(entry_meta["boundary_edges_source"])

    saved_explicit = {
        idx: (rows[idx]["excess_out_max"], rows[idx]["excess_in_max"], rows[idx]["guard"])
        for idx in explicit_unreg_indices
    }
    apply_deviation_guards(rows, resolved_unreg_by_arm, delta_inj_by_item=resolved_delta_inj)
    for idx, (ex_o, ex_i, g_val) in saved_explicit.items():
        if not _valid_row(rows[idx]):
            rows[idx]["excess_out_max"], rows[idx]["excess_in_max"], rows[idx]["guard"] = ex_o, ex_i, g_val
        else:
            rows[idx]["excess_out_max"], rows[idx]["excess_in_max"], rows[idx]["guard"] = None, None, "fail"
    for idx in cli_failed_guard_indices:
        rows[idx]["guard"] = "fail"

    prov = [
        ("set", str(doc.get("set", ""))),
        ("arms", ",".join(doc.get("arms", []))),
        ("budgets", ",".join(str(b) for b in doc.get("budgets", []))),
        ("samples", str(int(samples))),
        ("seed", str(int(seed))),
    ]
    if doc.get("cli_version"):
        prov.append(("cli_version", str(doc["cli_version"])))
    if be_sources == {"bench-score"}:
        prov.append(("boundary_edges_source", "bench-score"))
    elif be_sources == {"fymesher-info-fallback"}:
        prov.append(("boundary_edges_source", "fymesher-info-fallback"))
    elif be_sources:
        prov.append(("boundary_edges_source", "+".join(sorted(be_sources))))
    written = write_csv(target, rows, provenance=prov, out_root=root)
    return written, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score benchmark run outputs with fymesher bench-score.")
    ap.add_argument("--run-dir", type=Path, required=True, help="output directory written by scripts/bench/run.py")
    ap.add_argument("--out", type=Path, default=None, help="CSV output path (default: <run-dir>/scores.csv)")
    ap.add_argument("--bin", dest="fymesher_bin", default=os.environ.get("FYMESHER_BIN", "fymesher"))
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--mem-bytes", type=int, default=DEFAULT_MEM_BYTES)
    ap.add_argument(
        "--unreg-arm",
        action="append",
        default=[],
        metavar="ARM=UNREG",
        help="pair a regularised arm with its unregularised arm for ROUTER_v02 §5.4 guard evaluation (repeatable)",
    )
    args = ap.parse_args(argv)
    too_old = python_version_error("score")
    if too_old:
        print(too_old, file=sys.stderr)
        return 2
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    install_sigterm_handler()
    try:
        cli_unreg_by_arm = _parse_unreg_arm_args(args.unreg_arm)
        written, rows = score_run_dir(
            args.run_dir,
            fymesher_bin=args.fymesher_bin,
            csv_out=args.out,
            samples=args.samples,
            seed=args.seed,
            timeout_s=args.timeout,
            mem_bytes=args.mem_bytes,
            unreg_by_arm=cli_unreg_by_arm or None,
        )
    except (UnsafeDest, OSError, ValueError) as e:
        print("score: " + " ".join(str(e).split()), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("score: interrupted; no CSV written", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
    ok = sum(1 for r in rows if r.get("rc") in WRITTEN_RCS and r.get("status") == "ok")
    print(f"score: {len(rows)} rows ({ok} ok) -> {written}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
