"""Registry of all A1 rule cards, A2 rule cards, and Design B subdivision proxy metrics."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RuleSpec:
    name: str
    group: str        # "A1" | "A2" | "B_subd"
    direction: str    # "lower" | "higher"
    diff_eps: float   # minimum |val_a - val_b| to consider the rule as differing between A and B
    description: str


RULES: tuple[RuleSpec, ...] = (
    # Design A1 (mesh-only rule cards from FYM-TQ4)
    RuleSpec("R1_irregular_share", "A1", "lower", 0.01, "Share of interior vertices that are irregular"),
    RuleSpec("R2_high_valence_doublet", "A1", "lower", 0.002, "Share of quad interior vertices with valence >= 6 or <= 2"),
    RuleSpec("R3_nonquad_share", "A1", "lower", 0.01, "Share of faces that are not quads"),
    RuleSpec("R4_ngon_share", "A1", "lower", 0.001, "Share of faces with > 4 sides (n-gons)"),
    RuleSpec("R5_quad_squareness", "A1", "lower", 0.01, "Mean quad corner angle deviation from 90 deg"),
    RuleSpec("R6_quad_nonplanarity", "A1", "lower", 0.002, "Mean quad non-planarity / edge length"),
    RuleSpec("R7_poles_on_curvature", "A1", "lower", 0.02, "Share of irregular vertices on top-quartile angle defect"),
    RuleSpec("R8_open_loop_share", "A1", "lower", 0.02, "Share of interior edges not on closed quad loops"),
    RuleSpec("R9_doublet_share", "A1", "lower", 0.0002, "Share of interior vertices with valence 2 (doublets)"),
    # Design A2 (structural landmark / feature / curvature rule cards from FYM-TQ5)
    RuleSpec("A2_ring_loop_coverage", "A2", "higher", 0.05, "Fraction of detected ring landmarks covered by a closed quad loop"),
    RuleSpec("A2_feature_edge_flow", "A2", "higher", 0.02, "Fraction of feature-curve length lying on mesh edges vs crossed"),
    RuleSpec("A2_pole_high_curvature", "A2", "lower", 0.02, "Fraction of topological poles on high total-curvature (|H|+sqrt|K|)"),
    # Design B (one-step Catmull-Clark subdivision proxy from FYM-TQ5)
    RuleSpec("B_subd_mean_dev", "B_subd", "lower", 0.0005, "Mean 1-step Catmull-Clark deviation from reference / diag"),
    RuleSpec("B_subd_p95_dev", "B_subd", "lower", 0.001, "95th-percentile 1-step Catmull-Clark deviation / diag"),
    RuleSpec("B_subd_pinch_count", "B_subd", "lower", 1.0, "Count of pole-incident child quads shrinking >50%"),
    RuleSpec("B_subd_pinch_share", "B_subd", "lower", 0.01, "Share of pole-incident child quads shrinking >50%"),
)

RULE_BY_NAME: dict[str, RuleSpec] = {r.name: r for r in RULES}
RULE_NAMES: tuple[str, ...] = tuple(r.name for r in RULES)


def rule_pick(rule_name: str, val_a: Any, val_b: Any) -> str:
    """Return 'A', 'B', or 'tie' for one rule on pair values (val_a, val_b)."""
    spec = RULE_BY_NAME[rule_name]
    if val_a is None or val_b is None:
        return "tie"
    try:
        a = float(val_a)
        b = float(val_b)
    except (TypeError, ValueError):
        return "tie"
    if not (math.isfinite(a) and math.isfinite(b)):
        return "tie"
    if abs(a - b) < spec.diff_eps:
        return "tie"
    if spec.direction == "lower":
        return "A" if a < b else "B"
    return "A" if a > b else "B"
