"""FYM-RD1 rate-distortion bookkeeping: the lower convex hull of (rate, distortion) points and the best point under a
total-bit budget. Distortion is "lower is better" here: pass -PSNR for PSNR, FLIP as is.

The operational RD curve of an arm is the lower convex hull of all its (rate, distortion) points: the points a
Lagrangian search min D + lambda R can reach for some lambda >= 0 (Shoham and Gersho 1988; the BaTex3 / Yang-Lee-Kuo
bit-allocation papers use the same hull). Points above the hull are never optimal for any lambda.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence


def lower_hull(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices of the points on the lower-left convex hull, sorted by rate.

    Only the decreasing part counts: a point with more rate and not less distortion than a hull point is dominated.
    Ties in rate keep the lowest distortion. Andrew's monotone chain on the lower side."""
    idx = sorted(range(len(points)), key=lambda i: (points[i][0], points[i][1]))
    # Pareto filter first: strictly decreasing distortion with increasing rate
    pareto: list[int] = []
    for i in idx:
        if not pareto or points[i][1] < points[pareto[-1]][1]:
            if pareto and points[i][0] == points[pareto[-1]][0]:
                continue
            pareto.append(i)
    hull: list[int] = []
    for i in pareto:
        while len(hull) >= 2:
            (x1, y1), (x2, y2), (x3, y3) = points[hull[-2]], points[hull[-1]], points[i]
            # remove the middle point when it lies on or above the segment from hull[-2] to i
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def pareto_front(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices of the non-dominated points (lower rate or lower distortion), sorted by rate."""
    idx = sorted(range(len(points)), key=lambda i: (points[i][0], points[i][1]))
    out: list[int] = []
    for i in idx:
        if not out or points[i][1] < points[out[-1]][1]:
            if out and points[i][0] == points[out[-1]][0]:
                continue
            out.append(i)
    return out


def best_under(rows: Iterable[dict[str, Any]], budget: float, rate: Callable[[dict], float],
               dist: Callable[[dict], float]) -> dict[str, Any] | None:
    """The row with the lowest distortion among those whose rate <= budget (ties: lower rate). None = empty cell."""
    ok = [r for r in rows if rate(r) is not None and dist(r) is not None and rate(r) <= budget]
    if not ok:
        return None
    return min(ok, key=lambda r: (dist(r), rate(r)))


def ladder(lo: float, hi: float, steps: int) -> list[int]:
    """Geometric budget ladder from lo to hi inclusive (integers)."""
    if steps < 2:
        return [int(round(lo))]
    r = (hi / lo) ** (1.0 / (steps - 1))
    return [int(round(lo * r ** k)) for k in range(steps)]
