"""FYM-G1q: the loop counter on exact references (UV sphere latitudes; a staircase on a flat grid)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loops as LP  # noqa: E402
import synth as SY  # noqa: E402


def lat(i, n=24):
    t = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    th = math.pi * i / n
    return np.stack([math.sin(th) * np.cos(t), math.sin(th) * np.sin(t), np.full_like(t, math.cos(th))], 1)


def test_uv_sphere_latitudes_are_loops():
    V, F = SY.uv_sphere(24, 32)
    m = LP.Mesh(V, F)
    # 23 latitude rings; the two next to the pole fans pass 32 poles each -> 21 closed loops (<= 2 poles)
    assert len(m.all_loops(2)) == 21
    r = LP.measure_guide(m, lat(8))
    assert r["edge_on_curve_share"] == 1.0 and r["chain_turns"] == 0
    assert r["loop_on_curve"] and r["loop_poles"] == 0
    assert r["concentric_loops"] == 8
    off = LP.measure_guide(m, lat(8.5))
    assert off["edge_on_curve_share"] == 0.0 and not off["loop_on_curve_any_poles"]


def test_staircase_is_not_a_loop():
    n = 8
    V = np.array([[x, y, 0.0] for y in range(n + 1) for x in range(n + 1)], float)
    F = [[y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x] for y in range(n) for x in range(n)]
    m = LP.Mesh(V, F)
    # a closed square chain around the 2x2 block at (3..5, 3..5): 4 corners turn inside a quad
    sq = np.array([[3, 3, 0], [5, 3, 0], [5, 5, 0], [3, 5, 0]], float)
    r = LP.measure_guide(m, sq)
    assert r["edge_on_curve_share"] == 1.0
    assert r["chain_turns"] == 4
    assert not r["loop_on_curve_any_poles"]
    # a straight grid line is an (open) edge chain without turns
    line = LP.measure_guide(m, np.array([[0, 4, 0], [8, 4, 0]], float), closed=False)
    assert line["edge_on_curve_share"] == 1.0 and line["chain_turns"] == 0
