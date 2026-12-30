"""FYM-FIX60: region_loops must keep the open rim of a region that has no differently labelled neighbour."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

STRUCTURE = Path(__file__).resolve().parents[1]


@pytest.fixture
def P(monkeypatch):
    """pipeline.py with ITS common.py (spikes/ has other modules called `common`); both restored afterwards."""
    monkeypatch.setattr(sys, "path", list(sys.path))

    def load(name, file):
        spec = importlib.util.spec_from_file_location(name, STRUCTURE / file)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        return mod

    load("common", "common.py")  # region_loops imports from `common` again at call time
    return load("_fix60_pipeline", "pipeline.py")


def _sheet(n=3, x0=0.0):
    """Flat n x n quad grid split into triangles: one open disc, 4n rim vertices."""
    V = np.array([[x0 + i, j, 0.0] for j in range(n + 1) for i in range(n + 1)])
    F = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 2, a + n + 1
            F += [[a, b, c], [a, c, d]]
    return V, np.array(F, np.int64)


def _tetra(x0=0.0):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) + [x0, 0, 0]
    return V, np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], np.int64)


def _join(*meshes):
    off = np.cumsum([0] + [len(V) for V, _ in meshes[:-1]])
    return np.concatenate([V for V, _ in meshes]), np.concatenate([F + o for (_, F), o in zip(meshes, off)])


def _loops(P, V, F):
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    out = P.region_loops(V, F, np.zeros((0, 2), np.int64), area, 1.0, dict(P.CFG))
    return out[0], out[3]


def _rim(V):
    lo, hi = V.min(0), V.max(0)
    return {tuple(p) for p in V if p[0] in (lo[0], hi[0]) or p[1] in (lo[1], hi[1])}


def test_isolated_open_sheet_keeps_its_rim(P):
    V, F = _sheet()
    lab, loops = _loops(P, V, F)
    assert set(lab.tolist()) == {0}
    assert len(loops) == 1
    assert (loops[0]["region"], loops[0]["src"]) == (0, "region")
    assert len(loops[0]["pts"]) == 12
    assert {tuple(p) for p in loops[0]["pts"]} == _rim(V)


def test_disconnected_sheets_each_keep_their_rim_in_label_order(P):
    a, b = _sheet(), _sheet(x0=10.0)
    lab, loops = _loops(P, *_join(a, b))
    assert lab.tolist() == [0] * 18 + [1] * 18
    assert [lp["region"] for lp in loops] == [0, 1]
    for lp, (V, _) in zip(loops, (a, b)):
        assert len(lp["pts"]) == 12
        assert {tuple(p) for p in lp["pts"]} == _rim(V)


def test_closed_component_yields_no_loop(P):
    _, loops = _loops(P, *_tetra())
    assert loops == []


def test_closed_body_beside_open_sheet_only_the_sheet_has_a_loop(P):
    sheet = _sheet()
    lab, loops = _loops(P, *_join(_tetra(x0=10.0), sheet))
    assert lab.tolist() == [0] * 4 + [1] * 18
    assert [lp["region"] for lp in loops] == [1]
    assert {tuple(p) for p in loops[0]["pts"]} == _rim(sheet[0])
