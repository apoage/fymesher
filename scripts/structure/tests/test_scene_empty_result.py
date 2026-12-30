"""FYM-FIX54: emit_scene_level never reports `ok` for a level with zero faces."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _scene(terms: list, owner_id: int) -> dict:
    """A non-empty analysis: one unit square (two triangles), all of it owned by `owner_id`."""
    V = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    F = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    return {"V": V, "F": F, "fa": np.array([0.5, 0.5]), "area": 1.0, "diag": float(np.sqrt(2.0)),
            "owner": np.full(len(F), owner_id), "terms": terms, "comps": []}


def _union_of_one(parts: list, drop: dict | None = None):
    """Stand-in for scene_engine.exact_union without manifold3d: the union of ONE closed part is that part."""
    assert len(parts) == 1, "this stand-in does no boolean"
    V, F, fid = parts[0]
    return V, F, fid


def _emit(monkeypatch, tmp_path, an: dict, budget: int | None) -> dict:
    import scene_engine as SE
    import scene_head as SH
    try:
        import manifold3d  # noqa: F401
    except ImportError:
        # the repo venv has no manifold3d and Tier 2 allows no skip: an empty module takes the exact-union path
        monkeypatch.setitem(sys.modules, "manifold3d", types.ModuleType("manifold3d"))
        monkeypatch.setattr(SE, "exact_union", _union_of_one)
    # no residual solid (every cluster's grid field came out empty); the need allocation is not under test
    monkeypatch.setattr(SE, "residual_solid", lambda *a, **k: None)
    monkeypatch.setattr(SH, "NEED_BUDGET", False)
    return SE.emit_scene_level(an, budget, tmp_path, "lv", None, 60)


@pytest.mark.parametrize("budget", [500, None])
def test_no_residual_and_no_drawable_term_is_declined(monkeypatch, tmp_path, budget):
    lv = _emit(monkeypatch, tmp_path, _scene([], -1), budget)
    assert lv["status"] == "declined", lv
    assert "empty output" in lv["declined_why"]
    assert lv["obj"] is None and lv["tris"] == 0 and lv["budget_reached"] is False
    assert not (tmp_path / "level_lv.obj").exists()


@pytest.mark.parametrize("budget", [2000, None])
def test_terms_only_level_without_residual_stays_ok(monkeypatch, tmp_path, budget):
    """Negative control: no residual solid, but a solid term gives faces: still a success."""
    box = {"id": 0, "family": "box",
           "params": {"c": [0.0, 0.0, 0.0], "R": np.eye(3).tolist(), "half": [0.5, 0.4, 0.3], "bevel": 0.0}}
    lv = _emit(monkeypatch, tmp_path, _scene([box], 0), budget)
    assert lv["status"] == "ok", lv
    assert lv["tris"] > 0 and lv["obj"] == "level_lv.obj"
    assert (tmp_path / "level_lv.obj").is_file()
    # FYM-STR8P (STR5c section 1: `tris > 0` + `is_file()` read any file as success): the written file is the report's
    # mesh (same face count) and it is the term's box, not a stray shell. The review's "inside the input bbox" cannot
    # hold here — the scene's input is a flat unit square while the emitted term is a 3-D box — so the bound is the
    # box term's own half extents (probe 2026-12-27: 1020 tris, bounds exactly +-[0.5, 0.4, 0.3]).
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.load(str(tmp_path / lv["obj"]), force="mesh", process=False)
    assert len(m.faces) == lv["tris"], (len(m.faces), lv["tris"])
    half = np.asarray(box["params"]["half"], float)
    assert np.allclose(m.bounds[0], -half, atol=1e-6) and np.allclose(m.bounds[1], half, atol=1e-6), \
        (m.bounds.tolist(), half.tolist())
