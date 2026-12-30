"""FYM-FIX54: with no fymesher CLI, a residual that cannot be represented declines the level (never a partial 'ok')."""
import numpy as np

import terms as T
import terms_engine as TE

FIXES = ("visible", "cull", "pay")


def _boxes(n):
    em = T.families()["box"].emit({"c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [0.4, 0.3, 0.2], "bevel": 0.0},
                                  T.Level("min", None, 2.0))
    V = np.vstack([em.V + np.array([2.0 * i, 0.0, 0.0]) for i in range(n)])
    F = np.vstack([em.F + i * len(em.V) for i in range(n)])
    return V, F


def test_demoted_residual_over_budget_without_cli_declines(tmp_path):
    V, F = _boxes(6)
    an = TE.analyse(V, F, np.ones(len(F)), fixes=FIXES)
    lv = TE.emit_level(an, 30, tmp_path, "30", None, 30, FIXES)
    # the case is genuine: some components are emitted, others demoted to a residual larger than what is left
    assert lv["components_moved_to_residual"] > 0 and lv["program_tris"] > 0
    assert lv["residual"]["faces_in"] > lv["residual"]["budget"] >= 4
    assert lv["status"] == "declined" and "no fymesher CLI" in lv["declined_why"]
    assert lv["obj"] is None and not (tmp_path / "level_30.obj").exists()


def test_complete_representation_without_cli_is_ok(tmp_path):
    V, F = _boxes(2)
    an = TE.analyse(V, F, np.ones(len(F)), fixes=FIXES)
    lv = TE.emit_level(an, 24, tmp_path, "24", None, 30, FIXES)
    assert lv["status"] == "ok" and lv["declined_why"] is None
    assert lv["residual"]["faces_in"] == 0 and lv["tris"] == 24
    assert (tmp_path / lv["obj"]).exists()


def test_residual_within_budget_without_cli_is_kept_whole(tmp_path):
    V, F = _boxes(2)
    an = TE.analyse(V, F, np.ones(len(F)), fixes=FIXES)
    for r in an["regions"][1:]:
        r["searched"] = False  # one component has no program: it is the residual
    lv = TE.emit_level(an, 24, tmp_path, "24", None, 30, FIXES)
    assert lv["status"] == "ok" and lv["tris"] == 24 and lv["residual_tris"] == 12
    assert lv["residual"]["recipe"] == "kept as is (already under its budget)"
    assert (tmp_path / lv["obj"]).exists()
