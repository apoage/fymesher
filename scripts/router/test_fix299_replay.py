"""FYM-FIX299 (findings F1, F2, F3, F6 of FYM-CHK283): the replay applies the live inner-parts guard or says it cannot,
the voxel pre-filter is gone, the --source advice is printed only under the strict rule, exit-2 lines carry no command."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate  # noqa: E402
import fit_tree  # noqa: E402
import route  # noqa: E402
from test_route_kl2_source import _route  # noqa: E402
from test_k1_inner_parts import sig  # noqa: E402

DATA = HERE / "data"
HELMET = ("khr-flight-helmet", 4736)


def _v1():
    bl = json.loads((DATA / "blender_rows_rescored_v1.json").read_text(encoding="utf-8"))
    return evaluate.apply_blender_rows(fit_tree.load_cells(DATA / "cells_v1.json"), bl)


def _v2():
    return fit_tree.load_cells(DATA / "cells_v2_34arms.json")


def _helmet_replay(tmp_path, cell):
    tree = fit_tree.fit_holdout(_v1(), HELMET[0])
    return evaluate._replay_cell(cell, tree, tmp_path, k=3, pick="diverse", secs={})


def _helmet_cell():
    return copy.deepcopy(next(c for c in _v1() if (c["model"], int(c["budget"])) == HELMET))


def test_replay_applies_the_live_inner_parts_guard(tmp_path):
    assert _helmet_replay(tmp_path, _helmet_cell())["winner"] == "builtin:decimate"  # what live routing picks


def test_replay_without_input_guard_data_fails_closed_with_a_label(tmp_path):
    cell = _helmet_cell()
    cell.pop("input_layers", None)
    r = _helmet_replay(tmp_path, cell)
    assert (r["winner"], r["pass"], r["vs_blender"], r["label"]) == (None, False, "L", "no inner-parts guard")


def test_replay_without_candidate_guard_data_fails_closed_with_a_label(tmp_path):
    cell = _helmet_cell()
    for row in cell["arms"].values():
        row.pop("layers", None)
    r = _helmet_replay(tmp_path, cell)
    assert (r["winner"], r["pass"], r["label"]) == (None, False, "no inner-parts guard")


def test_every_stored_cell_carries_the_guard_data():
    for cell in _v1() + _v2():
        where = f"{cell['model']}@{cell['budget']}"
        assert isinstance(cell["input_layers"]["inner_parts"], int), where
        if cell["input_layers"]["inner_parts"] < 1:
            continue
        for arm, row in cell["arms"].items():
            if not arm.startswith("bl_") and row.get("status") == "ok" and not row.get("guard_data_missing"):
                assert "inner_parts" in row["layers"], f"{where} {arm}"


def test_replay_v2_without_voxel_prefilter(tmp_path):
    res = evaluate.replay_picks(_v1(), _v2(), {}, tmp_path, picks=("diverse",), ks=(3,), second_try="off")
    s = next(x for x in res["summary"] if x["set"] == "v2" and x["pick"] == "diverse")
    assert (s["W"], s["T"], s["L"]) == (18, 1, 11)


# the measured `diagnose` signals of two authored CC0 props: nested parts present -> not the strict rule
@pytest.mark.parametrize("name,in_sig", [("ph-metal-office-desk", sig(inner=3, vol=0.5, ds=0.80)),
                                         ("ph-rusted-wheel-rim-01", sig(inner=2, vol=0.5, ds=0.88))])
def test_no_generated_advice_on_props_with_inner_parts(tmp_path, capsys, name, in_sig):
    _route(tmp_path, in_sig=in_sig, out={"A": in_sig, "B": in_sig})
    assert "generated" not in capsys.readouterr().err, name


def test_generated_advice_is_hedged_under_the_strict_rule(tmp_path, capsys):
    gen = sig(inner=0, vol=0.0, ds=0.92)
    _route(tmp_path, in_sig=gen, out={"A": gen, "B": gen})
    assert "route: may be generated: try --source generated" in capsys.readouterr().err


def test_exit2_reason_carries_no_internal_command(tmp_path, monkeypatch):
    import arms
    monkeypatch.setattr(arms, "run_bounded", lambda *a, **k: SimpleNamespace(
        rc=2, stdout="", stderr="fymesher: cannot read in.obj: no faces\n"))
    be = route.CliBackend("/opt/x/fymesher", tmp_path)
    with pytest.raises(RuntimeError) as e:
        be._run_json(["/opt/x/fymesher", "info", "/m/in.obj"], "info")
    assert str(e.value) == "cannot read in.obj: no faces"
