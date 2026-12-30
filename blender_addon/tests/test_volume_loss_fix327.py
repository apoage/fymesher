"""FYM-FIX327: the Decimate box's 'Allow volume loss' switch, and what the panel says when `decimate` stopped at the
volume bound (exit 4 with `stats.volume_floor`). No Blender: the pure rules and the real functions of mesh_panel.py."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from fymesher_blender import meshing
from test_live_import_transaction import Harness, PKG
from test_safety_fix322 import _panel, _safety, _src_of

# the CLI's own stderr line of a stopped run (crates/fymesher-cli/src/budget.rs + main.rs volume_stop_why)
STOP_ERR = ("fymesher: budget missed: 1182 faces for a budget of 674 (more than 0 % over; output: stopped before a "
            "collapse that would take the closed input below 80 % of its volume; volume ratio 0.816 at the stop; "
            "--allow-volume-loss continues) (exit 4; --allow-over-budget accepts it)\n")
STOP_DOC = {"stats": {"volume_floor": {"ratio": 0.816, "min_volume_ratio": 0.8}}, "budget_missed": True,
            "budget_check": {"missed": [{"what": "output", "reached": 1182, "budget": 674}]}}
PLAIN_ERR = "fymesher: budget missed: 900 faces for a budget of 500 (more than 10 % over; output: stalled)\n"
PLAIN_DOC = {"stats": {}, "budget_missed": True, "budget_check": {"missed": [{"reached": 900, "budget": 500}]}}
SENTENCE = ("Budget not met: the shape would have been destroyed, so 1,182 faces were kept. "
            "Tick 'Allow volume loss' to force it.")


def _cmd(**kw):
    return meshing.decimate_cmd("fym", "in.obj", "out.obj", target_faces=100, keep_uvs=False, **kw)[0]


def test_the_flag_is_absent_when_off_and_present_when_on():
    assert "--allow-volume-loss" not in _cmd()
    assert "--allow-volume-loss" not in _cmd(allow_volume_loss=False)
    assert _cmd(allow_volume_loss=True).count("--allow-volume-loss") == 1


def test_the_keep_uvs_run_takes_no_flag():
    """`run --attributes` is not bound by the volume stop and has no such flag."""
    cmd, _ = meshing.decimate_cmd("fym", "in.glb", "out", target_faces=100, keep_uvs=True, recipe_path="r.json",
                                  allow_volume_loss=True)
    assert cmd[1] == "run" and "--allow-volume-loss" not in cmd


@pytest.mark.parametrize("on", [False, True])
def test_the_panel_passes_the_switch(tmp_path, on):
    obj = SimpleNamespace(data=SimpleNamespace(attributes={}), type="MESH")
    obj.fymesher_mesh = SimpleNamespace(dec_keep_uvs=False, dec_protect=False, allow_open=False, dec_use_ratio=False,
                                        dec_ratio=0.25, dec_target=100, dec_allow_volume_loss=on)
    ns = _panel(("prepare",), source_file=lambda o: None, _cli=lambda: "fym", _prepass=lambda *a, **k: [],
                _in_obj=lambda o, d: (str(tmp_path / "in.obj"), "object"), _geo_out=lambda: "out.obj")
    spec = ns["prepare"](obj, "decimate", str(tmp_path))
    assert ("--allow-volume-loss" in spec["cmd"]) is on


def test_the_switch_is_declared_off_and_drawn():
    text = (PKG / "mesh_panel.py").read_text(encoding="utf-8")
    assert 'dec_allow_volume_loss=_bool("Allow volume loss", "decimate", False,' in text
    assert '"dec_allow_volume_loss")' in text


def test_exit_4_with_volume_floor_gives_the_sentence_and_the_face_count():
    assert _safety().volume_stop(4, STOP_DOC) == SENTENCE


@pytest.mark.parametrize("rc, doc", [(4, PLAIN_DOC), (0, STOP_DOC), (4, None), (4, {"stats": None})])
def test_no_sentence_without_exit_4_and_the_field(rc, doc):
    assert _safety().volume_stop(rc, doc) == ""


def _finish(tmp_path, doc, err, faces):
    h = Harness()
    h.geo["res.ply"] = faces
    h.ns["_check_exit"] = lambda job: doc
    job = h.job("decimate", result=str(tmp_path / "res.ply"), space="object")
    job.returncode, job.stderr, job.stdout = 4, lambda: err, lambda: json.dumps(doc)
    line = h.ns["finish_job"]("k", job)
    return h, line, json.loads(h.src["fymesher_notes_decimate"])


def test_a_stopped_run_says_so_in_the_result_line_and_the_notes(tmp_path):
    h, line, notes = _finish(tmp_path, STOP_DOC, STOP_ERR, 1182)
    assert line.startswith(f"OVER BUDGET (exit 4), {SENTENCE} ")
    assert notes[0] == SENTENCE and not any("budget missed" in n for n in notes)
    assert _safety().result_icon(line) == "ERROR"


def test_an_unrelated_exit_4_keeps_the_old_wording(tmp_path):
    h, line, notes = _finish(tmp_path, PLAIN_DOC, PLAIN_ERR, 900)
    assert line.startswith("OVER BUDGET (exit 4), ") and "destroyed" not in line
    assert notes[0] == PLAIN_ERR.strip().removeprefix("fymesher: ")


def test_finish_uses_the_rule():
    assert "safety.volume_stop" in _src_of("finish_job") and "safety.volume_stop" in _src_of("_job_notes")
