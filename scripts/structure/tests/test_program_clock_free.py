"""FYM-FIX54: `--split parts` writes a clock-free program.json: the same input gives the same bytes however long it took.

The scene engine, the term registry and the output guard are stubs and time.time is scripted, so only run.py's own
document assembly is under test, on each of its program.json exits."""
import argparse
import importlib.util
import json
import runpy
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

# loaded by path under its own name: scripts/bench/run.py is also `run`, and whichever is imported first owns the name
_spec = importlib.util.spec_from_file_location("fymesher_structure_run", Path(__file__).resolve().parents[1] / "run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

# path -> (probe, decline_exit, explained share, level status, guard rejects, exit code, program status)
CASES = {
    "probe": (True, False, 0.5, "ok", False, R.EXIT_OK, "probe"),
    "nothing_found": (False, True, 0.0, "ok", False, R.EXIT_DECLINED, "declined"),
    "level_declined": (False, False, 0.5, "declined", False, R.EXIT_DECLINED, "declined"),
    "guard_declined": (False, False, 0.5, "ok", True, R.EXIT_DECLINED, "declined"),
    "ok": (False, False, 0.5, "ok", False, R.EXIT_OK, "ok"),
}


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


@pytest.mark.parametrize("case", sorted(CASES))
def test_split_parts_program_json_does_not_depend_on_the_clock(case, tmp_path, monkeypatch, capsys):
    probe, decline_exit, share, level_status, reject, code, status = CASES[case]
    clock = {"now": 1000.0, "step": 0.0}

    def fake_time():
        clock["now"] += clock["step"]
        return clock["now"]

    def emit_scene_level(an, b, out, name, cli, timeout_s, log):
        (out / f"level_{name}.obj").write_text("v 0 0 0\n")
        return {"level": name, "obj": f"level_{name}.obj", "tris": 1, "components": 1, "status": level_status,
                "declined_why": "stub", "seconds": clock["step"]}

    engine = types.SimpleNamespace(
        analyse_scene=lambda V, F, vis, log: {"terms": [0]},
        save_face_parts=lambda an, path: None,
        scene_doc=lambda an: {"explained_area_share": share, "terms": [{"family": "box"}]},
        emit_scene_level=emit_scene_level)
    monkeypatch.setitem(sys.modules, "scene_engine", engine)
    monkeypatch.setitem(sys.modules, "terms", types.SimpleNamespace(families=lambda: ["box"]))
    monkeypatch.setitem(sys.modules, "fym_io", types.SimpleNamespace())  # fixes=() : no visibility pass
    bad = {"level": "300"} if reject else None
    monkeypatch.setattr(R, "_guard_levels", lambda *args: ({"checked": True}, bad))
    monkeypatch.setattr(R, "_guard_why", lambda b: "stub guard")
    monkeypatch.setattr(time, "time", fake_time)

    inp = tmp_path / "in.obj"
    inp.write_text("v 0 0 0\n")
    a = argparse.Namespace(probe=probe, decline_exit=decline_exit, min=False, budget=None, timeout=900, copy_to=None,
                           guard_min_silhouette=False)
    programs, logs = [], []
    for i, step in enumerate((1.0, 37.0)):  # the second run is "slower"
        clock["step"] = step
        out = tmp_path / f"run{i}"
        rc = R._run_scene(a, inp, out, tmp_path / "cli", (), [300], np.zeros((3, 3)), np.array([[0, 1, 2]]))
        assert rc == code
        programs.append((out / "program.json").read_bytes())
        logs.append(capsys.readouterr().err)

    assert programs[0] == programs[1]
    doc = json.loads(programs[0])
    assert doc["status"] == status
    assert not {"seconds", "analyse_seconds"} & set(_keys(doc))
    # the timing stays visible as a diagnostic, and the scripted clock really did differ between the two runs
    assert "scene: analyse took 1.0 s" in logs[0]
    assert "scene: analyse took 37.0 s" in logs[1]


def test_a_cached_foreign_run_module_does_not_shadow_the_structure_one(monkeypatch):
    """FYM-FIX186: scripts/bench has a `run.py` too, and a full collection leaves it in sys.modules["run"] first."""
    monkeypatch.setitem(sys.modules, "run", types.ModuleType("run"))
    this = runpy.run_path(__file__)
    assert Path(this["R"].__file__) == Path(__file__).resolve().parents[1] / "run.py"
