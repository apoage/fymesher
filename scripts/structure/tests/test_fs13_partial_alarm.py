"""Exercise the terms timeout handler synchronously, without a CLI or a real alarm."""
import importlib.util
import signal
import sys
from pathlib import Path

import pytest
from test_run import _box, _write

import terms_engine as TE

# scripts/bench/run.py also answers to "run": load this one by path under its own name
_spec = importlib.util.spec_from_file_location("fymesher_structure_run", Path(__file__).resolve().parents[1] / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def test_fs13_partial_alarm_returns_124(tmp_path, monkeypatch, capsys):
    mesh = _write(tmp_path / "box.obj", [_box((0, 0, 0), (1, 1, 1))])
    events = []

    class AlarmRecorder:
        def __getattr__(self, name):  # everything not recorded here comes from the real module
            return getattr(signal, name)

        def signal(self, signum, handler):
            if signum == signal.SIGCHLD:  # run.main resets an inherited SIG_IGN; not part of what is recorded
                return signal.signal(signum, handler)
            assert signum == self.SIGALRM
            self.handler = handler

        def alarm(self, seconds):
            events.append(("alarm", seconds))

    recorder = AlarmRecorder()

    def analyse(*args, **kwargs):
        assert events == [("alarm", 7)]
        events.append(("analyse", kwargs.get("regions_mode")))
        recorder.handler(recorder.SIGALRM, None)
        pytest.fail("the installed SIGALRM handler returned")

    monkeypatch.setattr(sys, "path", sys.path.copy())  # run.main prepends its script directory
    monkeypatch.setattr(run, "signal", recorder)
    monkeypatch.setattr(run, "_need_deps", lambda engine: None)
    monkeypatch.setattr(TE, "analyse", analyse)
    rc = run.main(["--in", str(mesh), "--out", str(tmp_path / "out"), "--levels", "100",
                   "--regions", "partial", "--fixes", "none", "--no-csg-hint", "--fymesher", __file__,
                   "--timeout", "7"])
    assert events == [("alarm", 7), ("analyse", "partial"), ("alarm", 0)]
    assert rc == 124
    assert "structure: structure run exceeded --timeout 7s" in capsys.readouterr().err.splitlines()
