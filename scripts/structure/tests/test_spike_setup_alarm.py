"""Spike engine: the --timeout alarm is armed before setup (mkdir + input hash), so a timeout there
must end as rc 124 with the timeout message and a disarmed alarm, and must not delete a preexisting out/work.
An ordinary OS ETIMEDOUT (a TimeoutError subclass) during setup must propagate instead of exiting 124."""
import errno
import importlib.util
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# loaded by path under a private name (FYM-FIX186: scripts/bench/run.py is also `run`)
_spec = importlib.util.spec_from_file_location("fymesher_structure_run", HERE / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n"


class _Sig:
    """Local recorder standing in for run.signal: no real alarm."""
    SIGALRM = 14
    SIGCHLD = 17
    SIG_DFL = 0
    SIG_IGN = 1

    def __init__(self):
        self.handler = None
        self.alarms = []

    def getsignal(self, _num):
        return self.SIG_DFL

    def signal(self, num, handler):
        self.handler = handler

    def alarm(self, n):
        self.alarms.append(n)


def _setup(tmp_path, monkeypatch):
    inp = tmp_path / "in.obj"
    inp.write_text(OBJ)
    cli = tmp_path / "fymesher"
    cli.write_text("")
    out = tmp_path / "out"
    (out / "work").mkdir(parents=True)
    sentinel = out / "work" / "sentinel.txt"
    sentinel.write_text("keep")
    sig = _Sig()
    monkeypatch.setattr(run, "signal", sig)
    monkeypatch.setattr(run, "_need_deps", lambda engine="spike": None)
    try:
        import manifold3d  # noqa: F401
    except ImportError:
        # repo venv has no manifold3d and Tier 2 allows no skip; neither test calls into structure_arm
        monkeypatch.setitem(sys.modules, "structure_arm", types.ModuleType("structure_arm"))
    monkeypatch.setattr(sys, "path", list(sys.path))  # run.main() inserts HERE; restore on teardown
    monkeypatch.syspath_prepend(str(HERE))
    argv = ["--in", str(inp), "--out", str(out), "--budget", "100", "--timeout", "7", "--fymesher", str(cli)]
    return argv, out, sentinel, sig


def _stub_arm(monkeypatch, analyse):
    arm = types.ModuleType("structure_arm")
    arm.analyse_structure = analyse
    monkeypatch.setitem(sys.modules, "structure_arm", arm)


def test_timeout_during_input_hash_is_rc124(tmp_path, monkeypatch, capsys):
    argv, out, sentinel, sig = _setup(tmp_path, monkeypatch)

    def fire(_p):
        sig.handler(14, None)
        raise AssertionError("handler must raise")

    monkeypatch.setattr(run, "_sha256", fire)
    rc = run.main(argv)
    assert rc == 124
    assert capsys.readouterr().err.strip().splitlines()[-1] == "structure: structure run exceeded --timeout 7s"
    assert sig.alarms == [7, 0]
    assert sentinel.read_text() == "keep"


def test_mkdir_error_disarms_and_keeps_work(tmp_path, monkeypatch):
    argv, out, sentinel, sig = _setup(tmp_path, monkeypatch)
    real_mkdir = Path.mkdir

    def boom(self, *a, **k):
        if self == out.resolve():
            raise OSError("mkdir refused")
        return real_mkdir(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", boom)
    with pytest.raises(OSError, match="mkdir refused"):
        run.main(argv)
    assert sig.alarms == [7, 0]
    assert sentinel.read_text() == "keep"


def test_hash_os_etimedout_propagates_and_keeps_preexisting_work(tmp_path, monkeypatch):
    argv, _out, sentinel, sig = _setup(tmp_path, monkeypatch)

    def boom(_p):
        raise OSError(errno.ETIMEDOUT, "disk")

    monkeypatch.setattr(run, "_sha256", boom)
    with pytest.raises(TimeoutError) as ei:
        run.main(argv)
    assert not isinstance(ei.value, run._DeadlineExceeded)
    assert ei.value.errno == errno.ETIMEDOUT
    assert sig.alarms == [7, 0]
    assert sentinel.read_text() == "keep"


def test_alarm_during_mkdir_returns_124_and_disarms(tmp_path, monkeypatch, capsys):
    argv, out, sentinel, sig = _setup(tmp_path, monkeypatch)
    real_mkdir = Path.mkdir

    def fire(self, *a, **k):
        if self == out.resolve():
            sig.handler(sig.SIGALRM, None)
            raise AssertionError("handler must raise")
        return real_mkdir(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", fire)
    rc = run.main(argv)
    assert rc == 124
    assert capsys.readouterr().err.strip().splitlines()[-1] == "structure: structure run exceeded --timeout 7s"
    assert sig.alarms == [7, 0]
    assert sentinel.read_text() == "keep"


def test_immediate_alarm_inside_arm_returns_124_and_disarms(tmp_path, monkeypatch, capsys):
    argv, _out, sentinel, sig = _setup(tmp_path, monkeypatch)
    fired = False

    def immediate_alarm(n):
        nonlocal fired
        sig.alarms.append(n)
        if n == 7 and not fired:
            fired = True
            sig.handler(sig.SIGALRM, None)
            raise AssertionError("handler must raise")

    monkeypatch.setattr(sig, "alarm", immediate_alarm)
    rc = run.main(argv)
    assert rc == 124
    assert capsys.readouterr().err.strip().splitlines()[-1] == "structure: structure run exceeded --timeout 7s"
    assert sig.alarms == [7, 0]
    assert sentinel.read_text() == "keep"


def test_normal_run_still_cleans_work_dir(tmp_path, monkeypatch):
    argv, out, sentinel, sig = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(run, "_sha256", lambda _p: "h")

    def analyse(*_a, **_kw):
        (out / "work" / "post_setup.txt").write_text("x")
        raise RuntimeError("stop after setup")

    _stub_arm(monkeypatch, analyse)
    with pytest.raises(RuntimeError, match="stop after setup"):
        run.main(argv)
    assert not sentinel.exists()
    assert not (out / "work").exists()
    assert sig.alarms == [7, 0]


def test_keep_work_retains_work_dir(tmp_path, monkeypatch):
    argv, out, _sentinel, sig = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(run, "_sha256", lambda _p: "h")

    def analyse(*_a, **_kw):
        (out / "work").mkdir(exist_ok=True)
        (out / "work" / "kept.txt").write_text("x")
        raise RuntimeError("stop")

    _stub_arm(monkeypatch, analyse)
    with pytest.raises(RuntimeError, match="stop"):
        run.main(argv + ["--keep-work"])
    assert (out / "work" / "kept.txt").read_text() == "x"
    assert sig.alarms == [7, 0]


def test_private_import_does_not_collide_with_bench_run(monkeypatch):
    bench = HERE.parent / "bench" / "run.py"
    before = sys.modules.get("run")
    name = "_fym_structure_run_setup_alarm_probe"
    spec = importlib.util.spec_from_file_location(name, HERE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    assert sys.modules.get("run") is before
    assert hasattr(mod, "_DeadlineExceeded") and not issubclass(mod._DeadlineExceeded, Exception)
    assert mod.__file__ == str(HERE / "run.py")
    if bench.is_file():
        bspec = importlib.util.spec_from_file_location("_fym_bench_run_setup_alarm_probe", bench)
        assert bspec.origin != str(HERE / "run.py")
