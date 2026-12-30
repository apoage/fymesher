"""FYM-P1 tests of scripts/progress/reader.py (the reference reader of the progress protocol) and of the wrapper
scripts' --progress (route.py, make_lods.py, structure/run.py), with a fake CLI; plus the real CLI's events against
the JSON schema docs/schemas/progress_event.schema.json (needs the CLI: FYMESHER_BIN set but missing = fail)."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FAKE = HERE / "fake_cli.py"
SCHEMA = REPO / "docs" / "schemas" / "progress_event.schema.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("fymesher_progress_reader", HERE / "reader.py")


def _events(text: str) -> list[dict]:
    return [e for e in (R.parse_line(x) for x in text.splitlines()) if e is not None]


def _max_in_window(evs: list[dict], w: float = 1.0) -> int:
    ts = [float(e["t"]) for e in evs]
    return max((sum(1 for u in ts[k:] if u < t + w) for k, t in enumerate(ts)), default=0)


def _validator():
    jsonschema = pytest.importorskip("jsonschema")
    return jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()))


def test_parse_line_skips_notes_and_foreign_json():
    assert R.parse_line("note: something") is None
    assert R.parse_line('{"error": "x"}') is None  # the CLI's stdout result, not an event
    assert R.parse_line("") is None
    assert R.parse_line('{"event": "progress", "t": 1}')["t"] == 1


_BAD_NUMBERS = ["NaN", "true", "false", "Infinity", "-Infinity", "1e400", "-1e400", "9" * 320, "-" + "9" * 320,
                "null", '"0.9"', "[]"]


def test_parser_rejects_invalid_json_nan_spelling_before_any_consumer():
    assert R.parse_line('{"event": "progress", "overall": -NaN}') is None
    assert R.parse_line('{"event": "progress", "overall": }') is None


@pytest.mark.parametrize("bad", _BAD_NUMBERS)
def test_state_feed_treats_unusable_numbers_as_unknown_never_complete(bad):
    ev = R.parse_line('{"event": "progress", "t": 1, "stage": "s", "overall": %s, "fraction": %s, "eta_s": %s}'
                      % (bad, bad, bad))
    assert ev is not None
    st = R.ProgressState().feed(ev)
    assert st.overall == 0.0 and not st.finished and st.fraction is None and st.eta_s is None
    st.feed(R.parse_line('{"event": "progress", "t": 2, "overall": 0.4}'))
    st.feed(ev)  # unknown overall after a real one: no dip, no jump
    assert st.overall == pytest.approx(0.4)


def test_state_feed_bad_t_and_stage_counters_do_not_raise():
    for bad in _BAD_NUMBERS:
        ev = R.parse_line('{"event": "progress", "t": %s, "stage_index": %s, "stage_count": %s}' % (bad, bad, bad))
        st = R.ProgressState().feed(ev)
        assert (st.t, st.stage_index, st.stage_count) == (0.0, 0, 0)


def test_state_feed_finite_clamp_dip_and_done_override_stay():
    st = R.ProgressState()
    st.feed(R.parse_line('{"event": "progress", "t": 1, "overall": 7}'))
    assert st.overall == 1.0 and not st.finished
    st = R.ProgressState()
    st.feed(R.parse_line('{"event": "progress", "t": 1, "overall": 0.6}'))
    st.feed(R.parse_line('{"event": "progress", "t": 2, "overall": 0.2}'))
    assert st.overall == pytest.approx(0.6)
    st.feed(R.parse_line('{"event": "done", "t": 3, "overall": null, "exit_code": 0}'))
    assert st.finished and st.overall == 1.0 and st.eta_s == 0.0 and st.exit_code == 0


def _forwarder_with_stage(calls: int = 1):
    import io
    buf = io.StringIO()
    fw = R.Forwarder("x.py", None, stage_count=2, sink=buf)
    fw.stage("s", 0, calls=calls)
    return fw, buf


def _flush_event(fw, buf) -> dict:
    fw._last_emit = -1e9
    with fw._lock:
        assert fw._emit_locked("progress", force=False)
    text = buf.getvalue().splitlines()[-1]
    assert not any(w in text for w in ("NaN", "Infinity"))
    return json.loads(text, parse_constant=lambda c: pytest.fail("non-finite constant " + c))


@pytest.mark.parametrize("bad", _BAD_NUMBERS)
def test_forwarder_consume_ignores_unusable_numbers_and_emits_valid_json(bad):
    fw, buf = _forwarder_with_stage()
    fw._consume(R.parse_line('{"event": "progress", "cmd": "c", "stage": "i", "overall": %s, "fraction": %s}'
                             % (bad, bad)))
    assert fw.fraction is None  # not mapped to 0 or 1
    e = _flush_event(fw, buf)
    assert e["fraction"] is None and e["overall"] == 0.0
    assert e["detail"]["inner"]["overall"] is None and e["detail"]["inner"]["fraction"] is None
    assert e["detail"]["inner"]["stage"] == "i"


def test_forwarder_consume_finite_clamp_dip_and_terminal_override():
    fw, buf = _forwarder_with_stage()
    fw._consume(R.parse_line('{"event": "progress", "overall": 0.5}'))
    assert fw.fraction == pytest.approx(0.5)
    fw._consume(R.parse_line('{"event": "progress", "overall": 0.1}'))
    assert fw.fraction == pytest.approx(0.5)  # no dip
    fw._consume(R.parse_line('{"event": "progress", "overall": 9}'))
    assert fw.fraction == 1.0  # finite clamp
    fw._consume(R.parse_line('{"event": "progress", "overall": NaN}'))
    assert fw.fraction == 1.0
    fw2, buf2 = _forwarder_with_stage(calls=2)
    fw2._consume(R.parse_line('{"event": "done", "overall": 1e400, "exit_code": 0}'))
    assert fw2.fraction == pytest.approx(0.5)  # a finished inner run still counts
    fw2.finish(0)
    last = json.loads(buf2.getvalue().splitlines()[-1])
    assert last["event"] == "done" and last["overall"] == 1.0 and last["fraction"] == 1.0


def _tail_once(tmp_path, *lines: str, calls: int = 1):
    """One synchronous pass of the real _tail over a real file (no threads): the first stop.wait sets stop."""
    fw, buf = _forwarder_with_stage(calls)
    src = tmp_path / "inner.jsonl"
    src.write_text("".join(x + "\n" for x in lines))
    fw._tmp = str(src)
    fw._stop.wait = lambda _t=None: fw._stop.set()
    fw._tail()
    return fw, buf


@pytest.mark.parametrize("bad", ["1e400", "Infinity", "NaN", "[1e400]", '{"a": NaN}', "7", "true"])
def test_tail_keeps_only_string_or_null_inner_cmd_and_stage(tmp_path, bad):
    fw, buf = _tail_once(tmp_path, '{"event": "progress", "cmd": %s, "stage": %s}' % (bad, bad))
    fw.finish(0)
    last = json.loads(buf.getvalue().splitlines()[-1], parse_constant=lambda c: pytest.fail("non-finite " + c))
    assert last["detail"]["inner"]["cmd"] is None and last["detail"]["inner"]["stage"] is None


def test_tail_keeps_string_inner_cmd_and_stage(tmp_path):
    fw, buf = _tail_once(tmp_path, '{"event": "progress", "cmd": "c", "stage": "i"}')
    assert fw.inner["cmd"] == "c" and fw.inner["stage"] == "i"


def _main_on(tmp_path, *lines: str) -> int:
    f = tmp_path / "stream.jsonl"
    f.write_text("".join(x + "\n" for x in lines))
    return R.main([str(f)])


@pytest.mark.parametrize("kind", ["done", "error"])
@pytest.mark.parametrize("bad", ["true", "false", "Infinity", "-Infinity", "NaN", "1e400", "9" * 320, "256", "-256",
                                 "0.5", '"0"', '"x"', "[]", "{}"])
def test_main_maps_a_malformed_exit_code_to_failure(tmp_path, kind, bad):
    assert _main_on(tmp_path, '{"event": "%s", "exit_code": %s, "reason": "bad"}' % (kind, bad)) == 1


@pytest.mark.parametrize("good,want", [("0", 0), ("2", 2), ("3", 3), ("101", 101), ("130", 130), ("-9", -9),
                                       ("2.0", 2)])
def test_main_keeps_a_valid_exit_code(tmp_path, good, want):
    assert _main_on(tmp_path, '{"event": "error", "exit_code": %s, "reason": "r"}' % good) == want


def test_state_feed_keeps_integer_counters_exact():
    n = 9007199254740993  # 2**53 + 1: not representable as a float
    st = R.ProgressState().feed(R.parse_line('{"event": "progress", "stage_index": %d, "stage_count": %d}' % (n, n)))
    assert (st.stage_index, st.stage_count) == (n, n)


def test_non_finite_rate_does_not_stick_the_eta_at_zero(tmp_path, capsys):
    lines = ['{"event": "progress", "t": %s, "overall": %s}' % x
             for x in (("0", "0"), ("5e-324", "0.5"), ("1", "0.6"), ("2", "0.7"))]
    st = R.ProgressState()
    for line in lines:
        st.feed(R.parse_line(line))
    assert st.eta_s is not None and st.eta_s > 0
    assert _main_on(tmp_path, *lines) == 0
    assert "ETA 0s" not in capsys.readouterr().err.splitlines()[-1]


def test_state_is_monotone_smooths_eta_and_says_working_for_unknown_fraction():
    st = R.ProgressState()
    base = {"cmd": "decimate", "stage": "decimate", "stage_index": 1, "stage_count": 3, "detail": {}}
    st.feed(dict(base, event="start", t=0.0, fraction=None, overall=0.1, eta_s=None))
    assert "working" in st.line()
    st.feed(dict(base, event="progress", t=1.0, fraction=0.5, overall=0.5, eta_s=1.0))
    st.feed(dict(base, event="progress", t=2.0, fraction=0.4, overall=0.45, eta_s=2.0))  # a dip is not shown
    assert st.overall == 0.5
    assert st.eta_s is not None and st.eta_s > 0
    assert "50%" in st.line()
    st.feed(dict(base, event="done", t=3.0, fraction=1.0, overall=1.0, eta_s=0.0, exit_code=0))
    assert st.finished and st.exit_code == 0 and st.line().endswith("done")
    c = R.ProgressState().feed(dict(base, event="error", t=1, fraction=None, overall=0.2, eta_s=None, exit_code=130,
                                    reason="cancelled"))
    assert c.cancelled and "cancelled" in c.line()


def test_run_cli_delivers_every_event_through_a_private_fd():
    seen: list[dict] = []
    rc, out, err, st = R.run_cli([str(FAKE), "decimate", "--n", "4", "--dt", "0.01"], on_event=lambda s, e: seen.append(e))
    assert rc == 0, err
    assert json.loads(out)["ok"] is True
    assert [e["event"] for e in seen] == ["start", "progress", "progress", "progress", "progress", "done"]
    assert st.finished and st.exit_code == 0 and st.overall == 1.0


def test_run_cli_error_path_reports_the_exit_code():
    rc, _, _, st = R.run_cli([str(FAKE), "decimate", "--n", "2", "--dt", "0.01", "--fail"])
    assert rc == 2 and st.finished and st.exit_code == 2 and st.reason == "fake failure"


def test_forwarder_wraps_inner_cli_events_with_its_own_stages(tmp_path):
    sink = tmp_path / "outer.jsonl"
    with R.Forwarder("route.py", str(sink)) as fw:
        for i, arm in enumerate(["quad", "decimate"]):
            fw.stage(f"arm {i + 1} of 2: {arm}", i, 2)
            r = subprocess.run([str(FAKE), arm, "--n", "6", "--dt", "0.15"], capture_output=True, text=True, timeout=60)
            assert r.returncode == 0
    evs = _events(sink.read_text())
    assert evs[0]["event"] == "start" and evs[0]["stage"] == "arm 1 of 2: quad"
    assert evs[-1]["event"] == "done" and evs[-1]["exit_code"] == 0
    inner = [e for e in evs if e["detail"].get("inner")]
    assert inner, "no inner CLI event forwarded"
    assert any(e["stage"] == "arm 2 of 2: decimate" and e["detail"]["inner"]["cmd"] == "decimate" for e in inner)
    # the overall fraction of arm 2 sits in its half of the run
    assert all(0.5 <= e["overall"] <= 1.0 for e in evs if e["stage_index"] == 1)
    assert _max_in_window(evs) <= 10
    v = _validator()
    for e in evs:
        v.validate(e)
    assert "FYMESHER_PROGRESS" not in os.environ or os.environ["FYMESHER_PROGRESS"] != f"append:{fw._tmp}"


def test_forwarder_heartbeats_during_a_silent_stage(tmp_path):
    import time
    sink = tmp_path / "hb.jsonl"
    with R.Forwarder("x", str(sink)) as fw:
        fw.stage("silent", 0, 1)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if sum(e["event"] == "heartbeat" for e in _events(sink.read_text())) >= 2:
                break
            time.sleep(0.05)
    evs = _events(sink.read_text())
    hb = [e for e in evs if e["event"] == "heartbeat"]
    assert len(hb) >= 2 and all(e["fraction"] is None for e in hb)
    gaps = [b["t"] - a["t"] for a, b in zip(evs, evs[1:])]
    assert max(gaps) <= 1.5


def test_forwarder_off_is_a_no_op():
    before = os.environ.get("FYMESHER_PROGRESS")
    with R.Forwarder("x", None) as fw:
        fw.stage("a", 0, 1)
        assert os.environ.get("FYMESHER_PROGRESS") == before
    assert not fw.enabled


@pytest.mark.parametrize("script,args", [
    ("scripts/router/route.py", ["--in", "{inp}", "--budget", "100", "--out", "{out}", "--fymesher", "/nonexistent/fym"]),
    ("scripts/lod/make_lods.py", ["--in", "{inp}", "--out", "{out}", "--fymesher", "/nonexistent/fym"]),
    ("scripts/structure/run.py", ["--in", "/nonexistent/in.obj", "--out", "{out}", "--budget", "100"]),
])
def test_wrapper_scripts_end_their_stream_with_the_exit_code(tmp_path, script, args):
    inp = REPO / "examples" / "quickstart" / "icosphere.obj"
    ev = tmp_path / "ev.jsonl"
    argv = [a.format(inp=inp, out=tmp_path / "out") for a in args] + ["--progress", str(ev)]
    env = dict(os.environ)
    env.pop("FYMESHER_BIN", None)
    r = subprocess.run([sys.executable, str(REPO / script)] + argv, capture_output=True, text=True, timeout=120,
                       env=env, stdin=subprocess.DEVNULL)
    assert r.returncode != 0, r.stdout
    evs = _events(ev.read_text())
    assert evs and evs[-1]["event"] == "error", (r.stderr, ev.read_text())
    assert evs[-1]["exit_code"] == r.returncode


def test_route_arm_stage_names():
    if str(REPO / "scripts" / "router") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts" / "router"))  # route.py's own imports (purpose.py), as when run
    route = _load("route_p1_probe", REPO / "scripts" / "router" / "route.py")
    import io
    buf = io.StringIO()
    fw = R.Forwarder("route.py", None, sink=buf)
    route._PROGRESS = fw
    try:
        route._PROGRESS_PLANNED = 9
        route._progress_arm(2, "quad")
    finally:
        route._PROGRESS = None
    e = _events(buf.getvalue())[-1]
    assert e["stage"] == "arm 3 of 9: quad" and e["stage_index"] == 2 and e["stage_count"] == 9


def test_forwarder_multi_cli_stage_and_widening_stay_monotone(tmp_path):
    sink = tmp_path / "multi.jsonl"
    with R.Forwarder("route.py", str(sink)) as fw:
        fw.stage("arm 1 of 2: quad", 0, 2, calls=2)
        for sub in ("run", "bench-score"):
            r = subprocess.run([str(FAKE), sub, "--n", "4", "--dt", "0.06"], capture_output=True, text=True, timeout=30)
            assert r.returncode == 0
        # Simulate router widening from 2 planned stages to 4 after arm 1
        fw.stage("arm 2 of 4: decimate", 1, 4)
        for sub in ("run", "extra"):
            r = subprocess.run([str(FAKE), sub, "--n", "3", "--dt", "0.06"], capture_output=True, text=True, timeout=30)
            assert r.returncode == 0
    evs = _events(sink.read_text())
    v = _validator()
    for e in evs:
        v.validate(e)
    # Stage 0 fraction must aggregate across the 2 inner calls without dipping backwards on bench-score
    s0_fracs = [e["fraction"] for e in evs if e["stage_index"] == 0 and e["fraction"] is not None]
    assert len(s0_fracs) >= 2 and s0_fracs == sorted(s0_fracs), s0_fracs
    assert any(f > 0.5 for f in s0_fracs), s0_fracs
    # Stage 1 fraction (default calls=1 with an extra inner call) and whole-run overall must never go backwards
    s1_fracs = [e["fraction"] for e in evs if e["stage_index"] == 1 and e["fraction"] is not None]
    assert s1_fracs == sorted(s1_fracs), s1_fracs
    overalls = [e["overall"] for e in evs]
    assert overalls == sorted(overalls), overalls
    assert evs[-1]["event"] == "done" and evs[-1]["exit_code"] == 0


def _pid_alive(pid: int) -> bool:
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        state = st[st.rfind(")") + 2:].split()[0]
        if state == "Z":
            return False
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# A dedicated subreaper for ONE cancelled wrapper (never pytest itself): the wrapper's orphaned descendants are
# adopted here and waited for, so none stays Z under an outer strict supervisor. It only waits, never signals. A live
# survivor stays alive and, once this shim exits, passes to the outer supervisor where it is still visible.
_REAP_SHIM = """\
import ctypes, os, select, subprocess, sys, time
d = sys.argv[1]
if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
    sys.exit('prctl(PR_SET_CHILD_SUBREAPER) failed')

def put(name, value):
    with open(os.path.join(d, name + '.tmp'), 'w') as f:
        f.write(str(value))
    os.replace(os.path.join(d, name + '.tmp'), os.path.join(d, name))

with open(os.path.join(d, 'stdout'), 'wb') as o, open(os.path.join(d, 'stderr'), 'wb') as e:
    target = subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL, stdout=o, stderr=e, start_new_session=True)
put('pid', target.pid)
end = None
while True:
    try:
        pid, status = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        pid, status = None, None
    if pid:
        if pid == target.pid:
            put('rc', os.waitstatus_to_exitcode(status))
    elif end is not None:
        if pid is None or time.monotonic() > end:
            break
        time.sleep(0.01)
    elif select.select([0], [], [], 0.01)[0] and not os.read(0, 1):
        end = time.monotonic() + 2.0  # released by the fixture: bounded final drain
"""


class _ShimmedProc:
    """The Popen subset these tests use. `pid` is the TARGET's pid (signals go to it, not to the shim)."""

    def __init__(self, tmp_path: Path, cmd: list[str]):
        import time

        shim = tmp_path / "reap_shim.py"
        shim.write_text(_REAP_SHIM)
        self._dir = Path(tempfile.mkdtemp(prefix="reap", dir=tmp_path))  # one per call
        self.returncode = None
        self._shim = subprocess.Popen([sys.executable, str(shim), str(self._dir), *cmd], stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + 15.0
        while not (self._dir / "pid").exists() and self._shim.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if not (self._dir / "pid").exists():
            self.close()
            raise RuntimeError(f"reap shim did not start the target: rc={self._shim.returncode}")
        self.pid = int((self._dir / "pid").read_text())
        self.stderr = open(self._dir / "stderr")

    def poll(self):
        if self.returncode is None and (self._dir / "rc").exists():
            self.returncode = int((self._dir / "rc").read_text())
        return self.returncode

    def communicate(self, timeout: float):
        import time

        deadline = time.monotonic() + timeout
        while self.poll() is None:
            if time.monotonic() > deadline:
                raise subprocess.TimeoutExpired("shimmed target", timeout)
            time.sleep(0.01)
        return (self._dir / "stdout").read_text(), (self._dir / "stderr").read_text()

    def close(self):
        if hasattr(self, "stderr"):
            self.stderr.close()
        self._shim.stdin.close()
        self._shim.wait(timeout=10)


@pytest.fixture
def reaped(tmp_path):
    """Factory: run one command under its own reaping shim; released at teardown, after the test has asserted."""
    procs: list[_ShimmedProc] = []

    def start(cmd: list[str]) -> _ShimmedProc:
        procs.append(_ShimmedProc(tmp_path, cmd))
        return procs[-1]

    yield start
    for p in procs:
        p.close()


def test_reaped_can_start_more_than_one_target_in_one_test(reaped):
    for n in (1, 2):
        proc = reaped([sys.executable, "-c", f"print({n})"])
        out, err = proc.communicate(timeout=10)
        assert (proc.returncode, out) == (0, f"{n}\n"), err


def _observe_leaks(child_pid: int, grand_pid: int) -> tuple[bool, bool]:
    import time

    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline and (_pid_alive(child_pid) or _pid_alive(grand_pid)):
        time.sleep(0.05)
    return _pid_alive(child_pid), _pid_alive(grand_pid)


def _assert_no_leak(label: str, child_pid: int, grand_pid: int, child_leaked: bool, grand_leaked: bool) -> None:
    assert not child_leaked, f"{label} leaked orphan CLI child pid {child_pid}"
    assert not grand_leaked, f"{label} leaked orphan grandchild pid {grand_pid}"


def _publish_pids(pid_file: Path) -> str:
    # The test sends a signal as soon as the name appears. Close both PIDs before publishing it.
    return (
        f"path = {str(pid_file)!r}\n"
        "with open(path + '.part', 'w') as f:\n"
        "    f.write(f'{os.getpid()} {g.pid}\\n')\n"
        "os.replace(path + '.part', path)\n"
    )


@pytest.mark.parametrize("noop_kill", [False, True], ids=["real_kill", "mutant_noop_terminate_pgrp"])
def test_run_cli_cancel_leak_check_fails_when_terminate_pgrp_does_nothing(tmp_path, reaped, noop_kill):
    """Control for the reaping shim: with terminate_pgrp replaced by a no-op the leak assertion must still fail, on
    processes that are really alive; unmodified, it must pass."""
    import signal
    import time

    pid_file = tmp_path / "pids.txt"
    stub = tmp_path / "stub_fymesher.py"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, time\n"
        "g = subprocess.Popen(['sleep', '30'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        + _publish_pids(pid_file)
        + "time.sleep(30)\n"
    )
    stub.chmod(0o755)
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('r', {str(HERE / 'reader.py')!r})\n"
        "R = importlib.util.module_from_spec(spec)\n"
        "sys.modules['r'] = R\n"
        "spec.loader.exec_module(R)\n"
        + ("R.terminate_pgrp = lambda *a, **k: None\n" if noop_kill else "")
        + "try:\n"
        "    with R.CancelScope():\n"
        f"        R.run_cli([{str(stub)!r}])\n"
        "except R.CancelledSignal:\n"
        "    sys.exit(130)\n"
    )
    proc = reaped([sys.executable, str(driver)])
    t0 = time.monotonic()
    while not (pid_file.exists() and pid_file.read_text().endswith("\n")) and proc.poll() is None \
            and time.monotonic() - t0 < 15.0:
        time.sleep(0.05)
    assert pid_file.exists(), f"driver did not spawn CLI child: rc={proc.poll()} err={proc.stderr.read()}"
    child_pid, grand_pid = [int(x) for x in pid_file.read_text().split()]
    try:
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=10)
        leaked = _observe_leaks(child_pid, grand_pid)
        assert proc.returncode == 130, (proc.returncode, out, err)
        if noop_kill:
            assert leaked == (True, True), ("no live witness", child_pid, grand_pid, leaked)
            with pytest.raises(AssertionError, match="leaked orphan"):
                _assert_no_leak("mutant", child_pid, grand_pid, *leaked)
        else:
            _assert_no_leak("run_cli", child_pid, grand_pid, *leaked)
    finally:
        for p in (child_pid, grand_pid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


@pytest.mark.parametrize("kind", ["route", "make_lods", "structure"])
def test_cancelled_wrapper_kills_cli_children_no_orphan_and_emits_130(tmp_path, reaped, kind):
    import signal
    import time

    pid_file = tmp_path / "pids.txt"
    stub = tmp_path / "stub_fymesher.py"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys, time\n"
        "g = subprocess.Popen(['sleep', '30'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "t = os.environ.get('FYMESHER_PROGRESS')\n"
        "if t:\n"
        "    p = t[7:] if t.startswith('append:') else t\n"
        "    if not p.startswith('fd:') and p != 'stderr':\n"
        "        with open(p, 'a') as f:\n"
        "            f.write(json.dumps({'event':'start','t':0.01,'cmd':'stub','stage':'work','stage_index':0,"
        "'stage_count':1,'fraction':None,'overall':0.1,'eta_s':None,'detail':{}}) + '\\n')\n"
        + _publish_pids(pid_file)
        + "time.sleep(30)\n"
    )
    stub.chmod(0o755)
    ev = tmp_path / "ev.jsonl"
    out_dir = tmp_path / "out"
    if kind == "route":
        inp = REPO / "examples" / "quickstart" / "icosphere.obj"
        cmd = [sys.executable, str(REPO / "scripts/router/route.py"), "--in", str(inp), "--budget", "100",
               "--out", str(out_dir), "--fymesher", str(stub), "--progress", str(ev)]
    elif kind == "make_lods":
        sys.path.insert(0, str(REPO / "scripts/lod"))
        import glb_tools
        pos = b"".join(__import__("struct").pack("<3f", *p) for p in [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
            (2, 0, 0), (3, 0, 0), (2, 1, 0), (2, 0, 1),
        ])
        idx = __import__("struct").pack("<24I",
                                        0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3,
                                        4, 6, 5, 4, 5, 7, 5, 6, 7, 6, 4, 7)
        bin_b = pos + idx
        js = {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
            "buffers": [{"byteLength": len(bin_b)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                            {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                           "min": [0, 0, 0], "max": [3, 1, 1]},
                          {"bufferView": 1, "componentType": 5125, "count": 24, "type": "SCALAR"}],
        }
        inp = tmp_path / "in.glb"
        glb_tools.write_glb(inp, js, bin_b)
        cmd = [sys.executable, str(REPO / "scripts/lod/make_lods.py"), "--in", str(inp), "--out", str(out_dir),
               "--lods", "50", "--route", "keep-uv", "--fymesher", str(stub), "--progress", str(ev)]
    else:
        inp = REPO / "examples" / "quickstart" / "icosphere.obj"
        cmd = [sys.executable, str(REPO / "scripts/structure/run.py"), "--in", str(inp), "--out", str(out_dir),
               "--levels", "40", "--engine", "terms", "--fymesher", str(stub), "--progress", str(ev)]

    proc = reaped(cmd)
    t0 = time.monotonic()
    while not pid_file.exists() and proc.poll() is None and time.monotonic() - t0 < 15.0:
        time.sleep(0.05)
    assert pid_file.exists(), f"{kind} did not spawn CLI child: rc={proc.poll()} err={proc.stderr.read() if proc.poll() is not None else ''}"
    child_pid, grand_pid = [int(x) for x in pid_file.read_text().split()]
    try:
        # Send SIGTERM ONLY to the wrapper PID (not its process group)
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=10)
        child_leaked, grand_leaked = _observe_leaks(child_pid, grand_pid)
    finally:
        for p in (child_pid, grand_pid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
    exp_rc = (128 + signal.SIGTERM) if kind == "make_lods" else 130
    assert proc.returncode == exp_rc, (kind, proc.returncode, out, err)
    _assert_no_leak(kind, child_pid, grand_pid, child_leaked, grand_leaked)
    evs = _events(ev.read_text()) if ev.exists() else []
    assert evs and evs[-1]["event"] == "error", (kind, evs, err)
    assert evs[-1]["reason"] == "cancelled" and evs[-1]["exit_code"] == exp_rc, evs[-1]
    assert R.ProgressState().feed(evs[-1]).cancelled
    v = _validator()
    for e in evs:
        v.validate(e)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux /proc")
@pytest.mark.parametrize("module,name", [("progress/reader", "terminate_pgrp"), ("structure/fym_io", "_terminate_pgrp")])
def test_second_signal_inside_the_grace_leaves_no_survivor(tmp_path, module, name):
    """FYM-FIX213: run.py's own alarm fires inside the grace that a SIGTERM started. The group ignores SIGTERM, so
    only the SIGKILL ends it: it must be sent although the grace loop is left by an exception. The second member of
    the group is a child of this test, not of the leader, so the test reaps it and no zombie reaches a supervisor."""
    import signal
    import time

    class Second(BaseException):
        pass

    def on_alarm(*_):
        raise Second

    terminate = getattr(_load(f"fix213_{Path(module).name}", REPO / "scripts" / f"{module}.py"), name)
    ready = tmp_path / "ready"
    proc = subprocess.Popen(["sh", "-c", "trap '' TERM; : > \"$0\"; exec sleep 30", str(ready)],
                            preexec_fn=lambda: os.setpgid(0, 0))

    def join_group():
        os.setpgid(0, proc.pid)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    member = None
    previous = signal.signal(signal.SIGALRM, on_alarm)
    try:
        member = subprocess.Popen(["sleep", "30"], preexec_fn=join_group)
        pids = [proc.pid, member.pid]
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        with pytest.raises(Second):
            terminate(proc, grace_s=5.0)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and any(map(_pid_alive, pids)):
            time.sleep(0.02)
        assert [p for p in pids if _pid_alive(p)] == []
        assert proc.returncode == -signal.SIGKILL
        assert member.wait(timeout=2) == -signal.SIGKILL
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
        if member is not None:
            member.wait()


def test_reader_cli_exit_codes_and_bad_targets(tmp_path):
    with pytest.raises(ValueError):
        R.open_target("stdout")
    with pytest.raises(ValueError):
        R.open_target("-")
    f3 = tmp_path / "wt3.jsonl"
    f3.write_text(
        json.dumps({"event": "start", "t": 0.0, "cmd": "clean", "stage": "clean", "stage_index": 0, "stage_count": 1,
                    "fraction": None, "overall": 0.0, "eta_s": None, "detail": {}}) + "\n"
        + json.dumps({"event": "done", "t": 0.5, "cmd": "clean", "stage": "clean", "stage_index": 0, "stage_count": 1,
                      "fraction": 1.0, "overall": 1.0, "eta_s": 0.0, "detail": {}, "exit_code": 3}) + "\n"
    )
    assert R.main([str(f3)]) == 3


def _bin() -> str:
    b = os.environ.get("FYMESHER_BIN", "")
    if b and not Path(b).exists():
        pytest.fail(f"FYMESHER_BIN is set but does not exist: {b}")
    if not b:
        pytest.skip("FYMESHER_BIN not set")
    return b


def test_real_cli_events_match_the_schema_and_end_with_done(tmp_path):
    b = _bin()
    v = _validator()
    inp = REPO / "examples" / "quickstart" / "icosphere.obj"
    runs = [["decimate", str(inp), "-o", str(tmp_path / "d.obj"), "--target-faces", "300"],
            ["clean", str(inp), "-o", str(tmp_path / "c.obj")],
            ["info", str(inp)],
            ["decimate", "/nonexistent.obj", "-o", str(tmp_path / "x.obj"), "--target-faces", "3"]]
    for args in runs:
        rc, out, err, st = R.run_cli([b] + args, timeout=300)
        assert st.events >= 2, (args, err)
        assert st.finished and st.exit_code == rc, (args, rc, st.exit_code)
    # the stream itself, to a file
    ev = tmp_path / "ev.jsonl"
    r = subprocess.run([b, "decimate", str(inp), "-o", str(tmp_path / "e.obj"), "--target-faces", "300", "--progress",
                        str(ev)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    evs = _events(ev.read_text())
    for e in evs:
        v.validate(e)
    assert evs[-1]["event"] == "done" and evs[-1]["exit_code"] == 0
    assert _max_in_window(evs) <= 10
    assert [e["overall"] for e in evs] == sorted(e["overall"] for e in evs)


def test_make_lods_non_glb_input_with_progress_combines_io1_and_p1(tmp_path):
    b = _bin()
    v = _validator()
    inp = REPO / "examples" / "quickstart" / "icosphere.obj"
    ev = tmp_path / "lods_ev.jsonl"
    out_dir = tmp_path / "lods_out"
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts/lod/make_lods.py"), "--in", str(inp), "--out", str(out_dir),
         "--lods", "50", "--route", "keep-uv", "--fymesher", b, "--progress", str(ev)],
        capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL,
    )
    assert r.returncode == 0, r.stderr
    evs = _events(ev.read_text())
    assert len(evs) >= 3, evs
    for e in evs:
        v.validate(e)
    assert evs[0]["event"] == "start" and evs[0]["stage"].startswith("convert "), evs[0]
    assert evs[-1]["event"] == "done" and evs[-1]["exit_code"] == 0, evs[-1]
    assert [e["stage_index"] for e in evs] == sorted(e["stage_index"] for e in evs)
    assert [e["overall"] for e in evs] == sorted(e["overall"] for e in evs)


# ---------------------------------------------------------------- FYM-R5m: route.py --consolidate auto (FYM-R5 arm)
def _buried_box_obj(path: Path) -> Path:
    """A main box with a small closed box fully inside it: FYM-R5's `buried_under_main_body` signal fires."""
    lines: list[str] = []
    off = 0
    for lo, hi in (((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), ((0.4, 0.4, 0.4), (0.6, 0.6, 0.6))):
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    lines.append(f"v {x} {y} {z}")
        # vertex k = 4*ix + 2*iy + iz; outward-wound quads split in two triangles
        for a, b, c, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            lines.append(f"f {off + a + 1} {off + b + 1} {off + c + 1}")
            lines.append(f"f {off + a + 1} {off + c + 1} {off + d + 1}")
        off += 8
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("hang_on", ["visibility", "generated_consolidate_decimate.json"])
def test_cancelled_route_during_consolidation_kills_cli_children_no_orphan_no_output_and_emits_130(tmp_path, reaped,
                                                                                                   hang_on):
    """FYM-R5m: SIGTERM to route.py while the consolidation signal's `visibility` call or the consolidation
    candidate's `run` is in flight: exit 130, no orphan CLI child or grandchild, no routed mesh / route.json."""
    import signal
    import time

    real = _bin()
    pid_file = tmp_path / "pids.txt"
    stub = tmp_path / "stub_fymesher.py"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys, time\n"
        f"if not any({hang_on!r} in a for a in sys.argv[1:]):\n"
        f"    os.execv({real!r}, [{real!r}] + sys.argv[1:])\n"
        "g = subprocess.Popen(['sleep', '30'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        + _publish_pids(pid_file)
        + "time.sleep(30)\n"
    )
    stub.chmod(0o755)
    inp = _buried_box_obj(tmp_path / "buried.obj")
    ev = tmp_path / "ev.jsonl"
    out_dir = tmp_path / "out"
    cmd = [sys.executable, str(REPO / "scripts/router/route.py"), "--in", str(inp), "--budget", "12", "--k", "1",
           "--out", str(out_dir), "--fymesher", str(stub), "--consolidate", "auto", "--consolidate-rule", "r5",
           "--progress", str(ev)]  # FYM-R6: these tests pin FYM-R5's rule (its visibility call)
    proc = reaped(cmd)
    t0 = time.monotonic()
    while not pid_file.exists() and proc.poll() is None and time.monotonic() - t0 < 120.0:
        time.sleep(0.05)
    assert pid_file.exists(), f"route never reached {hang_on}: rc={proc.poll()} err={proc.stderr.read() if proc.poll() is not None else ''}"
    child_pid, grand_pid = [int(x) for x in pid_file.read_text().split()]
    try:
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=10)
        child_leaked, grand_leaked = _observe_leaks(child_pid, grand_pid)
    finally:
        for p in (child_pid, grand_pid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
    assert proc.returncode == 130, (proc.returncode, out, err)
    assert not child_leaked and not grand_leaked, (child_pid, grand_pid)
    assert not list(out_dir.glob("routed.*")) and not (out_dir / "route.json").exists(), sorted(out_dir.iterdir())
    evs = _events(ev.read_text())
    assert evs[-1]["event"] == "error" and evs[-1]["reason"] == "cancelled" and evs[-1]["exit_code"] == 130, evs[-1]
    want_stage = "consolidation signal" if hang_on == "visibility" else "generated_consolidate_decimate"
    assert any(want_stage in e["stage"] for e in evs), [e["stage"] for e in evs]
    v = _validator()
    for e in evs:
        v.validate(e)


def test_route_consolidate_auto_fired_progress_validates_ends_done_and_counts_the_arm(tmp_path):
    """FYM-R5m: a fired `--consolidate auto` route's progress stream: schema-valid, monotone overall, ends with done;
    the signal is its own stage and the consolidation candidate is one of the planned arm stages."""
    b = _bin()
    v = _validator()
    inp = _buried_box_obj(tmp_path / "buried.obj")
    ev = tmp_path / "ev.jsonl"
    out_dir = tmp_path / "out"
    r = subprocess.run([sys.executable, str(REPO / "scripts/router/route.py"), "--in", str(inp), "--budget", "12",
                        "--out", str(out_dir), "--fymesher", b, "--consolidate", "auto", "--consolidate-rule", "r5",
                        "--progress", str(ev)],  # FYM-R6: FYM-R5's rule fires on the buried box
                       capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    doc = json.loads((out_dir / "route.json").read_text())
    assert doc["consolidate"]["fired"] is True, doc["consolidate"]
    evs = _events(ev.read_text())
    for e in evs:
        v.validate(e)
    assert evs[-1]["event"] == "done" and evs[-1]["exit_code"] == r.returncode, (evs[-1], r.stderr)
    assert [e["overall"] for e in evs] == sorted(e["overall"] for e in evs)
    assert _max_in_window(evs) <= 10
    assert any(e["stage"] == "consolidation signal" for e in evs)
    arm_stages = [e for e in evs if "generated_consolidate_decimate" in e["stage"]]
    assert arm_stages and all(e["stage_count"] == len(doc["candidates"]) for e in arm_stages), (
        [(e["stage"], e["stage_count"]) for e in arm_stages], len(doc["candidates"]))


def test_lod351_no_eta_is_invented_while_the_stream_says_it_is_unknown():
    """FYM-LOD351: clean holds `overall` and sends detail.eta_unknown; neither the reader nor a wrapper guesses."""
    base = {"stage": "clean.seal", "fraction": None, "overall": 0.06, "eta_s": None, "detail": {"eta_unknown": True}}
    st = R.ProgressState()
    st.feed({"event": "progress", "t": 1.0, "stage": "load", "fraction": 0.5, "overall": 0.03, "eta_s": 30.0})
    st.feed(dict(base, event="start", t=2.0))
    st.feed(dict(base, event="heartbeat", t=3.0))
    assert st.eta_s is None and "ETA ?" in st.line()
    out = io.StringIO()
    fw = R.Forwarder("make_lods.py", None, stage_count=2, sink=out)
    fw.stage("LOD1", 1, 2)
    time.sleep(0.12)
    fw._consume(dict(base, event="progress", t=3.0, cmd="clean"))
    ev = json.loads(out.getvalue().splitlines()[-1])
    assert ev["eta_s"] is None and ev["detail"]["eta_unknown"] is True, ev
    time.sleep(0.12)
    fw._consume({"event": "done", "t": 4.0, "cmd": "clean", "stage": "write", "overall": 1.0, "exit_code": 0})
    ev = json.loads(out.getvalue().splitlines()[-1])
    assert ev["eta_s"] is not None and "eta_unknown" not in ev["detail"], ev
