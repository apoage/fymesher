"""FYM-FIX135: on timeout / cancel `arms.run_bounded` gives the arm's group SIGTERM, a bounded grace, then SIGKILL.

The fake arm owns a witness process in its OWN session, which no group kill can reach: only the arm's SIGTERM cleanup
ends it. Without the grace the arm dies first, so `reaped.json` is missing and the witness is still alive.

FYM-FIX137, process ownership: the real run_bounded runs in a driver process (this file as a script) below a wait-only
owner:  pytest -> owner (subreaper) -> driver -> timeout -> time -> arm -> witness / leftover.
The driver samples every process the moment run_bounded returns or raises. A process that is live THEN is a survivor,
also when it exits by itself a moment later. The owner holds dead orphans as zombies until the test has made its
assertions, then reaps them. It never sends a signal; a test signals a survivor only after it has asserted that it is one.
"""
from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from baselines import arms  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc, prctl, timeout, prlimit")

TIMEOUT_S = 3  # leaves the fake arm time to start on a loaded machine
SIGKILLED = -int(signal.SIGKILL)

# Modes: reap = owns a witness and reaps it on SIGTERM; ignore = ignores SIGTERM; leave = exits 0 and leaves a child in
# its group; stray-live / stray-dead = exits 0 and leaves a child in another session that ready.json does not declare.
ARM = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
mode, work, life = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
# Lives until run_bounded has returned (the driver's "handoff" file) and then `life` seconds more.
LINGER = """
import os, sys, time
end = time.monotonic() + 120
while not os.path.exists(os.path.join(sys.argv[1], "handoff")) and time.monotonic() < end:
    time.sleep(0.005)
time.sleep(float(sys.argv[2]))
"""

def child(code, new_session):
    return subprocess.Popen([sys.executable, "-c", code, str(work), life], start_new_session=new_session,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

terms = []
signal.signal(signal.SIGTERM, signal.SIG_IGN if mode == "ignore" else lambda *_: terms.append(1))
doc = {"arm": os.getpid(), "time": os.getppid(), "timeout": os.getpgrp()}
if mode == "reap":
    witness = child("import time; time.sleep(120)", True)
    doc["witness"] = witness.pid
elif mode == "leave":
    doc["leftover"] = child(LINGER, False).pid
elif mode.startswith("stray"):
    (work / "stray").write_text(str(child(LINGER if mode == "stray-live" else "pass", True).pid))
print("before", flush=True)
tmp = work / "ready.tmp"
tmp.write_text(json.dumps(doc))
tmp.rename(work / "ready.json")
if mode not in ("reap", "ignore"):
    sys.exit(0)
end = time.monotonic() + 120
while not terms and time.monotonic() < end:
    time.sleep(0.02)
time.sleep(0.5)  # a cleanup that takes a moment: an immediate SIGKILL always wins against it
witness.terminate()
witness.wait()
print("after", flush=True)
(work / "reaped.json").write_text(json.dumps({"terms": len(terms)}))
'''


# --- process state ----------------------------------------------------------------------------------------------------

def _sample(pid: int, work: Path) -> str:
    """One look, no waiting. "gone": no such process, or a reused pid (the work dir is not in its command line);
    "dead": zombie; "dying": SIGKILL is pending or its memory is already released, so it runs no more code of its own;
    "live": everything else."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()  # before the state, so that a live one is never "dying"
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except (FileNotFoundError, ProcessLookupError):
        return "gone"
    if cmdline and os.fsencode(str(work)) not in cmdline:
        return "gone"
    status = dict(line.split(":", 1) for line in lines if ":" in line)
    if status["State"].split()[0] in ("Z", "X"):
        return "dead"
    pending = int(status["SigPnd"], 16) | int(status["ShdPnd"], 16)
    return "dying" if not cmdline or pending & (1 << (signal.SIGKILL - 1)) else "live"


def _ppid(pid: int) -> int:
    return int(Path(f"/proc/{pid}/stat").read_bytes().rpartition(b")")[2].split()[1])  # bytes: any process name


def _descendants(root: int) -> list[int]:
    """Every descendant of `root`, zombies included."""
    parent: dict[int, int] = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                parent[int(name)] = _ppid(int(name))
            except OSError:
                continue  # exited meanwhile; if it was below the owner, the owner's report still has it
    found = []
    for pid in parent:
        up = parent[pid]
        while up in parent and up != root:
            up = parent[up]
        if up == root:
            found.append(pid)
    return found


# --- driver (child process): the real run_bounded, then the boundary sample ------------------------------------------

def _interrupt_when_ready(monkeypatch, work: Path) -> None:
    """Raise one KeyboardInterrupt inside run_bounded's wait loop once the arm is ready (what the handlers do)."""
    real = arms._has_exited_unreaped
    fired: list[int] = []

    def poll(proc):
        if not fired and (work / "ready.json").exists():
            fired.append(1)
            raise KeyboardInterrupt("test cancel")
        return real(proc)

    monkeypatch.setattr(arms, "_has_exited_unreaped", poll)


def _spy_signals(monkeypatch) -> list[tuple[str, int, int]]:
    sent: list[tuple[str, int, int]] = []
    real_kill, real_killpg = os.kill, os.killpg

    def kill(pid, sig):
        sent.append(("kill", pid, int(sig)))
        real_kill(pid, sig)

    def killpg(pgid, sig):
        sent.append(("killpg", pgid, int(sig)))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(os, "killpg", killpg)
    return sent


def _drive(work: Path, spec: dict) -> None:
    script = work / "fake_arm.py"
    script.write_text(ARM, encoding="utf-8")
    cmd = [sys.executable, str(script), spec["mode"], str(work), str(spec["life"])]
    res = error = None
    with pytest.MonkeyPatch.context() as mp:
        if spec["disable"]:
            mp.setattr(arms, spec["disable"], lambda *_a, **_k: None)
        if spec["cancel"]:
            _interrupt_when_ready(mp, work)
        sent = _spy_signals(mp)
        t0 = time.monotonic()
        try:
            res = arms.run_bounded(cmd, work / "a.time", **spec["kwargs"])
        except KeyboardInterrupt as exc:
            error = str(exc)
        total = time.monotonic() - t0
        (work / "handoff").touch()
        # The boundary: declared processes first, then whatever else is below the owner.
        ready = work / "ready.json"
        pids = json.loads(ready.read_text()) if ready.exists() else {}
        states = {name: _sample(pid, work) for name, pid in pids.items()}
        tree = [pid for pid in _descendants(os.getppid()) if pid != os.getpid()]
    run = {"pids": pids, "states": states, "tree": tree, "sent": sent, "total": total, "error": error,
           "pgrp": os.getpgrp()}
    if res is not None:
        run["res"] = {"rc": res.rc, "stdout": res.stdout, "wall_s": res.wall_s}
    (work / "run.json").write_text(json.dumps(run))


def _driver_argv(work: Path, mode: str, *, cancel: bool = False, disable: str | None = None, life: float = 120,
                 **kwargs) -> list[str]:
    """`disable` names a function of `arms` to replace by a no-op; `kwargs` go to run_bounded."""
    spec = {"mode": mode, "cancel": cancel, "disable": disable, "life": life, "kwargs": kwargs}
    return [sys.executable, str(Path(__file__).resolve()), str(work), json.dumps(spec)]


# --- owner (wait-only subreaper), protocol from test_harness_run.py (FYM-FIX133) --------------------------------------

# Reports the target's PID, then its exit status (WNOWAIT: the PID stays pinned), and holds every dead child as a zombie
# until stdin reaches EOF. Then it reaps the children that are ALREADY dead and exits: 0 = no child left (ECHILD),
# 3 = a live survivor, which passes unharmed to the next ancestor (a strict runner sees it).
_OWNER_SRC = """\
import ctypes, json, os, signal, subprocess, sys

def say(**msg):
    sys.stdout.write(json.dumps(msg) + "\\n")
    sys.stdout.flush()

signal.signal(signal.SIGCHLD, signal.SIG_DFL)
libc = ctypes.CDLL(None, use_errno=True)
one, zero = ctypes.c_ulong(1), ctypes.c_ulong(0)
if libc.prctl(36, one, zero, zero, zero) != 0:  # PR_SET_CHILD_SUBREAPER
    raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
with open(sys.argv[1], "wb") as out, open(sys.argv[2], "wb") as err:
    target = subprocess.Popen(sys.argv[3:], stdin=subprocess.DEVNULL, stdout=out, stderr=err)
say(target=target.pid)
info = os.waitid(os.P_PID, target.pid, os.WEXITED | os.WNOWAIT)
target.returncode = info.si_status if info.si_code == os.CLD_EXITED else -info.si_status
say(rc=target.returncode)
sys.stdin.read()
reaped = {}
while True:
    try:
        pid, status = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        echild = True
        break
    if pid == 0:
        echild = False
        break
    reaped[pid] = os.waitstatus_to_exitcode(status)
say(reaped=reaped, echild=echild)
sys.exit(0 if echild else 3)
"""


def _owner_argv(work: Path, argv: list[str]) -> list[str]:
    work.mkdir()
    return [sys.executable, "-c", _OWNER_SRC, str(work / "out"), str(work / "err"), *argv]


class _Owner:
    """Test side of _OWNER_SRC. Until release() no PID the owner has adopted can be reused."""

    def __init__(self, work: Path, argv: list[str]):
        self.work = work
        self.target: int | None = None
        self.rc: int | None = None
        self.report: dict | None = None
        # Unbuffered: a buffered readline could swallow the next message and make select() miss it.
        self.p = subprocess.Popen(_owner_argv(work, argv), bufsize=0, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.target = self._read(30.0)["target"]
        except BaseException:
            self.close()
            raise

    def _read(self, timeout: float) -> dict:
        if not select.select([self.p.stdout], [], [], timeout)[0]:
            raise AssertionError(f"no message from the owner within {timeout} s")
        line = self.p.stdout.readline()
        if not line:
            self.p.wait(timeout=10)
            raise AssertionError(f"owner died (rc {self.p.returncode}): {self.p.stderr.read().decode()}")
        return json.loads(line)

    def wait_target(self, timeout: float = 90.0) -> int:
        self.rc = self._read(timeout)["rc"]
        return self.rc

    def output(self, name: str = "out") -> str:
        return (self.work / name).read_text(encoding="utf-8")

    def release(self) -> dict:
        """Let the owner reap its dead children; call this only after the test has made its liveness assertions."""
        if self.report is None:
            out, _ = self.p.communicate(timeout=30)  # closes stdin
            lines = out.splitlines()
            self.report = json.loads(lines[-1]) if lines else {}
        return self.report

    def close(self) -> None:
        """Survivors of a failed test are neither killed nor waited for: they stay visible to a strict runner."""
        if self.rc is None and self.target is not None and self.p.poll() is None:
            os.kill(self.target, signal.SIGKILL)  # the DRIVER hung (the test has failed); its PID is still pinned
        try:
            self.release()
        finally:
            if self.p.returncode is None:
                self.p.kill()
                self.p.wait()

    def __enter__(self) -> _Owner:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --- checks -----------------------------------------------------------------------------------------------------------

def _result(own: _Owner, work: Path) -> dict:
    assert own.wait_target() == 0, own.output("err")
    run = json.loads((work / "run.json").read_text())
    assert run["pids"], "the fake arm never got ready"
    return run


def _wait_ended(pid: int, work: Path, within_s: float = 10.0) -> None:
    end = time.monotonic() + within_s
    while (state := _sample(pid, work)) in ("live", "dying"):
        assert time.monotonic() < end, f"process {pid} is still {state}"
        time.sleep(0.01)


def _assert_no_survivor(run: dict) -> None:
    """Judges the sample taken when run_bounded handed back, so a later natural exit cannot turn it green."""
    live = {name: run["pids"][name] for name, state in run["states"].items() if state == "live"}
    assert not live, f"survived run_bounded: {live}"
    undeclared = set(run["tree"]) - set(run["pids"].values())
    assert not undeclared, f"undeclared processes below the owner: {undeclared}"


def _release(own: _Owner, run: dict, work: Path) -> dict[int, int]:
    """Reap; returns pid -> exit status without the driver. Waits only for processes that were already dying at the
    boundary. Every reaped process must be a declared one, and none may be left."""
    for name, state in run["states"].items():
        if state == "dying":
            _wait_ended(run["pids"][name], work)
    report = own.release()
    assert report["echild"] is True, f"a process is still alive: {report}"
    assert own.p.returncode == 0
    reaped = {int(pid): rc for pid, rc in report["reaped"].items()}
    assert reaped.pop(own.target) == own.rc
    assert set(reaped) <= set(run["pids"].values()), f"undeclared processes were reaped: {reaped}, {run['pids']}"
    return reaped


def _assert_ended_then_release(own: _Owner, run: dict, work: Path, expected: dict[str, int]) -> None:
    """`expected`: name -> exit status of the orphans. The status shows HOW each one ended: an arm that was never
    killed and ended by itself does not have -SIGKILL."""
    _assert_no_survivor(run)
    reaped = _release(own, run, work)
    for name, rc in expected.items():
        assert reaped.get(run["pids"][name]) == rc, (name, reaped, run["pids"])


def _end_survivor(own: _Owner, pid: int, work: Path) -> None:
    """Test-owned cleanup, only after the test has asserted that `pid` survived."""
    assert _ppid(pid) == own.p.pid  # the owner's unreaped child, so the PID is pinned
    os.kill(pid, signal.SIGKILL)
    _wait_ended(pid, work)


# --- run_bounded ------------------------------------------------------------------------------------------------------

def test_timeout_lets_the_arm_reap_its_child(tmp_path):
    with _Owner(tmp_path / "owner", _driver_argv(tmp_path, "reap", timeout_s=TIMEOUT_S)) as own:
        run = _result(own, tmp_path)
        assert run["error"] is None
        assert (tmp_path / "reaped.json").exists(), "the arm was killed before its SIGTERM cleanup ended"
        assert json.loads((tmp_path / "reaped.json").read_text()) == {"terms": 1}
        assert run["states"]["witness"] == "gone"
        assert run["res"]["rc"] == 124 and arms.classify_rc(run["res"]["rc"]) == "timeout"
        assert run["res"]["stdout"].split() == ["before", "after"]  # output written during the grace is kept
        _assert_ended_then_release(own, run, tmp_path, {"arm": 0})


def test_cancel_lets_the_arm_reap_its_child_and_signals_only_its_group(tmp_path):
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])  # in the caller's group
    try:
        with _Owner(tmp_path / "owner", _driver_argv(tmp_path, "reap", cancel=True, timeout_s=60)) as own:
            run = _result(own, tmp_path)
            assert run["error"] == "test cancel"
            assert (tmp_path / "reaped.json").exists(), "the arm was killed before its SIGTERM cleanup ended"
            assert json.loads((tmp_path / "reaped.json").read_text()) == {"terms": 1}
            assert run["states"]["witness"] == "gone"
            pgid = run["pids"]["timeout"]
            assert run["pgrp"] == os.getpgrp() != pgid  # run_bounded's caller shares the bystander's group
            assert run["sent"][0] == ["kill", pgid, int(signal.SIGTERM)]
            assert {target for _, target, _ in run["sent"]} == {pgid}, run["sent"]
            assert bystander.poll() is None
            _assert_ended_then_release(own, run, tmp_path, {"arm": 0})
    finally:
        bystander.kill()
        bystander.wait()


def test_timeout_kills_an_arm_that_ignores_sigterm_after_the_grace(tmp_path):
    grace = 2
    argv = _driver_argv(tmp_path, "ignore", timeout_s=TIMEOUT_S, kill_after_s=grace)
    with _Owner(tmp_path / "owner", argv) as own:
        run = _result(own, tmp_path)
        assert run["error"] is None
        res, total = run["res"], run["total"]
        assert res["rc"] == 124 and res["stdout"].split() == ["before"]
        assert total >= TIMEOUT_S + grace - 0.2
        assert total < 60  # bounded: the arm itself would run for 120 s
        assert res["wall_s"] <= total - grace + 0.2  # the grace is not part of the arm's wall clock
        _assert_ended_then_release(own, run, tmp_path, {"arm": SIGKILLED})


def test_cancel_kills_an_arm_that_ignores_sigterm_after_the_grace(tmp_path):
    with _Owner(tmp_path / "owner", _driver_argv(tmp_path, "ignore", cancel=True, timeout_s=60)) as own:
        run = _result(own, tmp_path)
        assert run["error"] == "test cancel"
        assert arms.CANCEL_GRACE_S - 0.2 <= run["total"] < 50  # ended by the cancel, not by timeout_s
        _assert_ended_then_release(own, run, tmp_path, {"arm": SIGKILLED})


@pytest.mark.parametrize("path", ["timeout", "cancel"])
def test_mutant_without_the_grace_leaves_a_live_witness(tmp_path, path):
    """Shows that the regressions above can fail: with the wait removed, the state they reject is what is left."""
    cancel = path == "cancel"
    argv = _driver_argv(tmp_path, "reap", cancel=cancel, disable="_await_group_exit",
                        timeout_s=60 if cancel else TIMEOUT_S)
    with _Owner(tmp_path / "owner", argv) as own:
        run = _result(own, tmp_path)
        assert run["error"] == ("test cancel" if cancel else None)
        assert not (tmp_path / "reaped.json").exists()
        arm, witness = run["pids"]["arm"], run["pids"]["witness"]
        assert run["states"]["witness"] == "live" and _sample(witness, tmp_path) == "live"
        assert run["states"]["arm"] != "live"
        with pytest.raises(AssertionError, match="survived run_bounded.*witness"):
            _assert_ended_then_release(own, run, tmp_path, {})
        assert own.report is None  # the failed check has not reaped anything
        _wait_ended(arm, tmp_path)  # it was dead or dying; the witness is the owner's child only after that
        _end_survivor(own, witness, tmp_path)
        reaped = _release(own, run, tmp_path)
        assert reaped[witness] == SIGKILLED
        assert reaped.get(arm, SIGKILLED) == SIGKILLED  # a dying /usr/bin/time can still reap its killed child itself


def test_normal_exit_still_kills_leftovers_at_once(tmp_path):
    with _Owner(tmp_path / "owner", _driver_argv(tmp_path, "leave", timeout_s=60)) as own:
        run = _result(own, tmp_path)
        assert run["error"] is None and run["res"]["rc"] == 0
        assert [(how, sig) for how, _, sig in run["sent"]] == [("killpg", int(signal.SIGKILL))]
        _assert_ended_then_release(own, run, tmp_path, {"leftover": SIGKILLED})


# --- the ownership checks themselves ----------------------------------------------------------------------------------

def test_owner_holds_a_dead_orphan_until_release_and_then_reaps_it(tmp_path):
    code = "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'pass', sys.argv[1]]).pid)"
    with _Owner(tmp_path / "owner", [sys.executable, "-c", code, str(tmp_path)]) as own:
        assert own.wait_target() == 0, own.output("err")
        orphan = int(own.output())
        _wait_ended(orphan, tmp_path)
        assert _sample(orphan, tmp_path) == "dead" and _ppid(orphan) == own.p.pid  # held, not reaped yet
        report = own.release()
    assert report == {"reaped": {str(own.target): 0, str(orphan): 0}, "echild": True}
    assert own.p.returncode == 0


@pytest.mark.parametrize("life", [0.2, 0.8])
def test_a_missed_kill_fails_even_if_the_child_soon_exits_by_itself(tmp_path, life):
    """The leftover lives `life` s past the return of run_bounded (_kill_group disabled). By the time of the check it is
    a zombie, and the check must still fail."""
    argv = _driver_argv(tmp_path, "leave", disable="_kill_group", life=life, timeout_s=60)
    with _Owner(tmp_path / "owner", argv) as own:
        run = _result(own, tmp_path)
        leftover = run["pids"]["leftover"]
        _wait_ended(leftover, tmp_path)
        assert _sample(leftover, tmp_path) == "dead"
        with pytest.raises(AssertionError, match="survived run_bounded.*leftover"):
            _assert_ended_then_release(own, run, tmp_path, {})
        assert own.report is None
        assert _release(own, run, tmp_path)[leftover] == 0  # its own exit: nobody signalled it


def test_a_missed_kill_of_a_long_lived_child_fails_and_the_owner_leaves_it_alive(tmp_path):
    """The inner owner is released at once (stdin = /dev/null) while the leftover lives: it must exit 3 and not touch
    it. The outer owner adopts the leftover, so this test can end it after the observation."""
    argv = _driver_argv(tmp_path, "leave", disable="_kill_group", timeout_s=60)
    with _Owner(tmp_path / "outer", _owner_argv(tmp_path / "inner", argv)) as own:
        assert own.wait_target() == 3, own.output("err")
        _, inner_rc, inner_report = (json.loads(line) for line in own.output().splitlines())
        assert inner_rc == {"rc": 0}, (tmp_path / "inner" / "err").read_text()
        run = json.loads((tmp_path / "run.json").read_text())
        leftover = run["pids"]["leftover"]
        assert inner_report["echild"] is False and str(leftover) not in inner_report["reaped"]
        assert _sample(leftover, tmp_path) == "live"
        with pytest.raises(AssertionError, match="survived run_bounded.*leftover"):
            _assert_ended_then_release(own, run, tmp_path, {})
        assert own.report is None
        _end_survivor(own, leftover, tmp_path)
        assert _release(own, run, tmp_path) == {leftover: SIGKILLED}


@pytest.mark.parametrize("mode", ["stray-live", "stray-dead"])
def test_an_undeclared_child_fails(tmp_path, mode):
    """The arm leaves a child in another session and does not declare it; run_bounded itself is unchanged."""
    with _Owner(tmp_path / "owner", _driver_argv(tmp_path, mode, life=0.2, timeout_s=60)) as own:
        run = _result(own, tmp_path)
        stray = int((tmp_path / "stray").read_text())
        assert stray in run["tree"] and stray not in run["pids"].values()
        with pytest.raises(AssertionError, match="undeclared processes below the owner"):
            _assert_ended_then_release(own, run, tmp_path, {})
        assert own.report is None
        _wait_ended(stray, tmp_path)
        with pytest.raises(AssertionError, match="undeclared processes were reaped"):  # the second, later net
            _release(own, run, tmp_path)
        assert own.report["echild"] is True and own.report["reaped"][str(stray)] == 0


if __name__ == "__main__":
    _drive(Path(sys.argv[1]), json.loads(sys.argv[2]))
