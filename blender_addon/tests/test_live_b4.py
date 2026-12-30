"""FYM-B4: the Live debounce / cancel state machine (fake clock + fake jobs) and the real Job (process group killed on
cancel, work directory removed). No Blender."""

from __future__ import annotations

import contextlib
import json
import os
import select
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from fymesher_blender import live
from scripts._test_process import alive as _alive


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakeJob:
    def __init__(self, key, n, clock):
        self.key, self.n, self.clock = key, n, clock
        self.rc = None
        self.cancelled = False
        self.cleaned = False
        self.t0 = clock()

    def poll(self):
        return self.rc

    def cancel(self):
        self.cancelled = True
        self.cleanup()

    def cleanup(self):
        self.cleaned = True

    def elapsed(self):
        return self.clock() - self.t0


def make(clock):
    started, finished = [], []

    def start(key):
        j = FakeJob(key, len(started), clock)
        started.append(j)
        return j

    def finish(key, job):
        finished.append(job)
        return f"done {job.n}"

    return live.LiveScheduler(start, finish, debounce_s=0.6, clock=clock), started, finished


def test_burst_of_changes_gives_one_run_after_the_debounce():
    c = Clock()
    s, started, finished = make(c)
    for _ in range(5):
        c.t += 0.2  # each change within the debounce window of the previous one
        s.changed("ob|quad")
        s.tick()
    assert started == [] and s.status("ob|quad")[0] == "waiting"
    c.t += 0.59
    s.tick()
    assert started == []
    c.t += 0.02
    s.tick()
    assert len(started) == 1 and s.status("ob|quad")[0] == "running"
    started[0].rc = 0
    assert s.tick() is False
    assert [j.n for j in finished] == [0] and s.status("ob|quad")[:2] == ("done", "done 0")
    assert started[0].cleaned


def test_change_while_running_cancels_and_restarts():
    c = Clock()
    s, started, finished = make(c)
    s.run_now("ob|voxel")
    assert len(started) == 1
    c.t += 1.0
    s.changed("ob|voxel")
    assert started[0].cancelled and started[0].cleaned  # killed at once, not at the restart
    c.t += 0.3
    s.changed("ob|voxel")
    c.t += 0.61
    s.tick()
    assert len(started) == 2 and not started[1].cancelled
    started[1].rc = 0
    s.tick()
    assert [j.n for j in finished] == [1]  # the cancelled job is never finished (never imported)


def test_cancel_button_and_keys_are_independent():
    c = Clock()
    s, started, _ = make(c)
    s.run_now("a|quad")
    s.changed("b|quad")
    s.cancel("a|quad")
    assert started[0].cancelled and s.status("a|quad")[0] == "cancelled"
    c.t += 0.7
    s.tick()
    assert len(started) == 2 and started[1].key == "b|quad"
    s.cancel("b|quad")
    assert not s.active()
    s.cancel("never|quad")  # unknown key: no error, nothing cancelled
    assert s.status("never|quad")[0] == "idle"


def test_start_and_finish_errors_are_shown_not_raised():
    c = Clock()

    def start(key):
        raise ValueError("bad levels")

    s = live.LiveScheduler(start, lambda k, j: "x", clock=c)
    s.run_now("k")
    assert s.status("k")[:2] == ("error", "bad levels") and not s.active()

    jobs = []

    def start2(key):
        jobs.append(FakeJob(key, 0, c))
        return jobs[-1]

    def finish(key, job):
        raise RuntimeError("exit 3: watertight rule broken")

    s2 = live.LiveScheduler(start2, finish, clock=c)
    s2.run_now("k")
    jobs[0].rc = 3
    s2.tick()
    assert s2.status("k")[0] == "error" and "watertight" in s2.status("k")[1] and jobs[0].cleaned


def test_replaced_job_with_pending_signals(monkeypatch):
    for mask, alive in (("4000", True), ("0100", False)):
        monkeypatch.setattr(Path, "read_text", lambda self: f"State: R\nSigPnd: 0\nShdPnd: {mask}\n")
        assert _alive(os.getpid()) is alive


def _not_yet_zombie(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie is not alive
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split(") ")[1].split()[0] != "Z"
    except OSError:
        return False


# --- owner of the fixture processes (FYM-FIX129; test_progress_b5.py uses it too) --------------------------------------
#
#   pytest -> owner (subreaper) -> scenario (the test body; direct parent of the Job) -> job (own group) -> grandchild
#
# A killed job cannot wait for its child, so the dead child goes to the nearest subreaper. The owner is that one process:
# on SIGCHLD it immediately reaps only already-dead (Z) orphans declared with own(pid) (verified via /proc/<pid>/stat
# and waitid(P_PID, WEXITED|WNOHANG|WNOWAIT)) so held zombies do not look alive to killpg(pgid, 0) in live.py's
# group_empty(). It never sends a
# signal and never waits for a live child. When the scenario exits, the owner snapshots children immediately; only
# zombies and irrevocably killed children (K) qualify. A live or undeclared child fails and stays visible. The
# body runs in its own process, not in pytest.

_BODY_ASSERT_RC = 7  # the body raised AssertionError (any other failure of the scenario: another code)

_OWNER = textwrap.dedent("""
    import ctypes, json, os, select, signal, subprocess, sys, time
    spec = json.loads(sys.argv[1])
    sys.path[:] = spec['sys_path']
    from scripts._test_process import killed
    if ctypes.CDLL(None, use_errno=True).prctl(36, ctypes.c_ulong(1), 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        sys.exit('owner: PR_SET_CHILD_SUBREAPER failed')

    def children():
        out = {}
        for name in os.listdir('/proc'):
            if name.isdigit():
                try:
                    with open('/proc/' + name + '/stat') as fh:
                        f = fh.read().rsplit(') ', 1)[1].split()
                except OSError:
                    continue
                if int(f[1]) == os.getpid():
                    pid = int(name)
                    out[pid] = 'K' if f[0] != 'Z' and killed(pid) else f[0]
        return out

    def read_declared():
        if not os.path.exists(spec['pids']):
            return set()
        with open(spec['pids']) as fh:
            data = fh.read()
        out = set()
        for line in data.splitlines(True):
            if line.endswith(chr(10)):
                tok = line.strip()
                if tok.isdigit():
                    out.add(int(tok))
        return out

    def reap_if_zombie(pid):
        if pid <= 1:
            return False
        try:
            with open('/proc/' + str(pid) + '/stat') as fh:
                f = fh.read().rsplit(') ', 1)[1].split()
        except OSError:
            return False
        if int(f[1]) != os.getpid() or f[0] != 'Z':
            return False
        try:
            info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return False
        if info is None:
            return False
        try:
            return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG) is not None
        except ChildProcessError:
            return False

    r_fd, w_fd = os.pipe()
    os.set_blocking(r_fd, False)
    os.set_blocking(w_fd, False)
    signal.signal(signal.SIGCHLD, lambda *_: None)
    signal.set_wakeup_fd(w_fd, warn_on_full_buffer=False)

    reaped_early = []
    reaped_early_set = set()
    scenario = subprocess.Popen([sys.executable, '-c', spec['scenario'], sys.argv[1]], stdin=subprocess.DEVNULL,
                                stdout=sys.stderr)
    deadline = time.monotonic() + spec['timeout']
    rc = None
    while True:
        for pid in sorted(read_declared() - reaped_early_set - {scenario.pid}):
            if reap_if_zombie(pid):
                reaped_early.append(pid)
                reaped_early_set.add(pid)
        rc = scenario.poll()
        if rc is not None:
            break
        rem = deadline - time.monotonic()
        if rem <= 0:
            rc = None
            break
        select.select([r_fd], [], [], min(0.02, rem))
        try:
            while os.read(r_fd, 4096):
                pass
        except BlockingIOError:
            pass

    signal.set_wakeup_fd(-1)
    os.close(r_fd)
    os.close(w_fd)
    declared = read_declared()
    kids = children()  # Immediate snapshot: never wait for a live child to exit.
    print(json.dumps({'rc': rc, 'scenario': scenario.pid, 'declared': sorted(declared), 'kids': sorted(kids.items()),
                      'reaped_early': sorted(reaped_early)}),
          flush=True)
    sys.stdin.readline()  # the test has its verdict (or is gone: EOF)
    reaped = list(reaped_early)
    for pid in sorted(declared - reaped_early_set):
        if kids.get(pid) == 'K':  # already killed at the snapshot; collect its exit, never wait on a survivor
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
        if reap_if_zombie(pid):
            reaped.append(pid)
    try:
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        echild = False
    except ChildProcessError:
        echild = True
    print(json.dumps({'reaped': sorted(reaped), 'echild': echild}), flush=True)
""")

_SCENARIO = textwrap.dedent("""
    import importlib.util, json, os, pathlib, sys, traceback
    spec = json.loads(sys.argv[1])
    if not __debug__:
        sys.exit('scenario: asserts are disabled')
    sys.path[:] = spec['sys_path']
    ms = importlib.util.spec_from_file_location(spec['module'], spec['file'])
    mod = sys.modules[spec['module']] = importlib.util.module_from_spec(ms)
    ms.loader.exec_module(mod)

    def own(pid):
        assert int(pid) > 1
        fd = os.open(spec['pids'], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (str(int(pid)) + chr(10)).encode())
        finally:
            os.close(fd)

    try:
        getattr(mod, spec['body'])(pathlib.Path(spec['tmp']), own)
    except AssertionError:
        traceback.print_exc()
        sys.exit(spec['assert_rc'])
""")


@contextlib.contextmanager
def owned(body, tmp_path, *, timeout=60.0):
    """Run body(tmp_path, own) in a scenario process under an owner. Yields the owner's immediate snapshot when the
    scenario exits; afterwards only already-dead declared orphans may be reaped and no child may remain (ECHILD)."""
    log = tmp_path / "_owner.log"
    spec = {"scenario": _SCENARIO, "module": body.__module__, "file": body.__globals__["__file__"],
            "body": body.__name__, "tmp": str(tmp_path), "pids": str(tmp_path / "_owned_pids"),
            "timeout": timeout, "assert_rc": _BODY_ASSERT_RC, "sys_path": [str(x) for x in sys.path]}
    with open(log, "wb") as fh:
        p = subprocess.Popen([sys.executable, "-c", _OWNER, json.dumps(spec)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=fh, text=True)

    def answer(limit):
        ready = select.select([p.stdout], [], [], limit)[0]
        line = p.stdout.readline() if ready else ""
        assert line, f"the fixture owner gave no answer (exit {p.poll()})\n{log.read_text(errors='replace')}"
        return json.loads(line)

    rep = None
    try:
        rep = answer(timeout + 15)
        rep["kids"] = dict(rep["kids"])
        rep["log"] = log.read_text(errors="replace")
        yield rep
        p.stdin.write("reap\n")
        p.stdin.flush()
        end = answer(15)
        assert end["reaped"] == rep["declared"], (end, rep)
        assert end["echild"], f"the fixture left children unreaped: {rep}"
        assert p.wait(timeout=10) == 0
    finally:
        if rep is not None and rep["rc"] is None and p.poll() is None:
            os.kill(rep["scenario"], signal.SIGKILL)  # a hung scenario (already reported); the owner still holds its pid
        with contextlib.suppress(OSError):
            p.stdin.close()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()


def run_owned(body, tmp_path):
    """The body passes and every process it leaves behind is declared and already dead."""
    with owned(body, tmp_path) as rep:
        assert rep["rc"] == 0, f"scenario exit {rep['rc']}, children {rep['kids']}\n{rep['log']}"
        assert rep["declared"], "the body declared no child"
        assert set(rep["kids"].values()) <= {"Z", "K"}, rep
        assert not (set(rep["kids"]) & set(rep["reaped_early"])), rep
        assert set(rep["kids"]) | set(rep["reaped_early"]) == set(rep["declared"]), rep


def run_survivor(body, tmp_path, failing_line):
    """A mutant body fails at `failing_line` while the declared process is really alive under the owner."""
    with owned(body, tmp_path) as rep:
        alive = [pid for pid, state in rep["kids"].items() if state not in ("Z", "K")]
        try:
            assert rep["rc"] == _BODY_ASSERT_RC and failing_line in rep["log"], rep
            assert len(alive) == 1 and alive == rep["declared"] == list(rep["kids"]), rep
            assert _alive(alive[0])
        finally:  # the verdict is taken: the test (never the owner) ends the mutant's survivor and waits for Z
            for pid in set(alive) & set(rep["declared"]):
                os.kill(pid, signal.SIGKILL)
                deadline = time.monotonic() + 2.0
                while _not_yet_zombie(pid) and time.monotonic() < deadline:
                    time.sleep(0.01)


def _body_undeclared_orphan(tmp_path, own):
    code = ("import os, sys, time\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    os._exit(0)\n"
            "open(sys.argv[1], 'w').write(str(pid))\n"
            "end = time.monotonic() + 5\n"
            "while time.monotonic() < end:\n"
            "    with open(f'/proc/{pid}/stat') as fh:\n"
            "        if fh.read().rsplit(') ', 1)[1].split()[0] == 'Z':\n"
            "            break\n"
            "    time.sleep(0.01)\n"
            "else:\n"
            "    raise RuntimeError('child did not exit')\n")
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "orphan")], check=True, timeout=20)


def _body_outer_owner_sees_the_undeclared_orphan(tmp_path, own):
    inner = tmp_path / "inner"
    inner.mkdir()
    with pytest.raises(AssertionError, match="left children unreaped"):
        with owned(_body_undeclared_orphan, inner) as rep:
            pid = int((inner / "orphan").read_text())
            own(pid)  # declared to the OUTER owner only
            assert rep["rc"] == 0 and rep["declared"] == [] and rep["kids"] == {pid: "Z"}, rep


def test_owner_leaves_an_undeclared_orphan_to_the_outer_reaper(tmp_path):
    run_owned(_body_outer_owner_sees_the_undeclared_orphan, tmp_path)


def test_real_job_cancel_kills_the_process_group_and_removes_the_dir(tmp_path):
    run_owned(_body_cancel_kills_the_group, tmp_path)


def test_cancel_that_signals_only_the_leader_is_caught(tmp_path):
    run_survivor(_body_mutant_cancel_leader_only, tmp_path, "assert not _alive(j.pid) and not _alive(child)")


def _body_mutant_cancel_leader_only(tmp_path, own):
    os.killpg = os.kill  # this scenario process only: the signal reaches the leader, not its group
    _body_cancel_kills_the_group(tmp_path, own, grace=2.0)


def _body_cancel_kills_the_group(tmp_path, own, grace=10.0):
    wd = tmp_path / "job"
    wd.mkdir()
    # a parent that starts a child and both sleep: cancel must kill the child too (make_lods.py starts children)
    script = ("import os, subprocess, sys, time\n"
              "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
              "with open(sys.argv[1] + '.part', 'w') as f: f.write(str(c.pid))\n"
              "os.replace(sys.argv[1] + '.part', sys.argv[1])\n"
              "time.sleep(60)\n")
    pidf = tmp_path / "child.pid"
    j = live.Job([sys.executable, "-c", script, str(pidf)], str(wd), timeout_s=120).start()
    deadline = time.monotonic() + 20
    while not (pidf.exists() and pidf.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    child = int(pidf.read_text())
    own(child)
    assert _alive(j.pid) and _alive(child)
    j.cancel()
    deadline = time.monotonic() + grace
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(j.pid) and not _alive(child)
    assert not wd.exists()
    assert j.returncode in (-signal.SIGTERM, -signal.SIGKILL)


def test_real_job_output_timeout_and_memory_cap(tmp_path):
    j = live.Job([sys.executable, "-c", "print('{\"ok\": 1}'); import sys; sys.exit(3)"], str(tmp_path / "a"))
    j.start()
    deadline = time.monotonic() + 20
    while j.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert j.returncode == 3 and j.stdout().strip() == '{"ok": 1}' and j.elapsed() > 0
    j.cleanup()
    assert not (tmp_path / "a").exists()

    t = live.Job([sys.executable, "-c", "import time; time.sleep(30)"], str(tmp_path / "b"), timeout_s=0.3).start()
    deadline = time.monotonic() + 20
    while t.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert t.timed_out and t.returncode is not None and t.returncode < 0

    m = live.Job([sys.executable, "-c", "b = bytearray(600 * 1024 * 1024)"], str(tmp_path / "c"),
                 mem_cap_bytes=300 * 1024 * 1024).start()
    deadline = time.monotonic() + 20
    while m.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert m.returncode != 0 and "MemoryError" in m.stderr()


def test_scheduler_with_real_jobs_second_change_kills_the_first(tmp_path):
    jobs = []

    def start(key):
        d = tmp_path / f"run{len(jobs)}"
        jobs.append(live.Job([sys.executable, "-c", "import time; time.sleep(float(%r))" % ("30" if not jobs else
                                                                                               "0.2")], str(d)).start())
        return jobs[-1]

    s = live.LiveScheduler(start, lambda k, j: f"rc {j.returncode}", debounce_s=0.1)
    s.changed("k")
    deadline = time.monotonic() + 10
    while not jobs and time.monotonic() < deadline:
        s.tick()
        time.sleep(0.02)
    first = jobs[0]
    s.changed("k")
    assert not _alive(first.pid) and not Path(first.workdir).exists()
    deadline = time.monotonic() + 20
    while s.tick() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(jobs) == 2 and s.status("k")[:2] == ("done", "rc 0") and not Path(jobs[1].workdir).exists()


def test_memory_cap_never_above_an_existing_hard_limit(tmp_path):
    import resource

    code = ("import resource, subprocess, sys\n"
            "resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from fymesher_blender import live\n"
            "j = live.Job([sys.executable, '-c', 'import resource; print(resource.getrlimit(resource.RLIMIT_AS)[1])'],"
            " sys.argv[2], mem_cap_bytes=16 * 10 ** 9).start()\n"
            "j.proc.wait(); j.poll(); print('RC', j.returncode, 'OUT', j.stdout().strip())\n")
    r = subprocess.run([sys.executable, "-c", code, str(Path(live.__file__).parents[1]), str(tmp_path / "j")],
                       capture_output=True, text=True, timeout=60)
    assert f"RC 0 OUT {2 * 1024 ** 3}" in r.stdout, r.stdout + r.stderr
