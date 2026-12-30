"""Asynchronous jobs and the 'Live' debounce / cancel state machine of the FYM-B4 Mesh panel (no bpy import).

`Job` runs ONE command line in its own process group (`start_new_session`), stdout / stderr go to files in the job's
work directory (no pipe can fill up and stall the child), and `cancel()` kills the whole group (SIGTERM, then SIGKILL
after a grace period: scripts such as make_lods.py start their own children) and removes the work directory.

`LiveScheduler` keeps one slot per key (`"<object>|<box>"`):
- `changed(key)`: a value changed. A running job of that key is cancelled at once; the key starts again `debounce_s`
  (0.6 s) after the LAST change (a burst of changes gives exactly one run).
- `run_now(key)`: the button: cancel a running job of that key and start at once.
- `cancel(key)`: the Cancel button: kill the job, forget a pending start.
- `tick()`: called from a timer (in Blender `bpy.app.timers`, every 0.1 s while `active()`): starts due keys, polls
  running jobs, calls `finish(key, job)` for a job that ended, and removes its work directory afterwards.

The clock is injectable, so the debounce / cancel logic is tested with a fake clock and fake jobs
(blender_addon/tests/test_live_b4.py) and with real processes (process group killed, work dir gone).
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from . import progress_view

DEBOUNCE_S = 0.6
TICK_S = 0.1
KILL_GRACE_S = 2.0
SECOND_CANCEL_KILL_S = 3.0  # a second Cancel: SIGKILL 3 s after the first SIGTERM (at once if that is already past)
FINAL_WAIT_S = 5.0  # after a SIGKILL of the group: give up waiting for it to vanish (uninterruptible process)
CANCEL_REAP_S = 0.5  # Job.cancel(): the most it waits after the SIGKILL
_mono = time.monotonic  # module-level so tests can fake real time
_sleep = time.sleep
REAP_QUICK_S = 0.05  # the scheduler's reap right after a SIGKILL (UI thread): the group normally dies within this
AUTO_KILL_S = 15.0  # a cancelled job still alive this long after SIGTERM gets SIGKILL without a second Cancel
PR_SET_PDEATHSIG = 1  # <linux/prctl.h>


def _preexec(nbytes: int, pdeathsig: bool = True):
    """A preexec function for the child: RLIMIT_AS to `nbytes` (when > 0; never above a hard limit already in place:
    a process may lower its hard limit, never raise it, and Blender itself may run under `prlimit --as`), and on Linux
    PR_SET_PDEATHSIG = SIGTERM, so the CLI gets SIGTERM (and cancels cleanly, exit 130) when Blender dies or is
    killed without running its exit handlers. Returns None when there is nothing to do."""
    import resource  # imported in the parent: nothing is imported between fork and exec

    cap = 0
    if nbytes and int(nbytes) > 0:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = int(nbytes) if hard == resource.RLIM_INFINITY else min(int(nbytes), hard)
    prctl = None
    if pdeathsig and sys.platform.startswith("linux"):
        try:
            import ctypes

            prctl = ctypes.CDLL(None, use_errno=True).prctl
        except (OSError, AttributeError):
            prctl = None
    if cap <= 0 and prctl is None:
        return None

    def apply():  # runs in the child between fork and exec
        if cap > 0:
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        if prctl is not None:
            prctl(PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
    return apply


def _mem_limit(nbytes: int):
    """Kept for callers of FYM-B4: the RLIMIT_AS part only."""
    return _preexec(nbytes, pdeathsig=False)


class Job:
    """One command line (or a chain of them: `steps`) in its own process group; outputs in `workdir` (owned: removed by
    cancel() / cleanup()).

    progress=True: every step gets `--progress <workdir>/_progress[_<i>].jsonl` appended (the FYM-P1 protocol; the CLI
    and the wrapper scripts all take it) and `poll()` folds the new lines into `self.fold` (progress_view.ProgressFold).
    A chain (`steps`: more command lines after `cmd`) starts the next step when one exits 0; any other exit ends it.
    """

    def __init__(self, cmd: Sequence[str], workdir: str, *, cwd: str | None = None, env: dict[str, str] | None = None,
                 timeout_s: float = 900.0, mem_cap_bytes: int = 0, clock: Callable[[], float] = time.monotonic,
                 data: dict[str, Any] | None = None, progress: bool = False,
                 steps: Sequence[Sequence[str]] | None = None, pdeathsig: bool = True):
        self.cmd = [str(c) for c in cmd]
        self.steps = [[str(c) for c in st] for st in (steps or [])]
        self.step = 0
        self.workdir = workdir
        self.cwd = cwd
        self.env = env
        self.timeout_s = float(timeout_s)
        self.mem_cap_bytes = int(mem_cap_bytes or 0)
        self.clock = clock
        self.data = dict(data or {})  # what the finisher needs (result paths, source name, ...)
        self.proc: subprocess.Popen | None = None
        self.t0: float | None = None
        self.t1: float | None = None
        self.step_t0: float | None = None
        self.returncode: int | None = None
        self.cancelled = False
        self.budget_missed = False  # FYM-BH1: a chain step exited 4 (written over budget)
        self.timed_out = False
        self.progress = bool(progress)
        self.pdeathsig = bool(pdeathsig)
        self.fold = progress_view.ProgressFold()
        self.tail: progress_view.FileTail | None = None
        self.cancel_requested_at: float | None = None
        self.kill_at: float | None = None
        self._sigkill_sent = False
        self._final_by: float | None = None
        self.signals_sent: list[str] = []
        self.argv_run: list[list[str]] = []  # the command lines really started (with --progress)
        self._out = os.path.join(workdir, "_stdout.txt")
        self._err = os.path.join(workdir, "_stderr.txt")

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    @property
    def n_steps(self) -> int:
        return 1 + len(self.steps)

    def progress_path(self, step: int | None = None) -> str:
        i = self.step if step is None else step
        name = progress_view.PROGRESS_FILE if i == 0 else f"_progress_{i}.jsonl"
        return os.path.join(self.workdir, name)

    def _argv(self, i: int) -> list[str]:
        base = self.cmd if i == 0 else self.steps[i - 1]
        return base + (["--progress", self.progress_path(i)] if self.progress else [])

    def _spawn(self, i: int) -> None:
        argv = self._argv(i)
        self.argv_run.append(argv)
        out = self._out if i == 0 else os.path.join(self.workdir, f"_stdout_{i}.txt")
        with open(out, "wb") as fo, open(self._err, "wb" if i == 0 else "ab") as fe:
            self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, cwd=self.cwd,
                                         env=self.env, start_new_session=True,
                                         preexec_fn=_preexec(self.mem_cap_bytes, self.pdeathsig))
        self.step = i
        self.step_t0 = self.clock()
        self.fold = progress_view.ProgressFold()
        self.tail = progress_view.FileTail(self.progress_path(i)) if self.progress else None

    def start(self) -> "Job":
        os.makedirs(self.workdir, exist_ok=True)
        self._spawn(0)
        self.t0 = self.step_t0
        return self

    def elapsed(self) -> float:
        if self.t0 is None:
            return 0.0
        return (self.t1 if self.t1 is not None else self.clock()) - self.t0

    def read_progress(self) -> int:
        """Fold the new complete lines of the progress file; returns how many events were read."""
        if self.tail is None:
            return 0
        evs = self.tail.read_events()
        now = self.clock()
        for ev in evs:
            self.fold.feed(ev, now)
        return len(evs)

    def view(self) -> dict[str, Any]:
        now = self.clock()
        return self.fold.view(now, self.elapsed(), started=self.step_t0 if self.step_t0 is not None else now,
                              step=(self.step, self.n_steps))

    def poll(self) -> int | None:
        """The exit code once the process (the chain) ended, else None; never blocks. A run past `timeout_s` gets
        SIGTERM (`timed_out`) and SIGKILL to the whole group at `kill_at` (KILL_GRACE_S later); the returncode is then
        the leader's own (-15 or -9). A requested cancel escalates to SIGKILL at `kill_at` too. While cancelled or
        timed out, the job only ends once the whole process group is gone (a SIGTERM-ignoring grandchild keeps it
        alive until the SIGKILL; after FINAL_WAIT_S past the SIGKILL it is given up on so a stuck group cannot hang)."""
        if self.returncode is not None or self.proc is None:
            return self.returncode
        self.read_progress()
        rc = self.proc.poll()
        now = self.clock()
        if rc is None and not self.timed_out and self.elapsed() > self.timeout_s:
            self.timed_out = True
            self._signal_group(signal.SIGTERM)
            due = now + KILL_GRACE_S
            self.kill_at = due if self.kill_at is None else min(self.kill_at, due)
        dying = self.cancelled or self.timed_out
        if dying and self.kill_at is not None and now >= self.kill_at and (rc is None or not self.group_empty()):
            self._sigkill()
        if rc is None and dying and self._final_by is not None and now >= self._final_by:
            rc = -int(signal.SIGKILL)  # the leader will not die (uninterruptible): give up on it and detach
        elif rc is not None and dying and not self.group_empty():
            self._sigkill()  # the leader is gone but a child lives on: SIGKILL the rest of the group
            if self._final_by is None or now < self._final_by:
                return None
        if rc in (0, 4) and not self.cancelled and not self.timed_out and self.step + 1 < self.n_steps:
            # FYM-BH1: exit 4 = written over its face budget: the chain goes on; the job ends with 4 unless a later
            # step fails (so the finish step still sees the miss)
            self.budget_missed = self.budget_missed or rc == 4
            self._spawn(self.step + 1)
            return None
        if rc == 0 and self.budget_missed:
            rc = 4
        if rc is not None:
            self.read_progress()
            self.returncode = rc
            self.t1 = now
        return self.returncode

    def _pgid(self) -> int | None:
        if self.proc is None:
            return None
        try:
            return os.getpgid(self.proc.pid)
        except ProcessLookupError:
            return self.proc.pid  # leader reaped; the group (pgid == leader pid) may still hold children

    def _signal_group(self, sig: int) -> None:
        pgid = self._pgid()
        if pgid is None:
            return
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        self.signals_sent.append(signal.Signals(sig).name)

    def request_cancel(self) -> None:
        """The Cancel button / Esc, never blocking: SIGTERM to the process group (the CLI cancels at its next
        checkpoint, removes its partial outputs and exits 130). A second request = SIGKILL 3 s after the first
        SIGTERM (at once when that is already past); without one, SIGKILL after AUTO_KILL_S. poll() does the rest."""
        if self.proc is None or self.returncode is not None:
            self.cancelled = True
            return
        now = self.clock()
        if self.cancel_requested_at is None:
            self.cancelled = True
            self.cancel_requested_at = now
            self._signal_group(signal.SIGTERM)
            due = now + AUTO_KILL_S
            self.kill_at = due if self.kill_at is None else min(self.kill_at, due)  # a timeout's deadline stays
        else:
            due = max(now, self.cancel_requested_at + SECOND_CANCEL_KILL_S)
            # an earlier deadline (first cancel, timeout, an earlier second cancel) is never pushed back
            self.kill_at = due if self.kill_at is None else min(self.kill_at, due)
            if now >= self.kill_at and not self._sigkill_sent:
                self._sigkill()

    def kill_now(self) -> None:
        """SIGKILL the whole group at once (Blender is exiting): no waiting."""
        if self.proc is not None and self.proc.poll() is None:
            self.cancelled = True
            self._signal_group(signal.SIGKILL)

    def _sigkill(self) -> None:
        """SIGKILL the whole group once; remembers when to stop waiting for it to vanish."""
        if self._sigkill_sent:
            return
        self._sigkill_sent = True
        self.kill_at = None
        self._final_by = self.clock() + FINAL_WAIT_S
        self._signal_group(signal.SIGKILL)

    def group_empty(self) -> bool:
        """True when no process of the job's group is left (a zombie leader counts until reaped by poll())."""
        pgid = self._pgid()
        if pgid is None:
            return True
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False

    def hard_kill(self) -> None:
        """SIGKILL the whole group now, never blocking (finish with reap())."""
        self.cancelled = True
        if self.proc is not None and self.returncode is None:
            self._sigkill()

    def reap(self, budget_s: float = 0.0) -> bool:
        """Wait at most `budget_s` for the leader to be reaped and the group to be empty, then finalize
        (returncode, t1). True when finished, or given up on after FINAL_WAIT_S past the SIGKILL; False = still dying."""
        if self.proc is None or self.returncode is not None:
            return True
        end = _mono() + max(0.0, budget_s)
        while True:
            rc = self.proc.poll()
            if rc is not None:
                if self.group_empty():
                    break
                self._sigkill()
            if self._final_by is not None and self.clock() >= self._final_by:
                break  # given up: a stuck leader or group
            if _mono() >= end:
                return False
            _sleep(0.005)
        rc = self.proc.returncode
        self.returncode = -int(signal.SIGKILL) if rc is None else rc
        self.t1 = self.clock()
        return True

    def cancel(self) -> None:
        """Kill the process group at once with SIGKILL, wait at most CANCEL_REAP_S for it to vanish and remove the work
        directory (bounded; the scheduler itself uses hard_kill() + reap(0) on later ticks instead)."""
        self.hard_kill()
        self.reap(CANCEL_REAP_S)
        self.cleanup()

    def stdout(self) -> str:
        return _read(self._out)

    def stderr(self) -> str:
        return _read(self._err)

    def cleanup(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


@dataclass
class Slot:
    pending_since: float | None = None
    job: Any = None
    state: str = "idle"  # idle | waiting | running | cancelling | done | error | cancelled
    message: str = ""
    last_exit: int | None = None  # the exit code of the last job that ended (130 = cancelled by the CLI itself)
    runs: int = 0
    cancelled_jobs: list = field(default_factory=list)
    dying: list = field(default_factory=list)  # killed jobs whose process group is not gone yet (not "active")


class LiveScheduler:
    """Debounce + cancel + poll. `start(key) -> started job` (raise to report an error); `finish(key, job) -> message`
    (raise to report an error). Jobs need poll(), cancel(), cleanup(), elapsed()."""

    def __init__(self, start: Callable[[str], Any], finish: Callable[[str, Any], str], *,
                 debounce_s: float = DEBOUNCE_S, clock: Callable[[], float] = time.monotonic):
        self.start_fn = start
        self.finish_fn = finish
        self.debounce_s = float(debounce_s)
        self.clock = clock
        self.slots: dict[str, Slot] = {}
        self.tick_ms: list[float] = []  # duration of each tick that finished no job (the UI-blocking cost of polling)
        self.finish_ms: list[float] = []  # duration of each tick that ran a finisher (imports a result)

    def slot(self, key: str) -> Slot:
        return self.slots.setdefault(key, Slot())

    # -- inputs ---------------------------------------------------------------------------------------------------
    def changed(self, key: str) -> None:
        s = self.slot(key)
        self._kill(s)
        s.pending_since = self.clock()
        s.state, s.message = "waiting", "waiting for more changes"

    def run_now(self, key: str) -> None:
        s = self.slot(key)
        self._kill(s)
        s.pending_since = None
        self._start(key, s)

    def cancel(self, key: str, reap_s: float = REAP_QUICK_S) -> None:
        s = self.slot(key)
        had = s.job is not None or s.pending_since is not None
        self._kill(s, reap_s)
        s.pending_since = None
        if had:
            s.state, s.message = "cancelled", "cancelled"

    def request_cancel(self, key: str) -> None:
        """The Cancel button / Esc: never blocks. A running job gets SIGTERM (a second call: SIGKILL after 3 s); the
        slot shows 'cancelling' until the process group is gone, then 'cancelled (exit 130)'. Nothing is imported
        from a cancelled job and its work directory is removed."""
        s = self.slot(key)
        s.pending_since = None
        if s.job is None:
            if s.state == "waiting":
                s.state, s.message = "cancelled", "cancelled (not started)"
            return
        if hasattr(s.job, "request_cancel"):
            s.job.request_cancel()
            s.state = "cancelling"
            n = len(getattr(s.job, "signals_sent", []))
            s.message = "cancelling: SIGTERM sent" if n <= 1 else "cancelling: SIGKILL scheduled"
        else:
            self.cancel(key)

    def cancel_running(self) -> int:
        """Esc: request_cancel on every running job; returns how many."""
        n = 0
        for k, s in list(self.slots.items()):
            if s.job is not None or s.pending_since is not None:
                self.request_cancel(k)
                n += 1
        return n

    def cancel_all(self) -> None:
        """Unregister path: SIGKILL every job and finish synchronously (at most ~0.5 s in total), work dirs removed;
        it does not rely on any later timer tick."""
        deadline = _mono() + CANCEL_REAP_S  # one budget for all slots: SIGKILL every group first, then wait
        for k in list(self.slots):
            self.cancel(k, reap_s=0.0)
        self.drain_dying(max(0.0, deadline - _mono()))

    def kill_all_now(self) -> None:
        """Blender is exiting: SIGKILL every running group at once (no waiting), remove the work directories."""
        for s in self.slots.values():
            for job in s.dying:
                job.hard_kill()
                job.cleanup()
            s.dying.clear()
            s.pending_since = None
            job, s.job = s.job, None
            if job is None:
                continue
            try:
                if hasattr(job, "kill_now"):
                    job.kill_now()
                else:
                    job.cancel()
            finally:
                job.cleanup()

    # -- timer ----------------------------------------------------------------------------------------------------
    def tick(self) -> bool:
        """One timer step; returns `active()`. Its duration goes to `tick_ms` (or `finish_ms` when it imported)."""
        t_start = time.perf_counter()
        finished_any = False
        now = self.clock()
        self._reap_dying(0.0)
        for key, s in list(self.slots.items()):
            if s.pending_since is not None and s.job is None and now - s.pending_since >= self.debounce_s:
                s.pending_since = None
                self._start(key, s)
            if s.job is not None and s.job.poll() is not None:
                job, s.job = s.job, None
                s.last_exit = getattr(job, "returncode", None)
                try:
                    if getattr(job, "cancelled", False) and getattr(job, "cancel_requested_at", None) is not None:
                        s.state = "cancelled"
                        s.message = progress_view.cancel_message(job.returncode, list(job.signals_sent))
                    else:
                        finished_any = True
                        s.message = self.finish_fn(key, job)
                        s.state = "done"
                except Exception as exc:  # noqa: BLE001 - shown in the panel; the timer keeps running
                    s.state, s.message = "error", str(exc)[-400:]
                finally:
                    job.cleanup()
            elif s.job is not None and s.state == "cancelling" and len(getattr(s.job, "signals_sent", [])) > 1:
                s.message = "cancelling: SIGKILL sent"
        ms = 1000.0 * (time.perf_counter() - t_start)
        (self.finish_ms if finished_any else self.tick_ms).append(ms)
        del self.tick_ms[:-5000], self.finish_ms[:-500]
        return self.active() or any(s.dying for s in self.slots.values())  # keep the timer until dying jobs are reaped

    def view(self, key: str) -> dict[str, Any] | None:
        """The progress view of the key's running job (None when nothing runs or the job has no progress)."""
        s = self.slots.get(key)
        if s is None or s.job is None or not hasattr(s.job, "view"):
            return None
        return s.job.view()

    def active(self) -> bool:
        return any(s.job is not None or s.pending_since is not None for s in self.slots.values())

    def status(self, key: str) -> tuple[str, str, float]:
        s = self.slots.get(key)
        if s is None:
            return "idle", "", 0.0
        return s.state, s.message, (s.job.elapsed() if s.job is not None else 0.0)

    # -- internals ------------------------------------------------------------------------------------------------
    def _kill(self, s: Slot, reap_s: float = REAP_QUICK_S) -> None:
        """Drop the slot's job at once (it is no longer active / pending). A real Job gets SIGKILL for its group and a
        reap of at most `reap_s`; if it is still dying it moves to `s.dying` and later ticks (or `drain_dying`)
        reap it and remove its work directory. Never waits the old 2 s / 5 s."""
        if s.job is not None:
            job, s.job = s.job, None
            if hasattr(job, "hard_kill") and hasattr(job, "reap"):
                job.hard_kill()
                job.cleanup()
                if not job.reap(reap_s):
                    s.dying.append(job)
            else:
                job.cancel()
            s.cancelled_jobs.append(job)
            del s.cancelled_jobs[:-8]  # keep the last few for the panel / tests

    def _reap_dying(self, budget_s: float = 0.0) -> None:
        for s in self.slots.values():
            for job in list(s.dying):
                if job.reap(budget_s):
                    s.dying.remove(job)
                    job.cleanup()

    def drain_dying(self, budget_s: float = 0.5) -> bool:
        """Finish every dying job within `budget_s` in total (SIGKILL already sent); True when none is left. Jobs
        still not gone after that are dropped from the list (their group has had its SIGKILL)."""
        end = _mono() + max(0.0, budget_s)
        while any(s.dying for s in self.slots.values()):
            self._reap_dying(0.0)
            if _mono() >= end:
                break
            _sleep(0.005)
        left = [j for s in self.slots.values() for j in s.dying]
        for s in self.slots.values():
            for job in s.dying:
                job.cleanup()
            s.dying.clear()
        return not left

    def _start(self, key: str, s: Slot) -> None:
        try:
            s.job = self.start_fn(key)
        except Exception as exc:  # noqa: BLE001
            s.job = None
            s.state, s.message = "error", str(exc)[-400:]
            return
        s.runs += 1
        s.state, s.message = "running", "running"
