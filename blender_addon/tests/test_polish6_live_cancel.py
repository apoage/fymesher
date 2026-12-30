"""FYM-POLISH6: Cancel / rerun / unregister of the Live scheduler never block the UI thread and never leave a process
group behind. Fake Popen + fake clock + fake os.killpg only: no real process is started."""
from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest

from fymesher_blender import live


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class World:
    """One process group: a leader (zombie until poll() reaps it) and an optional SIGTERM-ignoring grandchild."""

    def __init__(self, child_ignores_term=True):
        self.leader = "running"  # running | zombie | reaped
        self.leader_rc = None
        self.child = child_ignores_term  # True = alive
        self.ignores_term = child_ignores_term
        self.calls: list[int] = []
        self.sleeps: list[float] = []

    def killpg(self, pgid, sig):
        self.calls.append(int(sig))
        if sig == 0:
            if self.leader == "reaped" and not self.child:
                raise ProcessLookupError
            return
        if sig == signal.SIGTERM:
            if self.leader == "running":
                self.leader, self.leader_rc = "zombie", -signal.SIGTERM
            if not self.ignores_term:
                self.child = False
        elif sig == signal.SIGKILL:
            if self.leader == "running":
                self.leader, self.leader_rc = "zombie", -signal.SIGKILL
            self.child = False

    def getpgid(self, pid):
        if self.leader == "reaped":
            raise ProcessLookupError
        return pid


class FakeProc:
    pid = 4242

    def __init__(self, world):
        self.w = world
        self.returncode = None

    def poll(self):
        if self.w.leader in ("zombie", "reaped"):
            self.w.leader = "reaped"
            self.returncode = self.w.leader_rc
        return self.returncode


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(live.os, "killpg", w.killpg)
    monkeypatch.setattr(live.os, "getpgid", w.getpgid)
    return w


def make_job(world, clock, tmp_path, **kw):
    j = live.Job(["x"], str(tmp_path / "wd"), clock=clock, **kw)
    (tmp_path / "wd").mkdir(exist_ok=True)
    j.proc = FakeProc(world)
    j.t0 = clock()
    j.step_t0 = clock()
    return j


def test_timeout_with_term_ignoring_grandchild_escalates_to_sigkill_of_the_group(world, tmp_path):
    c = Clock()
    j = make_job(world, c, tmp_path, timeout_s=10)
    c.t = 111.0
    assert j.poll() is None and j.timed_out  # SIGTERM sent, leader gone, grandchild still alive: NOT finalized
    assert "SIGTERM" in j.signals_sent
    # the leader exited on SIGTERM but the group is not empty: the group gets SIGKILL, and the job ends once it is empty
    rc = j.poll()
    assert "SIGKILL" in j.signals_sent and world.child is False
    assert rc is None or rc == -signal.SIGTERM
    c.t = 112.0
    assert j.poll() == -signal.SIGTERM
    assert j.group_empty()


def test_poll_waits_for_the_group_even_when_sigkill_never_empties_it_then_gives_up(world, tmp_path, monkeypatch):
    c = Clock()
    j = make_job(world, c, tmp_path, timeout_s=10)
    monkeypatch.setattr(live.os, "killpg", lambda pg, sig: world.calls.append(int(sig)))  # never empties
    world.leader, world.leader_rc = "zombie", -9
    j.timed_out = True
    assert j.poll() is None
    c.t += live.FINAL_WAIT_S + 1
    assert j.poll() == -9  # given up: a stuck group cannot hang the timer forever


def test_poll_never_blocks_no_wait_calls(world, tmp_path):
    c = Clock()
    j = make_job(world, c, tmp_path, timeout_s=10)

    def boom(*a, **k):
        raise AssertionError("poll()/request_cancel() must not wait")

    j.proc.wait = boom
    c.t = 111.0
    j.poll()
    j.request_cancel()
    j.request_cancel()
    j.poll()


def test_second_cancel_keeps_the_earlier_deadline(world, tmp_path):
    c = Clock()
    j = make_job(world, c, tmp_path)
    j.request_cancel()
    first = j.kill_at
    assert first == c.t + live.AUTO_KILL_S
    c.t += 1.0
    j.request_cancel()  # second: 3 s after the first SIGTERM, earlier than +15
    second = j.kill_at
    assert second == 100.0 + live.SECOND_CANCEL_KILL_S
    c.t += 0.5
    j.request_cancel()  # a third one must not push the deadline back
    assert j.kill_at == second


def test_timeout_deadline_is_not_pushed_back_by_a_cancel(world, tmp_path):
    c = Clock()
    j = make_job(world, c, tmp_path, timeout_s=10)
    c.t = 111.0
    j.poll()  # timeout: SIGTERM, SIGKILL due KILL_GRACE_S ahead
    due = j.kill_at
    assert due == 111.0 + live.KILL_GRACE_S
    j.request_cancel()  # must not replace it by the later AUTO_KILL_S deadline
    assert j.kill_at == due


def test_changed_returns_without_waiting_and_hides_the_old_job(tmp_path, monkeypatch):
    c = Clock()
    s = live.LiveScheduler(lambda k: None, lambda k, j: "done", debounce_s=0.1, clock=c)
    stuck = World()  # a group that cannot be killed in this fake: changed() must still return quickly
    monkeypatch.setattr(live.os, "killpg", lambda pg, sig: stuck.calls.append(int(sig)))
    monkeypatch.setattr(live.os, "getpgid", stuck.getpgid)
    sleeps = []
    t = [0.0]
    monkeypatch.setattr(live, "_sleep", lambda d: (sleeps.append(d), t.__setitem__(0, t[0] + d)))
    monkeypatch.setattr(live, "_mono", lambda: t[0])
    j = make_job(stuck, c, tmp_path)
    s.slot("k").job = j
    s.changed("k")
    slot = s.slot("k")
    assert slot.job is None and slot.pending_since is not None and slot.state == "waiting"
    assert j.cancelled and "SIGKILL" in j.signals_sent
    assert sum(sleeps) <= 0.06  # a bounded quick reap, never the old 2 s / 5 s waits
    assert not Path(j.workdir).exists()
    assert slot.dying == [j] and s.tick() is True  # reaped by later ticks, not counted as the slot's job


def test_dying_job_is_reaped_on_a_later_tick_and_cleaned(world, tmp_path):
    c = Clock()
    s = live.LiveScheduler(lambda k: None, lambda k, j: "", clock=c)
    j = make_job(world, c, tmp_path)
    world.leader, world.leader_rc = "zombie", -9
    world.child = True  # group not yet empty after the leader is reaped
    j.cancelled = j._sigkill_sent = True  # the SIGKILL went out earlier
    s.slot("k").dying.append(j)
    assert s.tick() is True  # still dying: the timer must keep running
    world.child = False
    assert s.tick() is False
    assert not s.slot("k").dying and j.returncode is not None and not Path(j.workdir).exists()


def test_cancel_all_unregister_path_finishes_synchronously(world, tmp_path, monkeypatch):
    c = Clock()
    j = make_job(world, c, tmp_path)
    s = live.LiveScheduler(lambda k: j, lambda k, jj: "", clock=c)
    s.slot("k").job = j
    s.slot("k").state = "running"
    s.cancel_all()  # no tick afterwards
    assert s.slot("k").job is None and not s.active()
    assert world.leader == "reaped" and world.child is False  # process group gone
    assert j.returncode == -signal.SIGKILL
    assert not Path(j.workdir).exists()
    assert not s.slot("k").dying


def test_cancel_all_is_bounded_when_a_group_never_dies(tmp_path, monkeypatch):
    c = Clock()
    w = World()
    monkeypatch.setattr(live.os, "killpg", lambda pg, sig: w.calls.append(int(sig)))
    monkeypatch.setattr(live.os, "getpgid", w.getpgid)
    slept = []
    t = [0.0]
    monkeypatch.setattr(live, "_sleep", lambda d: (slept.append(d), t.__setitem__(0, t[0] + d)))
    monkeypatch.setattr(live, "_mono", lambda: t[0])
    j = make_job(w, c, tmp_path)
    s = live.LiveScheduler(lambda k: j, lambda k, jj: "", clock=c)
    s.slot("k").job = j
    s.cancel_all()
    assert sum(slept) <= 0.6 and w.calls.count(int(signal.SIGKILL)) >= 1
    assert not s.slot("k").dying and not Path(j.workdir).exists()


def test_poll_docstring_matches_behaviour():
    doc = live.Job.poll.__doc__
    assert "-15 or -9" in doc and "returncode\n        -9" not in doc


def test_module_has_no_blocking_waits_in_poll_changed_or_kill():
    import inspect

    for fn in (live.Job.poll, live.Job.request_cancel, live.LiveScheduler.changed, live.LiveScheduler._kill,
               live.LiveScheduler.tick):
        src = inspect.getsource(fn)
        assert ".wait(" not in src, fn.__name__
    assert os  # keep the import used


def test_cancel_all_shares_one_budget_over_six_slow_to_reap_groups(tmp_path, monkeypatch):
    """Every group needs real time to vanish: the unregister path waits CANCEL_REAP_S in total, not per slot."""
    c = Clock()
    worlds = {pid: World() for pid in range(5000, 5006)}

    def killpg(pg, sig):
        worlds[pg].calls.append(int(sig))  # SIGKILL is accepted but the group never vanishes

    monkeypatch.setattr(live.os, "killpg", killpg)
    monkeypatch.setattr(live.os, "getpgid", lambda pid: pid)
    t = [0.0]
    monkeypatch.setattr(live, "_sleep", lambda d: t.__setitem__(0, t[0] + d))
    monkeypatch.setattr(live, "_mono", lambda: t[0])
    s = live.LiveScheduler(lambda k: None, lambda k, j: "", clock=c)
    for pid, w in worlds.items():
        j = live.Job(["x"], str(tmp_path / f"wd{pid}"), clock=c)
        j.proc = FakeProc(w)
        j.proc.pid = pid
        j.t0 = j.step_t0 = c()
        s.slot(str(pid)).job = j
    s.cancel_all()
    assert t[0] < 0.6, t[0]
    assert all(int(signal.SIGKILL) in w.calls for w in worlds.values())
    assert not any(slot.job or slot.dying for slot in s.slots.values())


@pytest.mark.parametrize("path", ["poll", "reap"])
def test_leader_that_never_exits_is_given_up_after_final_wait(tmp_path, monkeypatch, path):
    c = Clock()
    w = World()
    monkeypatch.setattr(live.os, "killpg", lambda pg, sig: w.calls.append(int(sig)))  # uninterruptible: stays
    monkeypatch.setattr(live.os, "getpgid", w.getpgid)
    j = make_job(w, c, tmp_path)
    j.hard_kill()
    assert j.poll() is None and not j.reap(0.0)
    c.t += live.FINAL_WAIT_S + 1
    if path == "poll":
        assert j.poll() == -signal.SIGKILL
    else:
        assert j.reap(0.0) is True
    assert j.returncode == -signal.SIGKILL
