"""FYM-B5 without Blender: the progress stream reader / fold (recorded real-CLI streams + synthetic), the non-blocking
cancel (SIGTERM -> exit 130; a second Cancel = SIGKILL 3 s after the first), no orphan when the parent dies
(PR_SET_PDEATHSIG), a stalled reader, multi-step jobs, and the FYM-B5 command lines / report parsers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from fymesher_blender import commands, live, meshing, progress_view as pv

ROOT = Path(__file__).resolve().parents[2]
FX = Path(__file__).resolve().parent / "fixtures" / "b5"
FAKE_CLI = ROOT / "scripts" / "progress" / "fake_cli.py"
sys.path.insert(0, str(ROOT))
from scripts.progress import reader as ref  # noqa: E402  (the protocol's reference reader)
from scripts._test_process import alive as _alive  # noqa: E402
from test_live_b4 import run_owned, run_survivor  # noqa: E402  (the owner of orphaned fixture processes, FYM-FIX129)


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _events(name):
    return [json.loads(x) for x in (FX / name).read_text().splitlines() if x.strip()]


def test_alive_with_pending_signals(monkeypatch):
    for mask, alive in (("4000", True), ("0100", False)):
        monkeypatch.setattr(Path, "read_text", lambda self: f"State: R\nSigPnd: {mask}\nShdPnd: 0\n")
        assert _alive(os.getpid()) is alive


def _wait(cond, timeout=10.0, step=0.02):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if cond():
            return True
        time.sleep(step)
    return cond()


# --- the stream reader -------------------------------------------------------------------------------------------


def test_file_tail_waits_for_the_newline_and_skips_junk(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_bytes(b'{"event":"start","t":0,"stage":"load","stage_index":0,"stage_count":2,"overall":0}\n{"event":"pro')
    tail = pv.FileTail(str(p))
    assert [e["event"] for e in tail.read_events()] == ["start"]
    with open(p, "ab") as fh:
        fh.write(b'gress","t":0.5,"stage":"decimate","stage_index":1,"stage_count":2,"fraction":0.5,"overall":0.75}\n'
                 b"note: not json\n\n")
    evs = tail.read_events()
    assert [e["event"] for e in evs] == ["progress"] and evs[0]["overall"] == 0.75
    assert tail.read_events() == []
    assert pv.FileTail(str(tmp_path / "missing")).read_events() == []


def test_fold_agrees_with_the_reference_reader_on_recorded_streams():
    for name in ("decimate_armadillo_progress.jsonl", "clean_close_bunny_progress.jsonl"):
        st, fold = ref.ProgressState(), pv.ProgressFold()
        prev = 0.0
        for i, ev in enumerate(_events(name)):
            st.feed(ev)
            fold.feed(ev, now=float(i))
            assert fold.overall == pytest.approx(st.overall) and fold.overall >= prev
            assert (fold.stage, fold.stage_index, fold.stage_count) == (st.stage, st.stage_index, st.stage_count)
            if not st.finished:
                assert fold.eta_s == pytest.approx(st.eta_s) if st.eta_s is not None else fold.eta_s is None
            prev = fold.overall
        assert fold.finished and fold.exit_code == 0 and fold.overall == 1.0


def test_eta_only_for_decimate_uv_quad_and_working_without_a_fraction():
    dec = pv.ProgressFold()
    shown = []
    for i, ev in enumerate(_events("decimate_armadillo_progress.jsonl")[:-1]):
        dec.feed(ev, now=float(i))
        v = dec.view(now=float(i), elapsed=float(i), started=0.0)
        if ev["stage"] == "decimate" and v["eta_s"] is not None:
            shown.append(v["text"])
        if ev["stage"] == "load" and ev.get("fraction") is None:
            assert "working" in v["text"] and v["percent"] is None
    assert shown and all("ETA ~" in t for t in shown)
    cl = pv.ProgressFold()
    for i, ev in enumerate(_events("clean_close_bunny_progress.jsonl")[:-1]):
        cl.feed(ev, now=float(i))
        v = cl.view(now=float(i), elapsed=float(i), started=0.0)
        assert v["eta_s"] is None and "ETA" not in v["text"], v["text"]  # clean: coarse ETA, not shown
    assert pv.eta_allowed("run", "decimate.qem") and pv.eta_allowed("uv", "uv.pack")
    assert not pv.eta_allowed("voxel", "voxel") and not pv.eta_allowed("remesh", "remesh")
    # a wrapper's event: the inner command decides
    w = pv.ProgressFold().feed({"event": "progress", "t": 2.0, "cmd": "make_lods.py", "stage": "LOD1", "stage_index": 1,
                                "stage_count": 4, "fraction": 0.5, "overall": 0.4, "eta_s": 3.0,
                                "detail": {"inner": {"cmd": "decimate", "stage": "decimate"}}}, now=5.0)
    assert w.inner_cmd == "decimate" and "decimate decimate" in w.view(5.0, 2.0)["stage"]


def test_no_signal_after_five_silent_seconds():
    f = pv.ProgressFold()
    v = f.view(now=104.9, elapsed=4.9, started=100.0)
    assert not v["no_signal"] and "starting" in v["text"]
    assert f.view(now=105.1, elapsed=5.1, started=100.0)["no_signal"]  # nothing ever came
    f.feed({"event": "heartbeat", "t": 6.0, "cmd": "quad", "stage": "integer", "stage_index": 3, "stage_count": 8,
            "fraction": None, "overall": 0.4}, now=106.0)
    assert not f.view(now=110.9, elapsed=10.9, started=100.0)["no_signal"]
    v = f.view(now=111.2, elapsed=11.2, started=100.0)
    assert v["no_signal"] and "NO SIGNAL 5 s" in v["text"]
    f.feed({"event": "done", "t": 12, "cmd": "quad", "stage": "write", "stage_index": 7, "stage_count": 8,
            "fraction": 1.0, "overall": 1.0, "exit_code": 0}, now=112.0)
    assert not f.view(now=200.0, elapsed=100.0, started=100.0)["no_signal"]  # finished: never 'no signal'


def test_overall_never_runs_backwards_and_terminal_error():
    f = pv.ProgressFold()
    hi = 0.0
    for ov in (0.2, 0.5, 0.3, 0.6):
        f.feed({"event": "progress", "t": ov, "stage": "s", "overall": ov, "fraction": ov}, now=ov)
        hi = max(hi, ov)
        assert f.overall == hi
    f.feed({"event": "error", "t": 1.0, "stage": "s", "overall": 0.6, "exit_code": 130, "reason": "cancelled"},
           now=1.0)
    assert f.finished and f.exit_code == 130 and f.reason == "cancelled" and f.overall == pytest.approx(0.6)
    assert pv.cancel_message(130, ["SIGTERM"]) == "cancelled (exit 130, SIGTERM)"
    assert "signal 9" in pv.cancel_message(-9, ["SIGTERM", "SIGKILL"])
    assert pv.fmt_s(3725) == "1 h 02 min" and pv.fmt_s(75) == "1 min 15 s" and pv.fmt_s(4.25) == "4.2 s"


# --- the job: progress, cancel, orphans, stalls --------------------------------------------------------------------


def test_job_reads_the_progress_file_of_a_real_process(tmp_path):
    job = live.Job([sys.executable, str(FAKE_CLI), "decimate", "--n", "6", "--dt", "0.05"], str(tmp_path / "w"),
                   progress=True)
    job.start()
    assert job.argv_run[0][-2:] == ["--progress", str(tmp_path / "w" / "_progress.jsonl")]
    assert _wait(lambda: job.poll() is not None, 20)
    assert job.returncode == 0 and job.fold.finished and job.fold.exit_code == 0 and job.fold.events == 8
    assert job.view()["factor"] == 1.0
    job.cleanup()


def test_chain_starts_the_next_step_after_exit_0_and_stops_on_an_error(tmp_path):
    ok = [sys.executable, str(FAKE_CLI), "decimate", "--n", "2", "--dt", "0.02"]
    bad = [sys.executable, str(FAKE_CLI), "decimate", "--n", "2", "--dt", "0.02", "--fail"]
    job = live.Job(ok, str(tmp_path / "a"), progress=True, steps=[ok])
    job.start()
    assert _wait(lambda: job.poll() is not None, 20) and job.returncode == 0
    assert len(job.argv_run) == 2 and job.argv_run[1][-1].endswith("_progress_1.jsonl") and job.step == 1
    assert json.loads(job.stdout())["ok"] is True  # the first step's stdout, not mixed with the second
    job2 = live.Job(bad, str(tmp_path / "b"), progress=True, steps=[ok])
    job2.start()
    assert _wait(lambda: job2.poll() is not None, 20) and job2.returncode == 2 and len(job2.argv_run) == 1


_TRAP = textwrap.dedent("""
    import json, os, signal, sys, time
    mode = sys.argv[1]
    prog = sys.argv[sys.argv.index('--progress') + 1]
    if mode == 'clean':
        def h(*a):
            with open(prog, 'a') as fh:
                fh.write(json.dumps({"event": "error", "t": 1, "stage": "work", "overall": 0.1,
                                     "exit_code": 130, "reason": "cancelled"}) + "\\n")
            sys.exit(130)
        signal.signal(signal.SIGTERM, h)
    else:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready, set_ready = os.pipe()
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGTERM, signal.SIG_IGN) if mode != 'clean' else None
        os.write(set_ready, b'1')
        for _ in range(2400):  # short sleeps: a signal that lands just before a sleep is still handled
            time.sleep(0.05)
        os._exit(0)
    # not before the child runs: CPython drops a signal that reaches a forked child during its after-fork setup
    os.read(ready, 1)
    with open(prog, 'a') as fh:
        fh.write(json.dumps({"event": "start", "t": 0, "stage": "work", "overall": 0.0, "child": child}) + "\\n")
    print(child, flush=True)
    for _ in range(2400):
        time.sleep(0.05)
""")


def _trap_job(tmp_path, own, mode, clock=time.monotonic):
    """The job forks a child it never waits for: declared to the fixture owner with own(pid)."""
    script = tmp_path / "trap.py"
    script.write_text(_TRAP)
    job = live.Job([sys.executable, str(script), mode], str(tmp_path / f"w_{mode}"), progress=True, clock=clock)
    job.start()
    assert _wait(lambda: (job.read_progress() or job.fold.events) > 0, 10)
    assert _wait(lambda: job.stdout().endswith("\n"), 5)
    own(int(job.stdout().split()[0]))
    return job


def test_cancel_sends_sigterm_and_the_job_ends_with_exit_130_never_blocking(tmp_path):
    run_owned(_body_cancel_exit_130, tmp_path)


def _body_cancel_exit_130(tmp_path, own):
    sched = live.LiveScheduler(lambda k: _trap_job(tmp_path, own, "clean"), lambda k, j: "finished")
    sched.run_now("o|decimate")
    job = sched.slot("o|decimate").job
    child = int(job.stdout().split()[0])
    t0 = time.perf_counter()
    sched.request_cancel("o|decimate")
    assert time.perf_counter() - t0 < 0.1  # the button returns at once
    assert sched.slot("o|decimate").state == "cancelling"
    # Both processes exit on their own SIGTERM, in either order. A tick that reaps the leader while the grandchild is
    # still exiting (or not yet reaped) SIGKILLs the group and the message names SIGKILL too (seen under load). So do
    # not tick until the leader is dead (unreaped: poll() is its reaper) and the owner has reaped the grandchild.
    assert _wait(lambda: not _alive(job.pid) and not os.path.exists(f"/proc/{child}"), 30)
    assert _wait(lambda: not sched.tick(), 10)
    s = sched.slot("o|decimate")
    assert s.state == "cancelled" and s.last_exit == 130 and s.message == "cancelled (exit 130, SIGTERM)"
    assert not os.path.isdir(job.workdir)  # temp files removed, finisher never ran
    assert job.fold.exit_code == 130 and job.fold.reason == "cancelled"
    assert not _alive(child)


def test_second_cancel_kills_3_s_after_the_first_and_no_group_member_survives(tmp_path):
    run_owned(_body_second_cancel, tmp_path)


def test_a_kill_that_reaches_only_the_leader_is_caught(tmp_path):
    run_survivor(_body_mutant_second_cancel_leader_only, tmp_path, "assert child and _wait(lambda: not _alive(child)")


def _body_mutant_second_cancel_leader_only(tmp_path, own):
    os.killpg = os.kill  # this scenario process only: the signal reaches the leader, not its group
    _body_second_cancel(tmp_path, own, grace=0.0)


def _body_second_cancel(tmp_path, own, grace=0.0):
    clock = Clock(time.monotonic())
    job = _trap_job(tmp_path, own, "ignore", clock=clock)
    child = int(open(job._out).read().split()[0]) if _wait(lambda: os.path.getsize(job._out) > 0, 5) else None
    job.request_cancel()
    assert job.signals_sent == ["SIGTERM"] and job.kill_at == pytest.approx(clock.t + live.AUTO_KILL_S)
    clock.t += 1.0
    job.request_cancel()  # second press at 1 s: SIGKILL at first + 3 s
    assert job.kill_at == pytest.approx(clock.t - 1.0 + live.SECOND_CANCEL_KILL_S)
    time.sleep(0.3)
    assert job.poll() is None and _alive(job.pid)  # SIGTERM ignored, 3 s not yet reached
    clock.t += 2.5
    assert _wait(lambda: job.poll() is not None, 5)
    assert job.returncode == -signal.SIGKILL and job.signals_sent == ["SIGTERM", "SIGKILL"]
    assert child and _wait(lambda: not _alive(child), grace)  # the forked grandchild of the group is gone too
    job.cleanup()


def test_auto_kill_after_the_grace_without_a_second_cancel(tmp_path):
    run_owned(_body_auto_kill, tmp_path)


def _body_auto_kill(tmp_path, own):
    clock = Clock(time.monotonic())
    job = _trap_job(tmp_path, own, "ignore", clock=clock)
    child = int(job.stdout().split()[0])
    job.request_cancel()
    clock.t += live.AUTO_KILL_S + 0.1
    assert _wait(lambda: job.poll() is not None, 5) and job.returncode == -signal.SIGKILL
    assert not _alive(child)
    job.cleanup()


def test_no_orphan_when_the_parent_dies_without_cleanup(tmp_path):
    """Blender killed (SIGKILL, no atexit): PR_SET_PDEATHSIG = SIGTERM reaches the job's process."""
    run_owned(_body_parent_dies, tmp_path)


def test_a_job_without_pdeathsig_is_caught_as_an_orphan(tmp_path):
    run_survivor(_body_mutant_no_pdeathsig, tmp_path, "the job outlived its parent")


def _body_mutant_no_pdeathsig(tmp_path, own):
    _body_parent_dies(tmp_path, own, pdeathsig=False, grace=2.0)


def _body_parent_dies(tmp_path, own, pdeathsig=True, grace=10.0):
    pidfile = tmp_path / "pid"
    parent = tmp_path / "parent.py"
    parent.write_text(textwrap.dedent(f"""
        import os, sys, time
        sys.path.insert(0, {str(ROOT / 'blender_addon')!r})
        from fymesher_blender import live
        j = live.Job([sys.executable, '-c', 'import time; time.sleep(120)'], {str(tmp_path / 'pw')!r},
                     pdeathsig={pdeathsig!r})
        j.start()
        pidfile = {str(pidfile)!r}
        with open(pidfile + '.part', 'w') as f:
            f.write(str(j.pid))
        os.replace(pidfile + '.part', pidfile)
        time.sleep(120)
    """))
    p = subprocess.Popen([sys.executable, str(parent)], stdin=subprocess.DEVNULL)
    try:
        assert _wait(lambda: pidfile.exists() and pidfile.read_text().strip(), 20)
        child = int(pidfile.read_text())
        own(child)
        assert _alive(child)
        p.kill()
        p.wait(timeout=10)
        assert _wait(lambda: not _alive(child), grace), "the job outlived its parent"
    finally:
        if p.poll() is None:
            p.kill()


def test_stalled_reader_does_not_stall_the_job_and_catches_up(tmp_path):
    """The panel's timer does not run for 2 s (Blender busy): the job still runs to its end; the next tick reads every
    event (a file never pushes back on the writer)."""
    job = live.Job([sys.executable, str(FAKE_CLI), "decimate", "--n", "40", "--dt", "0.02"], str(tmp_path / "w"),
                   progress=True)
    t0 = time.monotonic()
    job.start()
    assert job.proc.wait(timeout=20) == 0  # nobody reads the stream meanwhile
    ran = time.monotonic() - t0
    assert ran < 10
    assert job.fold.events == 0
    assert job.poll() == 0 and job.fold.events == 42 and job.fold.finished
    job.cleanup()


def test_tick_duration_is_recorded_and_small_while_polling(tmp_path):
    sched = live.LiveScheduler(lambda k: live.Job([sys.executable, str(FAKE_CLI), "uv", "--n", "20", "--dt", "0.03"],
                                                  str(tmp_path / k.replace("|", "_")), progress=True).start(),
                               lambda k, j: "ok")
    sched.run_now("o|uv")
    assert _wait(lambda: not sched.tick(), 20, step=0.1)
    assert sched.slot("o|uv").state == "done" and len(sched.tick_ms) >= 3 and len(sched.finish_ms) == 1
    assert max(sched.tick_ms) < 100.0, sched.tick_ms


def test_kill_all_now_is_immediate(tmp_path):
    run_owned(_body_kill_all_now, tmp_path)


def _body_kill_all_now(tmp_path, own):
    sched = live.LiveScheduler(lambda k: _trap_job(tmp_path, own, "ignore"), lambda k, j: "")
    sched.run_now("o|quad")
    job = sched.slot("o|quad").job
    child = int(job.stdout().split()[0])
    t0 = time.perf_counter()
    sched.kill_all_now()
    assert time.perf_counter() - t0 < 0.5
    assert _wait(lambda: not _alive(job.pid), 5) and not os.path.isdir(job.workdir)
    assert job.proc.wait(timeout=5) == -signal.SIGKILL  # kill_now does not wait: reap our own direct child here
    assert not _alive(child)


# --- command lines and report parsers ------------------------------------------------------------------------------


def test_diagnose_cmd_and_summary_of_a_recorded_report():
    assert meshing.diagnose_cmd("fym", "in.glb", "d.json", "m.glb", self_intersections=True) == [
        "fym", "diagnose", "in.glb", "--json", "d.json", "--mark", "m.glb", "--self-intersections"]
    doc = json.loads((FX / "diagnose_bunny.json").read_text())
    s = meshing.diagnose_summary(doc)
    assert s["watertight"] is False and s["lines"][0].startswith("WATERTIGHT: no (69,451 faces, 1 parts, 223 boundary")
    assert [f["finding"] for f in s["findings"]] == ["boundary_loops", "open_sheet_components"]
    assert s["findings"][0]["count"] == 5 and s["findings"][0]["command"] == "fymesher clean <in> -o clean.glb"
    assert "boundary loops: 5 -> fymesher clean <in> -o clean.glb" in s["lines"]
    assert s["mark"]["written"] and s["mark"]["faces_per_class"] == {"boundary": 221}
    assert meshing.defect_class_of("defect_boundary.001") == "boundary"
    assert meshing.defect_class_of("context_ring") == "ring" and meshing.defect_class_of("Material") is None


def test_clean_close_prepass_and_generated_arguments(tmp_path):
    assert meshing.clean_close_params(False, True) == {}
    assert meshing.clean_close_params(True, False) == {"close": "outer"}
    assert meshing.clean_close_params(True, True) == {"close": "outer", "cut_nonmanifold": False}
    r = commands.clean_recipe("fair", True, extra=meshing.clean_close_params(True, True))
    assert r["steps"][0]["params"] == {"fill": "fair", "keep_closed": True, "close": "outer", "cut_nonmanifold": False}
    assert meshing.prepass_args("off") == [] and meshing.prepass_args("auto") == ["--prepass", "auto"]
    with pytest.raises(ValueError):
        meshing.prepass_args("fast")
    assert "positions only" in meshing.prepass_problem("decimate", "on", keep_uvs=True)
    assert meshing.prepass_problem("decimate", "on", keep_uvs=False) == ""
    assert "no --prepass" in meshing.prepass_problem("quad", "auto", cli_supports=False)
    assert meshing.prepass_problem("quad", "off", cli_supports=False) == ""
    assert "x1.27" in meshing.PREPASS_WARN["decimate"] and "x3.48" in meshing.PREPASS_WARN["quad"]
    root = tmp_path / "co"
    (root / "scripts" / "router").mkdir(parents=True)
    (root / "scripts" / "router" / "route.py").write_text("ap.add_argument('--k')\n")
    assert not meshing.route_supports_consolidate(root)
    with pytest.raises(ValueError, match="--consolidate"):
        meshing.router_cmd("py", root, "fym", "in.obj", "out", budget=100, generated=True)
    assert "--consolidate" not in meshing.router_cmd("py", root, "fym", "in.obj", "out", budget=100)
    (root / "scripts" / "router" / "route.py").write_text('ap.add_argument("--consolidate", choices=MODES)\n')
    assert meshing.router_cmd("py", root, "fym", "in.obj", "out", budget=100, generated=True)[-4:] == [
        "--consolidate", "auto", "--fymesher", "fym"]
    assert "enclosed" in meshing.GENERATED_TIP or "inner parts" in meshing.GENERATED_TIP


def test_r6_generated_choice_off_auto_on(tmp_path):
    """FYM-R6: 'Generated mesh' is Off / Auto / On (default Off): Auto = --consolidate auto, On = --consolidate on
    (needs a route.py with --consolidate-rule); the FYM-B5 bool True keeps meaning auto."""
    assert [k for k, _, _ in meshing.GENERATED_ITEMS] == list(meshing.GENERATED_MODES) == ["OFF", "AUTO", "ON"]
    root = tmp_path / "co"
    (root / "scripts" / "router").mkdir(parents=True)
    rp = root / "scripts" / "router" / "route.py"
    rp.write_text('ap.add_argument("--consolidate", choices=MODES)\n')  # an FYM-R5 router: auto only
    cmd = lambda g: meshing.router_cmd("py", root, "fym", "in.obj", "out", budget=100, generated=g)  # noqa: E731
    assert "--consolidate" not in cmd("OFF") and "--consolidate" not in cmd(False)
    assert cmd("AUTO")[-4:] == cmd(True)[-4:] == ["--consolidate", "auto", "--fymesher", "fym"]
    with pytest.raises(ValueError, match="FYM-R6"):
        cmd("ON")
    rp.write_text('ap.add_argument("--consolidate", choices=MODES)\nap.add_argument("--consolidate-rule")\n')
    assert meshing.route_supports_consolidate_on(root)
    assert cmd("ON")[-4:] == ["--consolidate", "on", "--fymesher", "fym"]
    with pytest.raises(ValueError):
        cmd("SOMETIMES")
    real = Path(__file__).resolve().parents[2]
    assert meshing.route_supports_consolidate_on(real)  # this checkout's router has --consolidate on


def test_cli_has_flag_reads_the_subcommand_help(tmp_path):
    fake = tmp_path / "fym"
    fake.write_text("#!/bin/sh\nif [ \"$1\" = decimate ]; then echo '      --prepass <PREPASS>'; fi\n"
                    "echo '      --progress <T>'\n")
    fake.chmod(0o755)
    assert meshing.cli_has_flag(str(fake), "decimate", "--prepass")
    assert not meshing.cli_has_flag(str(fake), "quad", "--prepass")
    assert not meshing.cli_has_flag(None, "quad", "--prepass")


def test_keep_uv_floor_from_a_report():
    doc = {"steps": [{"id": "dec", "decimate": [{"attributes": {"keep_uv_floor": {
        "charts": 96, "layout_floor_faces": 1180, "lock_floor_faces": 1234, "cause": "uv_layout",
        "message": "keep-UV floor: 96 charts need >= 1180 faces"}}}]}]}
    fl = meshing.keep_uv_floor(doc)
    assert fl["cause"] == "uv_layout"
    assert meshing.keep_uv_floor_line(fl, asked=500, got=1301) == (
        "keep-UV floor 1,234 faces (cause: uv_layout; 96 charts); asked 500, got 1,301")
    assert meshing.keep_uv_floor({"budget_reached": True}) is None and meshing.keep_uv_floor_line(None) == ""


def test_mesh_file_faces_without_loading(tmp_path):
    ply = tmp_path / "a.ply"
    ply.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 8\nproperty float x\n"
                    b"element face 12\nproperty list uchar int vertex_indices\nend_header\n\x00\x01")
    assert meshing.mesh_file_faces(ply) == (12, "PLY header")
    obj = tmp_path / "a.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nvt 0 0\nf 2 4 3\n# f 9 9 9\n")
    assert meshing.mesh_file_faces(obj)[0] == 2
    obj.write_text("f 1 2 3\nf 1 3 4\n")
    assert meshing.mesh_file_faces(obj)[0] == 2
    gltf = tmp_path / "a.gltf"
    gltf.write_text(json.dumps({"meshes": [{"primitives": [{"indices": 0, "attributes": {"POSITION": 1}},
                                                           {"attributes": {"POSITION": 1}}]}],
                                "accessors": [{"count": 36}, {"count": 9}]}))
    assert meshing.mesh_file_faces(gltf)[0] == 12 + 3
    assert meshing.mesh_file_faces(tmp_path / "a.stl")[0] is None
    assert meshing.file_space("x.PLY") == "world_raw" and meshing.file_space("x.glb") == "world_obj"


def test_preview_cmd_and_export_fit():
    assert meshing.preview_cmd("fym", "full.glb", "p.obj", 200000) == [
        "fym", "decimate", "full.glb", "-o", "p.obj", "--target-faces", "200000", "--allow-open"]
    with pytest.raises(ValueError):
        meshing.preview_cmd("fym", "a", "b", 2)
    a, b = meshing.export_fit([(100_000, 1.2), (400_000, 4.2)])
    assert a == pytest.approx(0.2) and b == pytest.approx(1e-5)
