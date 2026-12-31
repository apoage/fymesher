"""FYM-LOD1 tests for scripts/lod (make_lods.py, glb_tools.py, cheap_score.py splat core, the rule file).

Pure-python tests need neither the CLI nor Blender. CLI tests find the CLI like scripts/router/test_route.py
(FYMESHER_BIN set but missing = fail; truly absent = skip). Blender tests are opt-in (-m blender), like scripts/bake's;
bake.py takes the Blender lease itself, so do not wrap them in `orch-res run blender`.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scripts._test_process import survivor

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "bake"))
import cheap_score  # noqa: E402
import glb_tools  # noqa: E402
import make_lods  # noqa: E402
import test_bake as tb  # noqa: E402  (scripts/bake fixture writers: textured grid GLB, PNG bytes)
from fymesher_mcp import tools as _mcp_tools  # noqa: E402  (pytest.ini pythonpath: mcp)

MAKE = HERE / "make_lods.py"
TREE = make_lods.load_tree(make_lods.DEFAULT_TREE)


def _find_bin() -> str:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit:
        return explicit
    try:
        return _mcp_tools._bin()
    except FileNotFoundError:
        return ""


BIN = _find_bin()


def needs_cli(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if os.environ.get("FYMESHER_BIN") and not Path(BIN).exists():
            pytest.fail(f"FYMESHER_BIN is set but does not exist: {BIN}")
        if not BIN:
            pytest.skip(f"fymesher CLI truly absent; searched: {_mcp_tools._candidates()}")
        return fn(*a, **kw)
    return wrapper


def run(*args, env_extra=None, timeout=600, blender=False):
    env = os.environ.copy()
    env.update(env_extra or {})
    cmd = [sys.executable, str(MAKE), *map(str, args)]
    if blender:  # `timeout` is work: the slot is taken first, and make_lods.py's own leases pass through
        return tb.leased.run_leased(cmd, timeout, env)
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout, env=env)


def textured(tmp_path: Path, name="m.glb", grid=12, **kw) -> Path:
    import math
    return tb.write_glb(tmp_path / name, grid=grid, z_fn=lambda x, y: 0.15 * math.sin(3 * x) * math.cos(2 * y), **kw)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ targets / arguments
def test_lod_targets_percent_default_and_faces():
    t = make_lods.lod_targets(1000, None, None)
    assert [x["target"] for x in t] == [500, 250, 100, 40]
    assert [x["name"] for x in t] == ["LOD1", "LOD2", "LOD3", "LOD4"]
    f = make_lods.lod_targets(1000, None, "600,30")
    assert [x["target"] for x in f] == [600, 30] and f[0]["pct"] is None and f[1]["ratio"] == 0.03


@pytest.mark.parametrize("lods,faces,msg", [
    ("25,50", None, "decreasing"), ("50,50", None, "distinct"), ("0", None, "outside"), ("100", None, "outside"),
    ("x", None, "not a number"), (None, "1000", "not below"), (None, "3", "outside"),
    (",".join(str(99 - i) for i in range(17)), None, "1..16"),
])
def test_lod_targets_refusals(lods, faces, msg):
    with pytest.raises(make_lods.Refused, match=msg):
        make_lods.lod_targets(1000, lods, faces)


def test_help_mentions_routes_and_rule_file():
    r = run("--help")
    assert r.returncode == 0
    for word in ("--route", "keep-uv", "best", "--lods", "--faces", "--tex", "--sheet", "lod_tree.json"):
        assert word in r.stdout


# ------------------------------------------------------------------ rule file
def facts(**kw):
    f = {"bake_possible": True, "unbaked_features": False, "ratio": 0.1, "keep_uv_ok": True, "keep_uv_missed_pct": 0.0}
    f.update(kw)
    return f


@pytest.mark.parametrize("kw,rid,pick", [
    (dict(keep_uv_ok=False, keep_uv_missed_pct=None), "R1_keep_uv_failed", "bake"),
    (dict(bake_possible=False, keep_uv_missed_pct=50.0), "R2_not_bakeable", "keep-uv"),
    (dict(keep_uv_missed_pct=2.5), "R3_keep_uv_missed_budget", "bake"),
    (dict(keep_uv_missed_pct=2.0, unbaked_features=True), "R4_unbaked_material", "keep-uv"),
    (dict(unbaked_features=True, keep_uv_missed_pct=30.0), "R3_keep_uv_missed_budget", "bake"),
    (dict(ratio=0.5), "R5_mild_reduction", "keep-uv"),
    (dict(ratio=0.4), "R5_mild_reduction", "keep-uv"),
    (dict(ratio=0.39), "R6_default_bake", "bake"),
    (dict(ratio=0.25, bake_texels_per_tri=28.0), "R4b_texel_starved", "keep-uv"),
    (dict(ratio=0.25, bake_texels_per_tri=64.0), "R6_default_bake", "bake"),
    (dict(ratio=0.25, bake_texels_per_tri=28.0, keep_uv_missed_pct=5.0), "R3_keep_uv_missed_budget", "bake"),
])
def test_rule_file_first_match(kw, rid, pick):
    d = make_lods.evaluate_rules(TREE, facts(**kw))
    assert (d["id"], d["pick"]) == (rid, pick)


def test_rule_trace_records_measured_values():
    d = make_lods.evaluate_rules(TREE, facts(keep_uv_missed_pct=7.5))
    assert d["tests"] == [{"prop": "keep_uv_missed_pct", "op": ">", "value": 2.0, "measured": 7.5, "hit": True}]


def test_after_bake_rule_both_missed():
    f = make_lods.add_bake_facts(facts(keep_uv_missed_pct=275.0), {"ok": True, "missed_pct": 16.6})
    assert make_lods.evaluate_rules(TREE, f, "after_bake")["id"] == "R7_both_missed"
    f = make_lods.add_bake_facts(facts(keep_uv_missed_pct=275.0), {"ok": True, "missed_pct": 0.0})
    assert make_lods.evaluate_rules(TREE, f, "after_bake") is None
    f = make_lods.add_bake_facts(facts(), {"ok": False})
    assert f["bake_missed_pct"] is None and make_lods.evaluate_rules(TREE, f, "after_bake") is None


def test_rule_file_is_explicit_and_documented():
    raw = json.loads(make_lods.DEFAULT_TREE.read_text())
    props = " ".join(raw["measurable_properties"])
    for r in raw["rules"] + raw["after_bake"]:
        assert r["why"] and r["evidence"]
        for t in r["all"]:
            assert t["prop"] in props  # every property a rule reads is listed
    assert raw["default"]["pick"] == "bake"


@pytest.mark.parametrize("mut,msg", [
    (lambda d: d.update(schema="x"), "not a fymesher.lod_tree/1"),
    (lambda d: d["rules"][0].update(pick="voxel"), "pick keep-uv|bake"),
    (lambda d: d["rules"][0]["all"][0].update(op="~"), "bad test"),
    (lambda d: d.update(after_bake={}), "must be a list"),
])
def test_load_tree_refusals(tmp_path, mut, msg):
    d = json.loads(make_lods.DEFAULT_TREE.read_text())
    mut(d)
    p = tmp_path / "t.json"
    p.write_text(json.dumps(d))
    with pytest.raises(make_lods.Refused, match=msg):
        make_lods.load_tree(p)


# ------------------------------------------------------------------ --route best decision
def cand(missed, splat=None, mv=None):
    return {"ok": True, "missed_pct": missed, "cheap": {"splat_psnr": splat, "mean_vis": mv}}


def test_pick_best_budget_first_then_splat_then_mean_vis():
    assert make_lods.pick_best(cand(40.0, 35.0), cand(0.0, 20.0))["pick"] == "bake"
    assert make_lods.pick_best(cand(0.0, 30.0), cand(0.0, 31.0))["id"] == "best_splat_psnr"
    assert make_lods.pick_best(cand(0.0, 30.0), cand(0.0, 31.0))["pick"] == "bake"
    d = make_lods.pick_best(cand(0.0, 30.0, 1e-3), cand(0.0, 30.1, 2e-3))
    assert (d["id"], d["pick"]) == ("best_mean_vis", "keep-uv")
    assert make_lods.pick_best(cand(0.0, 30.0, 1e-3), {"ok": False})["id"] == "best_only"
    assert make_lods.pick_best(None, None)["pick"] is None
    assert make_lods.pick_best(cand(0.0), cand(0.0))["id"] == "best_tie"


# ------------------------------------------------------------------ cheap score core (numpy only)
def _cube_points(n, rng, colour):
    f = rng.integers(0, 6, n)
    p = rng.random((n, 3)) * 2 - 1
    ax = f // 2
    p[np.arange(n), ax] = np.where(f % 2 == 0, 1.0, -1.0)
    return p, np.tile(np.asarray(colour, float), (n, 1))


def test_splat_ignores_hidden_surfaces_and_sees_visible_change():
    rng = np.random.default_rng(0)
    shell = _cube_points(200000, rng, (120, 120, 120))
    inner = rng.random((50000, 3)) * 0.5 - 0.25  # a block inside the cube: never visible
    a = (np.r_[shell[0], inner], np.r_[shell[1], np.tile([255.0, 0, 0], (len(inner), 1))])
    b = (np.r_[shell[0], inner], np.r_[shell[1], np.tile([0.0, 0, 255], (len(inner), 1))])
    assert cheap_score.splat_psnr_points(a, b, res=64)["splat_psnr"] == 99.0
    c = (shell[0], shell[1] * 0.5)  # the visible surface darker: every view sees it
    r = cheap_score.splat_psnr_points(a, c, res=64)
    assert r["splat_psnr"] < 25 and len(r["splat_psnr_views"]) == 6


def test_cheap_score_help_runs_without_pil():
    r = subprocess.run([sys.executable, str(HERE / "cheap_score.py"), "--help"], capture_output=True, text=True,
                       timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "splat_psnr" in r.stdout


def test_cheap_score_applies_linear_base_color_factor_in_srgb():
    # glTF 2.0: baseColorTexture is sRGB, baseColorFactor is linear.
    # White texture (255) * linear factor 0.4 -> ~169.3 sRGB (NOT 255*0.4 = 102).
    out = cheap_score.apply_base_color_factor(np.array([[255.0, 255.0, 255.0]]), np.array([0.4, 0.4, 0.4]))
    assert 168.0 < float(out[0, 0]) < 171.0
    # Identity factor leaves sRGB unchanged
    src = np.array([[120.0, 80.0, 200.0]])
    assert np.allclose(cheap_score.apply_base_color_factor(src, np.array([1.0, 1.0, 1.0])), src, atol=1e-3)


def test_transplant_remaps_khr_texture_transform_texcoord(tmp_path):
    src = textured(tmp_path, "src_tt.glb")
    js, b = glb_tools.read_glb(src)
    js["materials"][0]["name"] = "MatTT"
    js["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] = {
        "KHR_texture_transform": {"scale": [2, 2], "texCoord": 1}
    }
    js["extensionsUsed"] = ["KHR_texture_transform"]
    glb_tools.write_glb(src, js, b)
    dj = json.loads(json.dumps(js))
    dj["materials"] = [{"name": "MatTT", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}}]
    for k in ("textures", "images", "extensionsUsed"):
        dj.pop(k)
    dst = tmp_path / "dst_tt.glb"
    glb_tools.write_glb(dst, dj, b)
    out = tmp_path / "out_tt.glb"
    rep = glb_tools.transplant_materials(src, dst, out)
    oj, _ = glb_tools.read_glb(out)
    tt = oj["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"]
    assert tt["texCoord"] == 0
    assert any("TEXCOORD_1" in w for w in rep["warnings"])


# ------------------------------------------------------------------ child lifetime
# A fake CLI that owns a sleep. It survives SIGTERM, never signals the sleep itself, and only waits for it: a missed
# kill therefore leaves a live sleep, and a killed one is reaped by its parent instead of becoming an orphaned zombie.
# The handler is a Python function, not SIG_IGN, because an ignored signal would be inherited by the sleep.
_OWNING_CLI = """\
import json, os, signal, subprocess, sys
pid_file, term_file, reaped_file = sys.argv[1:4]
signal.signal(signal.SIGTERM, lambda *_: open(term_file, "w").close())
child = subprocess.Popen(["sleep", "60"])
with open(pid_file + ".part", "w") as f:
    f.write(str(child.pid))
os.replace(pid_file + ".part", pid_file)
returncode = child.wait()
try:
    os.waitpid(-1, os.WNOHANG)
    echild = False
except ChildProcessError:
    echild = True
with open(reaped_file, "w") as f:
    json.dump({"returncode": returncode, "echild": echild}, f)
"""


def _write_owning_cli(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Write the fake CLI; return (executable, pid file, SIGTERM-received marker, reaped marker)."""
    pid_file, term_file, reaped_file = (tmp_path / n for n in ("grandchild.pid", "owner.term", "child.reaped"))
    source = tmp_path / "owning_cli.py"
    source.write_text(_OWNING_CLI)
    argv = [sys.executable, "-I", "-B", str(source), str(pid_file), str(term_file), str(reaped_file)]
    fake = tmp_path / "slow_fymesher"
    fake.write_text(f"#!/bin/sh\nexec {shlex.join(argv)}\n")  # the CLI's own arguments are dropped
    fake.chmod(0o755)
    return fake, pid_file, term_file, reaped_file


def _wait_for_file(path: Path, what: str) -> None:
    deadline = time.monotonic() + 10.0
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.is_file(), what


def _proc_identity(pid: int) -> tuple[str, int] | None:
    """(state, start time) of `pid`, None if it is gone. Deliberately independent of make_lods._pid_alive."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        return fields[0].decode(), int(fields[19])
    except (FileNotFoundError, ProcessLookupError):
        if Path("/proc/self/stat").exists():
            return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    return "?", 0


def _still_running(pid: int, start: int) -> bool:
    """True if the process first seen with `start` still runs (not a zombie, and the PID was not reused)."""
    now = _proc_identity(pid)
    return now is not None and now[0] != "Z" and now[1] == start


def _reap(*procs: subprocess.Popen) -> None:
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait()
        if p.stdout is not None:
            p.stdout.close()


def test_owning_fake_cli_does_not_kill_its_sleep(tmp_path):
    """Control for the SIGTERM test: a SIGTERM that reaches only the owner must leave the sleep alive and visible."""
    fake, pid_file, term_file, reaped_file = _write_owning_cli(tmp_path)
    owner = subprocess.Popen([str(fake)], stdin=subprocess.DEVNULL)
    pid = start = None
    try:
        _wait_for_file(pid_file, "slow_cli never started its grandchild")
        pid = int(pid_file.read_text())
        before = _proc_identity(pid)
        assert before is not None and before[0] != "Z"
        start = before[1]
        owner.send_signal(signal.SIGTERM)
        _wait_for_file(term_file, "owner never received SIGTERM")
        assert _still_running(pid, start), "the fixture killed its own child; it would hide a missed kill"
        assert owner.poll() is None and not reaped_file.exists()
        os.kill(pid, signal.SIGTERM)
        assert owner.wait(timeout=10) == 0
        assert json.loads(reaped_file.read_text()) == {"returncode": -signal.SIGTERM, "echild": True}
        assert not _still_running(pid, start)
    finally:
        if owner.poll() is None:
            if start is not None and _still_running(pid, start):
                os.kill(pid, signal.SIGKILL)
            try:
                owner.wait(timeout=5)
            except subprocess.TimeoutExpired:
                owner.kill()
                owner.wait()


def _record_signals(monkeypatch) -> list[int]:
    """Let every signal through, and record those that are not the liveness probe (0)."""
    sent: list[int] = []
    for name in ("kill", "killpg"):
        def send(pid, sig, _real=getattr(os, name)):
            if sig:
                sent.append(sig)
            return _real(pid, sig)
        monkeypatch.setattr(make_lods.os, name, send)
    return sent


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the process state from Linux /proc")
def test_kill_proc_tree_treats_unreaped_descendant_as_dead(monkeypatch):
    """A descendant that died from SIGTERM but is not reaped yet must not cause the 2 s wait and the SIGKILL round."""
    root = subprocess.Popen(["sleep", "60"], start_new_session=True)
    other = None
    try:
        other = subprocess.Popen(["sleep", "60"], start_new_session=True)  # stays our zombie: nothing here reaps it
        monkeypatch.setattr(make_lods, "_descendant_pids", lambda pid: [pid, other.pid])
        sent = _record_signals(monkeypatch)
        make_lods._kill_proc_tree(root)
        assert _proc_identity(other.pid)[0] == "Z"
        assert root.returncode == -signal.SIGTERM
        assert signal.SIGTERM in sent
        assert signal.SIGKILL not in sent, "an unreaped, already dead descendant was treated as alive"
        assert other.wait(timeout=5) == -signal.SIGTERM
    finally:
        _reap(*(p for p in (root, other) if p is not None))


def test_kill_proc_tree_escalates_on_live_descendant(monkeypatch):
    """A descendant that ignores SIGTERM is alive and must still get SIGKILL (takes the full 2 s wait)."""
    root = subprocess.Popen(["sleep", "60"], start_new_session=True)
    code = ("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(60)")
    other = None
    try:
        other = subprocess.Popen([sys.executable, "-I", "-c", code], start_new_session=True,
                                 stdout=subprocess.PIPE, text=True)
        assert other.stdout.readline() == "ready\n"
        monkeypatch.setattr(make_lods, "_descendant_pids", lambda pid: [pid, other.pid])
        sent = _record_signals(monkeypatch)
        make_lods._kill_proc_tree(root)
        assert signal.SIGKILL in sent
        assert other.wait(timeout=5) == -signal.SIGKILL
    finally:
        _reap(*(p for p in (root, other) if p is not None))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the process state from Linux /proc")
def test_pid_alive_running_zombie_and_reaped_child():
    child = subprocess.Popen(["sleep", "60"])
    try:
        assert make_lods._pid_alive(child.pid)
        os.kill(child.pid, signal.SIGKILL)
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # wait for its death without reaping it
        os.kill(child.pid, 0)  # the plain probe still succeeds on the zombie
        assert _proc_identity(child.pid)[0] == "Z"
        assert not make_lods._pid_alive(child.pid)
        child.wait()
        assert not make_lods._pid_alive(child.pid)
    finally:
        _reap(child)


def _stat(state: str, threads: int = 1) -> bytes:
    return f"7 (a) b) {state} {'1 ' * 16}{threads} 0 99\n".encode()


@pytest.mark.parametrize("platform,stat,probe_error,alive", [
    ("linux", _stat("S"), PermissionError, True),  # the state decides, not the probe
    ("linux", _stat("R"), PermissionError, True),
    ("linux", _stat("D"), PermissionError, True),
    ("linux", _stat("Z"), None, False),
    ("linux", _stat("Z", threads=2), None, True),  # main thread gone, another one still runs
    ("linux", b"garbage", None, True),
    ("linux", b"garbage", ProcessLookupError, False),
    ("linux", _stat("?"), None, True),
    ("linux", PermissionError(), None, True),
    ("linux", FileNotFoundError(), ProcessLookupError, False),
    ("darwin", _stat("Z"), None, True),  # /proc is not consulted
    ("darwin", _stat("S"), ProcessLookupError, False),
    ("darwin", _stat("S"), PermissionError, False),
])
def test_pid_alive_state_and_fallback(monkeypatch, platform, stat, probe_error, alive):
    def read_bytes():
        if isinstance(stat, Exception):
            raise stat
        return stat

    def probe(_pid, sig):
        assert sig == 0
        if probe_error is not None:
            raise probe_error

    with monkeypatch.context() as m:
        m.setattr(make_lods, "Path", lambda _p: SimpleNamespace(read_bytes=read_bytes))
        m.setattr(make_lods.sys, "platform", platform)
        m.setattr(make_lods.os, "kill", probe)
        result = make_lods._pid_alive(7)
    assert result is alive


# Fixtures (the exiting tool, the adopter that reaps only an already dead witness) are in scripts/bake/test_bake.py.
def _cancel_after_cli_exited(tmp_path: Path, mode: str) -> dict:
    m = textured(tmp_path, "sig.glb")
    fake, pid_file = tb.write_exiting_tool(tmp_path, mode)
    out = tmp_path / "sig_out"
    res = tb.cancel_after_leader_exit(tmp_path, mode, pid_file, [
        sys.executable, str(MAKE), "--in", str(m), "--out", str(out), "--lods", "50", "--route", "keep-uv",
        "--fymesher", str(fake)])
    assert res["rc"] == 128 + signal.SIGTERM and "terminated by signal 15" in res["stderr"], res
    assert res["echild"] and res["secs"] < 9, res
    assert not (out / "LOD1.glb").exists() and not list(out.glob(".*.tmp"))
    return res


@tb.linux_only
@pytest.mark.parametrize("mode,died_from", [("group", signal.SIGTERM), ("ignore", signal.SIGKILL),
                                            ("session", signal.SIGTERM)])
def test_sigterm_after_the_cli_exited_kills_what_it_left_running(tmp_path, mode, died_from):
    """FYM-FIX132 (reproduced by Gate127, mode `group`): the CLI and `timeout` have exited, a process they started still
    holds the pipes. SIGTERM ended make_lods.py with 143 but left that process running."""
    res = _cancel_after_cli_exited(tmp_path, mode)
    assert res["witness"] == -died_from and "could not confirm" not in res["stderr"], res


@tb.linux_only
def test_a_process_that_cannot_be_proven_ours_is_spared_and_reported(tmp_path):
    """Own session, reparented, no owner token: not signalled, but make_lods.py must not pretend that all is clean."""
    res = _cancel_after_cli_exited(tmp_path, "scrubbed")
    assert res["witness"] == "alive" and "could not confirm" in res["stderr"], res


@tb.linux_only
def test_sigterm_while_the_cli_is_being_started_is_not_lost(tmp_path, monkeypatch):
    """The signal lands inside `spawn`, when _run has no handle of the running child yet."""
    m = textured(tmp_path, "sig.glb")
    fake, pid_file, _, reaped_file = _write_owning_cli(tmp_path)
    real, procs = make_lods.fym_process.spawn, []

    def spawn(cmd, **kw):
        procs.append(real(cmd, **kw))
        _wait_for_file(pid_file, "slow_cli never started its grandchild")
        os.kill(os.getpid(), signal.SIGTERM)
        return procs[0]

    monkeypatch.setattr(make_lods.fym_process, "spawn", spawn)
    out = tmp_path / "sig_out"
    assert make_lods.main(["--in", str(m), "--out", str(out), "--lods", "50", "--route", "keep-uv",
                           "--fymesher", str(fake)]) == 143
    assert len(procs) == 1 and procs[0].returncode is not None
    assert json.loads(reaped_file.read_text()) == {"returncode": -signal.SIGTERM, "echild": True}
    assert make_lods._ACTIVE_PROC is None and not make_lods._HOLD_SIGNALS and make_lods._HELD_SIGNAL is None


@tb.linux_only
def test_normal_exit_sends_no_signal_and_keeps_an_outer_owner_token(monkeypatch):
    monkeypatch.setenv(make_lods.fym_process.OWNER_ENV, "outer")
    sent = _record_signals(monkeypatch)
    rc, so, _, _ = make_lods._run([sys.executable, "-I", "-c",
                                   f"import os; print(os.environ[{make_lods.fym_process.OWNER_ENV!r}])"], 60)
    outer, own = so.strip().split(":")
    assert rc == 0 and outer == "outer" and len(own) == 32
    assert sent == [] and make_lods._ACTIVE_PROC is None


# ---- FYM-FIX213: the cap of _run must end the whole tree, not only the direct child
@tb.linux_only
@pytest.mark.parametrize("child", ["bake", "run_bounded"])
def test_timeout_leaves_no_survivor_and_no_stage_dir(tmp_path, monkeypatch, child):
    """bake.py / arms.run_bounded start their children in other process groups: a SIGKILL of the direct child orphans
    them. The cap starts to matter only once the grandchild runs (`spawn` waits for its pid file)."""
    pid_file, stage_parent = tmp_path / "grandchild.pid", tmp_path / "stage"
    stage_parent.mkdir()
    fake = tmp_path / "slow_tool"
    fake.write_text(f"#!/bin/sh\necho $$ > {shlex.quote(str(pid_file))}\nexec sleep 60\n")
    fake.chmod(0o755)
    for key, value in tb._no_lease_env(BLENDER_BIN=str(fake), TMPDIR=str(stage_parent)).items():
        monkeypatch.setenv(key, value)
    if child == "bake":
        high, low = tmp_path / "high.glb", tmp_path / "low.glb"
        tb.write_glb(high)
        tb.write_glb(low)
        cmd = [sys.executable, REPO / "scripts/bake/bake.py", "--high", high, "--low", low, "--out", tmp_path / "out",
               "--size", 64]
    else:  # what route.py does for each arm
        code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import arms; "
                "arms.install_sigterm_handler(); arms.run_bounded([sys.argv[2]], Path(sys.argv[3]), timeout_s=60)")
        cmd = [sys.executable, "-c", code, REPO / "scripts/bench/baselines", fake, tmp_path / "time.txt"]
    real = make_lods.fym_process.spawn

    def spawn(*a, **kw):
        proc = real(*a, **kw)
        _wait_for_file(pid_file, "the grandchild never started")
        return proc

    monkeypatch.setattr(make_lods.fym_process, "spawn", spawn)
    survivors = tb.tag_children(monkeypatch, tmp_path)
    try:
        rc = make_lods._run(cmd, 3)[0]
        left = survivors()
        assert left == [] and rc == 124
        assert list(stage_parent.iterdir()) == []
    finally:
        tb.kill_all(survivors())


@tb.linux_only
@pytest.mark.parametrize("start", ["", "setsid "])
def test_timeout_bounds_a_leftover_that_holds_the_pipes(tmp_path, monkeypatch, start):
    """The command itself exits at once: its output and exit code are kept, the leftover is stopped at the cap."""
    survivors = tb.tag_children(monkeypatch, tmp_path)
    try:
        t0 = time.monotonic()
        rc, so, se, _ = make_lods._run(["sh", "-c", f"{start}sleep 20 & echo out; echo err >&2; exit 4"], 1)
        assert time.monotonic() - t0 < 12
        assert (rc, so, se) == (4, "out\n", "err\n") and survivors() == []
    finally:
        tb.kill_all(survivors())


@tb.linux_only
def test_sigterm_during_the_timeout_cleanup_is_not_lost(tmp_path, monkeypatch):
    m = textured(tmp_path, "sig.glb")
    fake = tmp_path / "slow_fymesher"
    fake.write_text("#!/bin/sh\nexec sleep 60\n")
    fake.chmod(0o755)
    real_run, real_terminate, calls = make_lods._run, make_lods.fym_process.terminate, []

    def terminate(*a, **kw):
        if not calls:
            os.kill(os.getpid(), signal.SIGTERM)
        calls.append(1)
        return real_terminate(*a, **kw)

    monkeypatch.setattr(make_lods, "_run", lambda cmd, timeout, cwd=None: real_run(cmd, 1, cwd))
    monkeypatch.setattr(make_lods.fym_process, "terminate", terminate)
    survivors = tb.tag_children(monkeypatch, tmp_path)
    try:
        assert make_lods.main(["--in", str(m), "--out", str(tmp_path / "out"), "--lods", "50", "--route", "keep-uv",
                               "--fymesher", str(fake)]) == 128 + signal.SIGTERM
        assert calls and survivors() == []
    finally:
        tb.kill_all(survivors())


@tb.linux_only
@pytest.mark.parametrize("module", ["lod/make_lods", "bake/bake", "structure/run"])
def test_tools_restore_an_inherited_sigchld_ignore(tmp_path, module):
    """Ignored over exec, the kernel reaps the children and a failed one is reported as exit 0."""
    path = REPO / "scripts" / f"{module}.py"
    code = ("import signal, subprocess, sys; sys.path.insert(0, sys.argv[1]); tool = __import__(sys.argv[2])\n"
            "assert signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN\n"
            "rc = tool.main(sys.argv[3:])\n"
            "print(rc, subprocess.run(['sh', '-c', 'exit 3']).returncode)")
    missing, out = str(tmp_path / "missing.glb"), str(tmp_path / "out")
    args = ["--high", missing, "--low", missing] if module == "bake/bake" else ["--in", missing]
    args += ["--budget", "100"] if module == "structure/run" else []
    r = subprocess.run(tb.with_sigchld_ignored([sys.executable, "-c", code, str(path.parent), path.stem, *args,
                                                "--out", out]), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.split()[-2:] == ["2", "3"], (r.stdout, r.stderr)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["term", "hup"])
def test_sigterm_kills_child_and_leaves_no_partial_lod(tmp_path, monkeypatch, sig):
    """SIGTERM mid-run kills child processes (and grandchildren) and leaves no half-written LOD or .tmp."""
    m = textured(tmp_path, "sig.glb")
    slow_cli, pidfile, _, reaped_file = _write_owning_cli(tmp_path)
    out = tmp_path / "sig_out"
    stage_parent = tmp_path / "sig_tmp"
    stage_parent.mkdir()
    monkeypatch.setenv("TMPDIR", str(stage_parent))
    survivors = tb.tag_children(monkeypatch, tmp_path)
    proc = subprocess.Popen(
        [sys.executable, str(MAKE), "--in", str(m), "--out", str(out), "--lods", "50",
         "--route", "keep-uv", "--fymesher", str(slow_cli)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL),  # also under nohup
    )
    gc_pid = before = None
    try:
        _wait_for_file(pidfile, "slow_cli never started its grandchild")
        gc_pid = int(pidfile.read_text())
        before = _proc_identity(gc_pid)
        assert before is not None and before[0] != "Z", f"grandchild not running before SIGTERM: {before}"
        proc.send_signal(sig)  # the real make_lods.py process, not a helper
        _, stderr = proc.communicate(timeout=8.0)
        time.sleep(0.15)
        after = _proc_identity(gc_pid)
        alive_after = _still_running(gc_pid, before[1])
        left = survivors()  # counted before the emergency kills below
    finally:
        if proc.poll() is None:
            proc.terminate()  # lets make_lods.py stop its own children
            try:
                proc.communicate(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
        if before is not None and _still_running(gc_pid, before[1]):
            with contextlib.suppress(ProcessLookupError):
                os.kill(gc_pid, signal.SIGKILL)
        tb.kill_all(survivors())
    assert left == [], f"{len(left)} processes survived signal {sig}: {left}"
    assert list(stage_parent.iterdir()) == [], f"signal {sig} leaked a stage dir"
    assert not alive_after, f"grandchild pid {gc_pid} survived SIGTERM: before={before} after={after}"
    assert proc.returncode == 128 + sig, f"rc={proc.returncode} stderr={stderr}"
    # Its owner reaped it, saw make_lods.py's SIGTERM as the cause of death, and had no other child left.
    assert reaped_file.is_file(), f"grandchild was killed but not reaped by its owner: after={after}"
    assert json.loads(reaped_file.read_text()) == {"returncode": -signal.SIGTERM, "echild": True}
    assert not (out / "LOD1.glb").exists()
    assert not list(out.glob(".*.tmp"))


# ------------------------------------------------------------------ glb_tools
def test_transplant_materials_by_name_copies_textures(tmp_path):
    src = textured(tmp_path, "src.glb")
    js, b = glb_tools.read_glb(src)
    js["materials"][0]["name"] = "Body"
    js["materials"][0]["normalTexture"] = {"index": 0, "texCoord": 1}
    js["extensionsUsed"] = ["KHR_materials_sheen"]
    js["materials"][0]["extensions"] = {"KHR_materials_sheen": {"sheenColorFactor": [1, 1, 1]}}
    glb_tools.write_glb(src, js, b)
    dst = tmp_path / "dst.glb"
    dj = json.loads(json.dumps(js))
    dj["materials"] = [{"name": "Body", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}}]
    for k in ("textures", "images", "extensionsUsed"):
        dj.pop(k)
    glb_tools.write_glb(dst, dj, b)
    assert glb_tools.texture_bytes(dst) == 0
    out = tmp_path / "out.glb"
    rep = glb_tools.transplant_materials(src, dst, out)
    assert rep["by_name"] == 1 and rep["images_copied"] == 1 and rep["unmatched"] == []
    assert any("TEXCOORD_1" in w for w in rep["warnings"])
    oj, ob = glb_tools.read_glb(out)
    assert glb_tools.texture_bytes(out) == glb_tools.texture_bytes(src) > 0
    assert oj["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] == {"index": 0}
    assert oj["materials"][0]["normalTexture"] == {"index": 0, "texCoord": 0}
    assert oj["extensionsUsed"] == ["KHR_materials_sheen"]
    bv = oj["bufferViews"][oj["images"][0]["bufferView"]]
    assert ob[bv["byteOffset"]: bv["byteOffset"] + 8] == b"\x89PNG\r\n\x1a\n"
    assert oj["buffers"][0]["byteLength"] == len(ob) - (-len(ob) % 4) or oj["buffers"][0]["byteLength"] <= len(ob)


def test_transplant_unmatched_names_left_alone(tmp_path):
    src = textured(tmp_path, "src.glb")
    js, b = glb_tools.read_glb(src)
    js["materials"] = [dict(js["materials"][0], name="A"), dict(js["materials"][0], name="B")]
    glb_tools.write_glb(src, js, b)
    dj = json.loads(json.dumps(js))
    dj["materials"] = [{"name": "Zed"}]
    glb_tools.write_glb(tmp_path / "d.glb", dj, b)
    rep = glb_tools.transplant_materials(src, tmp_path / "d.glb", tmp_path / "o.glb")
    assert rep["unmatched"] == ["Zed"] and rep["images_copied"] == 0


def test_transplant_skips_when_dst_already_carries_textured_materials(tmp_path):
    """FYM-I7: once Rust W1 carries materials+textures into keep-UV GLBs, transplant must skip instead of
    appending duplicate image bytes / orphaned bufferViews or stripping TEXCOORD_1."""
    src = textured(tmp_path, "src.glb")
    js, b = glb_tools.read_glb(src)
    js["materials"][0]["name"] = "Body"
    js["materials"][0]["normalTexture"] = {"index": 0, "texCoord": 1}
    glb_tools.write_glb(src, js, b)
    dst = tmp_path / "dst_with_mats.glb"
    glb_tools.write_glb(dst, js, b)
    out = tmp_path / "out.glb"
    rep = glb_tools.transplant_materials(src, dst, out)
    assert rep.get("skipped") is True and rep["images_copied"] == 0
    oj, ob = glb_tools.read_glb(out)
    assert ob.count(b"\x89PNG\r\n\x1a\n") == 1, "image bytes duplicated in BIN chunk"
    used_bvs = {a["bufferView"] for a in oj.get("accessors", []) if "bufferView" in a} | {
        im["bufferView"] for im in oj.get("images", []) if "bufferView" in im
    }
    assert len(used_bvs) == len(oj.get("bufferViews", [])), "orphaned bufferViews left behind"
    assert oj["materials"][0]["normalTexture"]["texCoord"] == 1, "TEXCOORD_1 should be preserved"


def test_scene_triangles_counts_node_instances(tmp_path):
    m = textured(tmp_path, grid=3)  # 18 triangles, one node
    assert glb_tools.scene_triangles(m) == 18
    js, b = glb_tools.read_glb(m)
    js["nodes"] = [{"children": [1, 2]}, {"mesh": 0}, {"mesh": 0, "translation": [2, 0, 0]}]
    js["scenes"] = [{"nodes": [0]}]
    glb_tools.write_glb(m, js, b)
    assert glb_tools.scene_triangles(m) == 36  # the mesh is used twice (model_probe counts it once)
    js["nodes"][1]["children"] = [0]  # a cycle must not hang
    glb_tools.write_glb(m, js, b)
    with pytest.raises(glb_tools.GlbError, match="cycle"):
        glb_tools.scene_triangles(m)


def test_read_glb_refuses_non_glb(tmp_path):
    p = tmp_path / "x.glb"
    p.write_bytes(b"not a glb at all, really")
    with pytest.raises(glb_tools.GlbError, match="not a binary glTF"):
        glb_tools.read_glb(p)


# ------------------------------------------------------------------ refusals (exit 2, one line, nothing written)
def _one_line(r):
    lines = [x for x in r.stderr.strip().splitlines() if x.strip()]
    assert r.returncode == 2 and len(lines) == 1 and lines[0].startswith("make_lods: "), r.stderr
    return lines[0]


def test_refuses_missing_cli(tmp_path):
    m = textured(tmp_path)
    r = run("--in", m, "--out", tmp_path / "o", "--fymesher", tmp_path / "nope")
    assert "fymesher CLI" in _one_line(r) and not (tmp_path / "o").exists()


@pytest.fixture
def fake_cli(tmp_path):
    p = tmp_path / "fake_fymesher"
    p.write_text("#!/bin/sh\nexit 1\n")
    p.chmod(0o755)
    return p


def test_refusals(tmp_path, fake_cli):
    m = textured(tmp_path)
    (tmp_path / "x.gltf").write_text("{}")
    cases = [
        (["--in", tmp_path / "missing.glb", "--out", tmp_path / "o1"], "input"),
        (["--in", tmp_path / "x.gltf", "--out", tmp_path / "o2"], "input"),
        (["--in", m, "--out", m], "is not a directory"),
        (["--in", m, "--out", REPO / "out_lod_test"], "unsafe --out"),
        (["--in", m, "--out", tmp_path / "o3", "--tex", "32"], "--tex"),
        (["--in", m, "--out", tmp_path / "o4", "--k", "0"], "--k"),
        (["--in", m, "--out", tmp_path / "o5", "--lods", "10,20"], "decreasing"),
    ]
    for args, msg in cases:
        r = run(*args, "--fymesher", fake_cli)
        assert msg in _one_line(r), (args, r.stderr)
    assert not (REPO / "out_lod_test").exists()
    for k in range(1, 6):
        assert not (tmp_path / f"o{k}").exists()


def test_refuses_symlinked_out_and_existing_outputs(tmp_path, fake_cli):
    m = textured(tmp_path)
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    assert "symlink" in _one_line(run("--in", m, "--out", tmp_path / "link", "--fymesher", fake_cli))
    (real / "lods.json").write_text("{}")
    assert "output exists" in _one_line(run("--in", m, "--out", real, "--fymesher", fake_cli))
    (real / "lods.json").unlink()
    (real / "LOD1.glb").symlink_to(m)
    line = _one_line(run("--in", m, "--out", real, "--fymesher", fake_cli, "--force"))
    assert "symlink" in line
    assert sorted(x.name for x in real.iterdir()) == ["LOD1.glb"]


# ------------------------------------------------------------------ CLI (no Blender)
@needs_cli
def test_keep_uv_chain_ships_textures_and_reaches_budget(tmp_path, meshfile):
    m = textured(tmp_path)
    out = tmp_path / "lods"
    r = run("--in", m, "--out", out, "--lods", "50,25", "--route", "keep-uv", "--fymesher", BIN)
    assert r.returncode == 0, r.stderr
    doc = json.loads((out / "lods.json").read_text())
    assert doc["schema"] == "fymesher.lods/1" and len(doc["lods"]) == 3
    assert sha(out / "LOD0.glb") == sha(m)  # LOD0 = a byte copy of the input
    for e in doc["lods"][1:]:
        assert e["route"] == "keep-uv" and e["rule"]["id"] == "forced"
        assert e["reached"] and e["faces"] <= e["target"] * 1.02
        assert e["texture_bytes"] == glb_tools.texture_bytes(m) > 0
        js, _ = glb_tools.read_glb(out / e["file"])
        assert js["materials"][0]["pbrMetallicRoughness"].get("baseColorTexture")
        assert e["candidates"]["bake"] is None
        # FYM-STR1: the written LOD itself: its triangle count is the reported one and within the budget, and it
        # still carries the UVs the texture needs
        lod = meshfile(out / e["file"])
        assert lod.tris == e["faces"] and lod.tris <= e["target"] * 1.02 < meshfile(m).tris, (lod.tris, e)
        prim = js["meshes"][0]["primitives"][0]
        assert "TEXCOORD_0" in prim["attributes"], prim["attributes"]
    # same run again needs --force; with --force it is byte-identical (deterministic)
    first = {p.name: sha(p) for p in out.glob("LOD*.glb")}
    assert run("--in", m, "--out", out, "--lods", "50,25", "--route", "keep-uv", "--fymesher", BIN).returncode == 2
    r = run("--in", m, "--out", out, "--lods", "50,25", "--route", "keep-uv", "--fymesher", BIN, "--force")
    assert r.returncode == 0 and {p.name: sha(p) for p in out.glob("LOD*.glb")} == first


def test_keep_uv_recipe_rejects_conflicting_presets():
    with pytest.raises(ValueError, match="textured.*relax.seams"):
        make_lods.keep_uv_recipe(4, textured=True, relax_seams=True)


@needs_cli
def test_keep_uv_explains_locked_charts_before_accepting_a_miss(tmp_path):
    # Independent triangular charts on a closed octahedron: no seam can slide past a junction.
    ring = [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)]
    verts = []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        verts.extend([a, b, (0, 0, 1), b, a, (0, 0, -1)])
    uv = [(i / 8 + u, v) for i in range(8) for u, v in ((0, 0), (.1, 0), (0, 1))]
    m = tmp_path / "charts.glb"
    tb._write_custom_glb(m, verts, uv, list(range(24)), tb._png_bytes())
    r = run("--in", m, "--out", tmp_path / "out", "--faces", 4, "--route", "keep-uv", "--fymesher", BIN)
    assert r.returncode == 4, r.stderr
    assert "12/12 edges locked" in r.stderr and "--route bake" in r.stderr
    assert "--relax-seams" in r.stderr and "--relax-seams alone" not in r.stderr
    r = run("--in", m, "--out", tmp_path / "stalled", "--faces", 4, "--textured", "--fymesher", BIN)
    assert r.returncode == 4, r.stderr
    assert "--relax-seams instead of --textured (may lose small charts)" in r.stderr
    out = tmp_path / "relaxed"
    missing = textured(tmp_path, "nouv.glb", uv=False, texture=False)
    assert "texture coordinates" in _one_line(run("--in", missing, "--out", out, "--relax-seams", "--fymesher", BIN))
    assert "requires --route keep-uv" in _one_line(run("--in", m, "--out", out, "--relax-seams", "--route", "bake",
                                                     "--fymesher", BIN))
    args = ("--in", m, "--out", out, "--faces", 4, "--route", "keep-uv", "--fymesher", BIN, "--relax-seams")
    assert run(*args, "--textured").returncode == 2
    r = run(*args)
    assert r.returncode == 0, r.stderr
    entry = json.loads((out / "lods.json").read_text())["lods"][1]
    report = entry["candidates"]["keep-uv"]["report"]
    recipe = json.loads((out / "work" / "LOD1" / "keep_uv" / "recipe.json").read_text())
    assert recipe["steps"][1]["params"]["attributes"] == {"seam_mode": "free"}
    assert entry["faces"] == 4 and report["seam_mode"] == "free"
    assert report["uv_flips_out"] == report["opened_seams"] == 0
    assert glb_tools.texture_bytes(out / "LOD1.glb") == glb_tools.texture_bytes(m) > 0


@needs_cli
def test_auto_not_bakeable_and_mild_use_keep_uv_without_blender(tmp_path):
    m = textured(tmp_path, texture=False)  # no base-colour texture: bake.py would refuse -> R2
    out = tmp_path / "a"
    r = run("--in", m, "--out", out, "--faces", "100", "--fymesher", BIN, env_extra={"BLENDER_BIN": "/nonexistent"})
    assert r.returncode == 0, r.stderr
    e = json.loads((out / "lods.json").read_text())["lods"][1]
    assert (e["route"], e["rule"]["id"]) == ("keep-uv", "R2_not_bakeable")
    m2 = textured(tmp_path, "t.glb")
    out2 = tmp_path / "b"
    r = run("--in", m2, "--out", out2, "--lods", "50", "--fymesher", BIN, env_extra={"BLENDER_BIN": "/nonexistent"})
    assert r.returncode == 0, r.stderr
    e = json.loads((out2 / "lods.json").read_text())["lods"][1]
    assert (e["route"], e["rule"]["id"]) == ("keep-uv", "R5_mild_reduction")
    assert e["facts"]["ratio"] == 0.5 and e["rule"]["tests"][0]["hit"]


@needs_cli
def test_auto_bake_pick_falls_back_to_keep_uv_when_blender_is_missing(tmp_path):
    m = textured(tmp_path)  # bake.py checks BLENDER_BIN before it takes any lease: exit 1, nothing leased
    out = tmp_path / "f"
    r = run("--in", m, "--out", out, "--lods", "10", "--fymesher", BIN, env_extra={"BLENDER_BIN": "/nonexistent"})
    assert r.returncode == 0, r.stderr
    e = json.loads((out / "lods.json").read_text())["lods"][1]
    assert e["route"] == "keep-uv" and e["rule"]["fallback_from"] == "bake" and "FALLBACK" in e["rule"]["why"]
    assert e["candidates"]["bake"]["ok"] is False


@needs_cli
def test_textured_uses_keep_uv_and_refuses_missing_coordinates(tmp_path):
    out = tmp_path / "lods"
    args = ("--out", out, "--lods", "50", "--textured", "--fymesher", BIN)
    missing = textured(tmp_path, "nouv.glb", uv=False, texture=False)
    assert "texture coordinates" in _one_line(run("--in", missing, *args))
    assert not out.exists()
    r = run("--in", textured(tmp_path), *args)
    assert r.returncode == 0, r.stderr
    entry = json.loads((out / "lods.json").read_text())["lods"][1]
    assert entry["route"] == "keep-uv" and entry["candidates"]["bake"] is None
    recipe = json.loads((out / "work" / entry["name"] / "keep_uv" / "recipe.json").read_text())
    assert recipe["steps"][1]["params"]["attributes"] == {"textured": True}


@needs_cli
def test_edge_no_uvs_single_tri_and_spaces_in_path(tmp_path):
    # Model with no UVs at all -> R2_not_bakeable -> keep-uv succeeds without Blender
    no_uv = textured(tmp_path, "nouv.glb", uv=False, texture=False)
    out_nu = tmp_path / "out_nu"
    r = run("--in", no_uv, "--out", out_nu, "--lods", "50", "--fymesher", BIN, env_extra={"BLENDER_BIN": "/nonexistent"})
    assert r.returncode == 0, r.stderr
    e = json.loads((out_nu / "lods.json").read_text())["lods"][1]
    assert (e["route"], e["rule"]["id"]) == ("keep-uv", "R2_not_bakeable")

    # Single-triangle model -> refused exit 2, one line, nothing written
    one_tri = tb._write_custom_glb(tmp_path / "one.glb", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0), (1, 0), (0, 1)], [0, 1, 2])
    r1 = run("--in", one_tri, "--out", tmp_path / "out_one", "--lods", "50", "--fymesher", BIN)
    assert "nothing to reduce" in _one_line(r1) and not (tmp_path / "out_one").exists()

    # Spaces in input and output paths
    sp_dir = tmp_path / "dir with spaces"
    sp_dir.mkdir()
    sp_in = textured(sp_dir, "my model (1).glb")
    sp_out = sp_dir / "out dir"
    r2 = run("--in", sp_in, "--out", sp_out, "--lods", "50", "--route", "keep-uv", "--fymesher", BIN)
    assert r2.returncode == 0, r2.stderr
    assert (sp_out / "LOD0.glb").is_file() and (sp_out / "LOD1.glb").is_file()


# ------------------------------------------------------------------ FYM-IO1: .gltf / .obj / .ply inputs
def _grid(n=12):
    import math
    v = [(i / n, j / n, 0.15 * math.sin(3 * i / n) * math.cos(2 * j / n)) for j in range(n + 1) for i in range(n + 1)]
    uv = [(i / n, j / n) for j in range(n + 1) for i in range(n + 1)]
    q = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
         for j in range(n) for i in range(n)]
    return v, uv, q


def _write_obj(path: Path) -> Path:
    v, uv, q = _grid()
    lines = [f"v {x} {y} {z}" for x, y, z in v] + [f"vt {a} {b}" for a, b in uv]
    lines += ["f " + " ".join(f"{k + 1}/{k + 1}" for k in f) for f in q]
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_ply(path: Path) -> Path:
    v, uv, q = _grid()
    head = ["ply", "format ascii 1.0", f"element vertex {len(v)}", "property float x", "property float y",
            "property float z", "property float s", "property float t", f"element face {len(q)}",
            "property list uchar int vertex_indices", "end_header"]
    body = [f"{x} {y} {z} {a} {b}" for (x, y, z), (a, b) in zip(v, uv)] + ["4 " + " ".join(map(str, f)) for f in q]
    path.write_text("\n".join(head + body) + "\n")
    return path


def _glb_to_gltf(glb: Path, gltf: Path, bin_uri: str) -> Path:
    js, bins = glb_tools.read_glb(glb)
    (gltf.parent / bin_uri).resolve().write_bytes(bins)
    js["buffers"] = [{"byteLength": len(bins), "uri": bin_uri}]
    gltf.write_text(json.dumps(js))
    return gltf


def test_refuses_unsupported_suffix_naming_the_readable_ones(tmp_path, fake_cli):
    stl = tmp_path / "m.stl"
    stl.write_text("solid x\nendsolid x\n")
    line = _one_line(run("--in", stl, "--out", tmp_path / "o", "--fymesher", fake_cli))
    assert ".glb, .gltf, .obj or .ply" in line and not (tmp_path / "o").exists()


@needs_cli
@pytest.mark.parametrize("kind", ["obj", "ply", "gltf"])
def test_non_glb_input_is_converted_by_the_cli_then_chained(tmp_path, kind):
    if kind == "obj":
        src = _write_obj(tmp_path / "m.obj")
    elif kind == "ply":
        src = _write_ply(tmp_path / "m.ply")
    else:
        src = _glb_to_gltf(textured(tmp_path), tmp_path / "m.gltf", "m.bin")
    out = tmp_path / "lods"
    r = run("--in", src, "--out", out, "--lods", "50", "--route", "keep-uv", "--fymesher", BIN)
    assert r.returncode == 0, r.stderr
    doc = json.loads((out / "lods.json").read_text())
    conv = doc["input"]["converted"]
    assert conv["file"] == "work/input.glb" and (out / "work" / "input.glb").is_file()
    assert doc["input"]["sha256"] == sha(src)
    lod0, lod1 = doc["lods"][0], doc["lods"][1]
    assert lod0["route"] == "input (converted to .glb by fymesher)" and sha(out / "LOD0.glb") == conv["sha256"]
    assert lod0["faces"] == 288  # 12 x 12 quads, 2 triangles each
    assert lod1["route"] == "keep-uv" and lod1["reached"] and lod1["faces"] <= lod1["target"] * 1.02
    js, _ = glb_tools.read_glb(out / "LOD1.glb")
    assert "TEXCOORD_0" in js["meshes"][0]["primitives"][0]["attributes"]
    if kind == "gltf":
        assert lod1["texture_bytes"] > 0 and js["materials"][0]["pbrMetallicRoughness"].get("baseColorTexture")


@needs_cli
def test_gltf_buffer_outside_the_input_directory_is_refused(tmp_path):
    inner = tmp_path / "in"
    inner.mkdir()
    src = _glb_to_gltf(textured(tmp_path), inner / "m.gltf", "../m.bin")
    line = _one_line(run("--in", src, "--out", tmp_path / "o", "--lods", "50", "--fymesher", BIN))
    assert "fymesher cannot read m.gltf" in line and "'..' component" in line and not (tmp_path / "o").exists()


@needs_cli
def test_leading_dash_and_quoted_non_glb_inputs_and_clean_failure(tmp_path):
    work_in = tmp_path / "inputs"
    work_in.mkdir()
    _write_ply(work_in / "-leading-dash.ply")
    _write_obj(work_in / 'mesh\'with"quotes.obj')

    # Separate `--in -leading-dash.ply` argv tokens from cwd=work_in must not fail in argparse
    out_dash = tmp_path / "out_dash"
    env = os.environ.copy()
    r = subprocess.run(
        [sys.executable, str(MAKE), "--in", "-leading-dash.ply", "--out", str(out_dash),
         "--lods", "50", "--route", "keep-uv", "--fymesher", BIN],
        cwd=work_in, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300, env=env,
    )
    assert r.returncode == 0, r.stderr
    assert (out_dash / "LOD0.glb").is_file() and (out_dash / "LOD1.glb").is_file()

    # Quotes in filename
    out_q = tmp_path / "out_quotes"
    rq = run("--in", work_in / 'mesh\'with"quotes.obj', "--out", out_q, "--lods", "50", "--route", "keep-uv", "--fymesher", BIN)
    assert rq.returncode == 0, rq.stderr
    assert (out_q / "LOD1.glb").is_file()

    # Corrupt PLY conversion failure leaves no partial output dir
    bad = work_in / "-corrupt.ply"
    bad.write_text("ply\nformat ascii 1.0\nelement vertex 50\nproperty float x\nproperty float y\nproperty float z\nelement face 5\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n")
    out_bad = tmp_path / "out_bad"
    rb = subprocess.run(
        [sys.executable, str(MAKE), "--in", "-corrupt.ply", "--out", str(out_bad),
         "--lods", "50", "--route", "keep-uv", "--fymesher", BIN],
        cwd=work_in, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120, env=env,
    )
    assert "fymesher cannot read -corrupt.ply" in _one_line(rb)
    assert not out_bad.exists()


@needs_cli
@pytest.mark.parametrize("lib", ["../ext/o.mtl", "\\\n../ext/o.mtl", "..\\ext\\o.mtl"])  # plain, continued, backslashes
def test_obj_with_a_library_outside_its_directory_is_refused(tmp_path, lib):
    """FYM-FIX239: as bake.py does. Only the source OBJ names the library; the converted .glb cannot show it."""
    (tmp_path / "ext").mkdir()
    (tmp_path / "ext" / "o.mtl").write_text("newmtl m\n")
    (tmp_path / "in").mkdir()
    src = _write_obj(tmp_path / "in" / "m.obj")
    src.write_text(f"mtllib {lib}\n" + src.read_text())
    line = _one_line(run("--in", src, "--out", tmp_path / "o", "--lods", "50", "--route", "keep-uv",
                         "--fymesher", BIN))
    assert "m.obj" in line and "o.mtl' points outside the model's directory" in line and not (tmp_path / "o").exists()


# ------------------------------------------------------------------ Blender (opt-in)
@pytest.mark.blender
@needs_cli
def test_best_route_bakes_scores_and_draws_a_sheet(tmp_path):
    m = textured(tmp_path, grid=16, png_override=tb._png_bytes(64, 64, (30, 160, 90)))
    out = tmp_path / "best"
    r = run("--in", m, "--out", out, "--lods", "25", "--route", "best", "--fymesher", BIN, "--sheet", "--tex", "256",
            timeout=1800, blender=True)
    assert r.returncode == 0, r.stderr
    doc = json.loads((out / "lods.json").read_text())
    e = doc["lods"][1]
    k, b = e["candidates"]["keep-uv"], e["candidates"]["bake"]
    assert k["ok"] and b["ok"], (k.get("error"), b.get("error"))
    assert e["rule"]["id"].startswith("best_") and e["route"] in ("keep-uv", "bake")
    if "tex_error" not in (k.get("cheap") or {}):  # the cheap score needs PIL in --score-python
        assert k["cheap"]["splat_psnr"] > 0 and b["cheap"]["splat_psnr"] > 0
    assert doc["sheet"]["file"] == "sheet.png" and (out / "sheet.png").stat().st_size > 1000
    js, _ = glb_tools.read_glb(out / "LOD1.glb")
    assert js["materials"][0]["pbrMetallicRoughness"].get("baseColorTexture")


@needs_cli
def test_outline_fallback_scores_geometry_before_baking(tmp_path, monkeypatch):
    # Same face count, different silhouettes. Use real bench-score, not canned scores.
    src = textured(tmp_path)
    bad = tb.write_glb(tmp_path / "flat.glb", grid=12, z_fn=lambda x, y: 0.0)
    real = make_lods._run
    baked = []

    def run(cmd, timeout, cwd=None):
        if str(cmd[1]).endswith("route.py"):
            return 3, '', '', 0.0
        if cmd[1] == "decimate":
            mesh = src if "--guard-folds" in cmd else bad
            Path(cmd[cmd.index("-o") + 1]).write_bytes(mesh.read_bytes())
            return 0, '', '', 0.0
        if str(cmd[1]).endswith("bake.py"):
            baked.append(Path(cmd[cmd.index("--low") + 1]).read_bytes())
            return 9, '', 'stop after selection', 0.0
        return real(cmd, timeout, cwd)

    monkeypatch.setattr(make_lods, "_run", run)
    res = make_lods.run_bake(BIN, src, 288, tmp_path, 256, 3, 60, outline_fallback=True)
    assert baked == [src.read_bytes()]
    report = res["route"]["outline"]
    assert report["selected"] == "guarded" and report["rc"] == 0 and report["seconds"] >= 0
    for name in ("plain", "guarded"):
        assert report[name]["faces"] == 288
        assert set(report[name]) == {"faces", "sil_iou_mean", "mean_vis", "back_facing_vis_share"}


@pytest.mark.parametrize("args", [["--route", "keep-uv"], ["--route", "aggressive"], ["--source", "generated"],
                                  ["--textured"], ["--relax-seams"]])
def test_outline_refuses_non_bake_routes(args):
    a = make_lods.build_parser().parse_args(["--in", "a.glb", "--out", "o", "--fymesher", sys.executable,
                                             "--outline-fallback", *args])
    with pytest.raises(make_lods.Refused, match="--outline-fallback requires"):
        make_lods.make_lods(a)


@pytest.mark.parametrize("route_rc,plain_rc", [(1, 0), (3, 4)])
def test_outline_skipped_unless_no_candidate_and_plain_success(tmp_path, monkeypatch, route_rc, plain_rc):
    def run(cmd, timeout):
        if str(cmd[1]).endswith("route.py"):
            return route_rc, '', '', 0
        if cmd[1] == "decimate":
            assert "--guard-folds" not in cmd
            cmd[-1].touch()
            return plain_rc, '', '', 0
        assert str(cmd[1]).endswith("bake.py") and cmd[cmd.index("--low") + 1] == tmp_path / "decimated.glb"
        return 9, '', 'stop after selection', 0

    monkeypatch.setattr(make_lods, "_run", run)
    res = make_lods.run_bake("cli", tmp_path / "src.glb", 10, tmp_path, 256, 3, 60, outline_fallback=True)
    assert "outline" not in res["route"] and res["bake"]["rc"] == 9


@pytest.fixture
def outline(tmp_path, monkeypatch):
    plain = tmp_path / "decimated.glb"
    plain.touch()

    def check(a, b, decimate_rc=0, written=True):
        def run(cmd, timeout):
            if cmd[1] == "decimate":
                if written:
                    cmd[-1].touch()
                return decimate_rc, '', '', .1
            assert cmd[1] == "bench-score"
            row = a if cmd[-1] == plain else b
            if isinstance(row, tuple):
                return (*row, .1)
            return 0, json.dumps(row), '', .1

        monkeypatch.setattr(make_lods, "_run", run)
        report = {}
        assert make_lods._outline_fallback("cli", tmp_path / "src.glb", 10, plain, report) == plain
        assert report["selected"] == "plain" and report["rc"] == decimate_rc
        return report
    return check


def _outline_score(sil=.9, mean=.01, back=.02, faces=10):
    return dict(status="ok", tris_out=faces, metrics=dict(sil_iou_mean=sil, mean_vis=mean, back_facing_vis_share=back))


@pytest.mark.parametrize("plain,guarded", [
    (_outline_score(.8), _outline_score(.801)), (_outline_score(.8), _outline_score(.8005)),
    (_outline_score(.8), _outline_score(mean=.011)), (_outline_score(.8), _outline_score(back=.021)),
    (_outline_score(.8, faces=9), _outline_score()), (_outline_score(.8), _outline_score(faces=9)),
    (_outline_score(.8, faces=9), _outline_score(faces=9)),
])
def test_outline_vetoes(plain, guarded, outline):
    report = outline(plain, guarded)
    assert "guarded" in report and "error" not in report


@pytest.mark.parametrize("rc,written", [(4, True), (1, False), (0, False)])
def test_outline_decimate_failure_skips_scoring(rc, written, outline):
    assert outline(None, None, rc, written)["seconds"] == .1


@pytest.mark.parametrize("bad,reason", [
    ((1, '', 'failed input'), 'exit 1: failed input'), ((0, '{', ''), 'invalid JSON'), ([], 'object'),
    ({'status': 'empty'}, 'empty'), ({'status': 'ok'}, 'metrics'), (_outline_score(faces=True), 'tris_out'),
    (_outline_score(True), 'sil_iou_mean'), (_outline_score(mean=False), 'mean_vis'),
    (_outline_score(back=False), 'back_facing_vis_share'), (_outline_score(float('inf')), 'sil_iou_mean'),
    (_outline_score(mean=None), 'mean_vis'), (_outline_score(back=float('nan')), 'back_facing_vis_share'),
])
@pytest.mark.parametrize("name", ["plain", "guarded"])
def test_outline_score_failure_names_mesh_and_cause(bad, reason, name, outline):
    report = outline(bad, _outline_score()) if name == "plain" else outline(_outline_score(.8), bad)
    assert name in report["error"] and "bench-score" in report["error"] and reason in report["error"]
    assert name not in report and ("plain" in report) == (name == "guarded")


# ---------------------------------------------------------------- FYM-K1 / FYM-K1v: per-LOD inner-parts policy
def test_k1_inner_parts_switch_reaches_the_router(tmp_path, monkeypatch):
    assert make_lods.resolve_inner_parts(make_lods.build_parser().parse_args(["--in", "a.glb", "--out", "o"])) == "keep"
    assert make_lods.build_parser().parse_args(["--in", "a.glb", "--out", "o", "--inner-parts", "drop"]).inner_parts == "drop"
    assert make_lods.build_parser().parse_args(
        ["--in", "a.glb", "--out", "o", "--inner-parts", "keep,keep,drop,drop"]
    ).inner_parts == "keep,keep,drop,drop"
    assert make_lods.build_parser().parse_args(
        ["--in", "a.glb", "--out", "o", "--inner-parts", "drop-from:3"]
    ).inner_parts == "drop-from:3"
    with pytest.raises(SystemExit):
        make_lods.build_parser().parse_args(["--in", "a.glb", "--out", "o", "--inner-parts", "remove"])
    seen: list[list[str]] = []

    def fake_run(cmd, timeout, cwd=None):
        seen.append([str(c) for c in cmd])
        if str(cmd[1]).endswith("route.py"):
            (tmp_path / "route").mkdir(parents=True, exist_ok=True)
            (tmp_path / "route" / "route.json").write_text(json.dumps({"inner_parts": {"policy": "drop", "outcome": "not_checked"}}))
        return 9, "", "stop", 0.0

    monkeypatch.setattr(make_lods, "_run", fake_run)
    res = make_lods.run_bake("fymesher", Path("in.glb"), 100, tmp_path, 256, 3, 60.0, "drop")
    rcmd = seen[0]
    assert rcmd[rcmd.index("--inner-parts") + 1] == "drop"
    assert res["route"]["inner_parts"] == {"policy": "drop", "outcome": "not_checked"}


def test_k1v_parse_inner_parts_per_lod_and_refusals():
    assert make_lods.parse_inner_parts("keep", 4) == ["keep", "keep", "keep", "keep"]
    assert make_lods.parse_inner_parts("drop", 4) == ["drop", "drop", "drop", "drop"]
    assert make_lods.parse_inner_parts("keep,keep,drop,drop", 4) == ["keep", "keep", "drop", "drop"]
    assert make_lods.parse_inner_parts("keep, drop, keep", 3) == ["keep", "drop", "keep"]
    assert make_lods.parse_inner_parts("drop-from:1", 4) == ["drop", "drop", "drop", "drop"]
    assert make_lods.parse_inner_parts("drop-from:3", 4) == ["keep", "keep", "drop", "drop"]
    assert make_lods.parse_inner_parts("drop-from:4", 4) == ["keep", "keep", "keep", "drop"]
    for bad in ("remove", "", "keep,drop", "keep,keep,drop,drop,drop", "keep,maybe,drop,drop",
                "drop-from:0", "drop-from:5", "drop-from:-1", "drop-from:abc", "drop-from:"):
        with pytest.raises(make_lods.Refused):
            make_lods.parse_inner_parts(bad, 4)


def test_k1v_per_lod_policies_reach_each_lod_and_record_in_lods_json(tmp_path, monkeypatch):
    src = textured(tmp_path, "lamp.glb", grid=10)
    fake_cli = tmp_path / "fake_fymesher"
    fake_cli.write_text("#!/bin/sh\nexit 0\n")
    fake_cli.chmod(0o755)
    bake_calls: list[tuple[int, str]] = []

    def fake_bake(cli, inp, target, wd, tex, k, time_cap_s, inner_parts="keep"):
        bake_calls.append((target, inner_parts))
        wd.mkdir(parents=True, exist_ok=True)
        m = wd / "low_baked.glb"
        m.write_bytes(src.read_bytes())
        return {
            "ok": True, "mesh": str(m), "faces": target, "missed_pct": 0.0, "seconds": 0.01,
            "route": {"rc": 0, "seconds": 0.01, "inner_parts": {"policy": inner_parts, "outcome": "kept" if inner_parts == "keep" else "not_checked"}},
            "bake": {"rc": 0, "seconds": 0.01}, "report": {},
        }

    monkeypatch.setattr(make_lods, "run_bake", fake_bake)
    for idx, spec in enumerate(("keep,keep,drop,drop", "drop-from:3")):
        bake_calls.clear()
        out = tmp_path / f"out_{idx}"
        rc = make_lods.main(["--in", str(src), "--out", str(out), "--lods", "50,25,10,4", "--route", "bake",
                             "--inner-parts", spec, "--fymesher", str(fake_cli)])
        assert rc == 0
        assert [pol for _, pol in bake_calls] == ["keep", "keep", "drop", "drop"]
        doc = json.loads((out / "lods.json").read_text(encoding="utf-8"))
        assert doc["inner_parts"] == spec
        assert doc["inner_parts_per_lod"] == {"LOD1": "keep", "LOD2": "keep", "LOD3": "drop", "LOD4": "drop"}
        assert [e.get("inner_parts") for e in doc["lods"][1:]] == ["keep", "keep", "drop", "drop"]

    # Wrong comma-list length for 3 LODs exits 2 without creating --out
    bad_out = tmp_path / "bad_out"
    rc_bad = make_lods.main(["--in", str(src), "--out", str(bad_out), "--lods", "50,25,10", "--route", "bake",
                             "--inner-parts", "keep,keep,drop,drop", "--fymesher", str(fake_cli)])
    assert rc_bad == 2 and not bad_out.exists()


def _write_textured_lamp_bulb_glb(path: Path) -> Path:
    """Textured PBR lamp-with-bulb GLB (closed glass globe + closed bulb + closed filament, 3 disjoint UV tiles)."""
    import struct
    sys.path.insert(0, str(REPO / "scripts" / "diagnose"))
    import dg2_fixtures as dgf  # noqa: E402

    globe = dgf.ellipsoid((0, 0, 1.0), (1.0, 1.0, 1.0), 32, 64)
    bulb = dgf.revolve(
        [(0, 0.35), (0.12, 0.35), (0.12, 0.6)]
        + [(0.35 * float(np.sin(t)), 0.95 - 0.35 * float(np.cos(t))) for t in np.linspace(0.35, np.pi, 14)[:-1]]
        + [(0, 1.3)],
        48,
    )
    filament = dgf.cylinder((0, 0, 0.75), 0.03, 0.35, 16, 4)
    parts = [globe, bulb, filament]
    verts_all, uvs_all, idx_all = [], [], []
    for k, (V, F) in enumerate(parts):
        off = len(verts_all)
        lo, hi = V.min(axis=0), np.maximum(V.max(axis=0) - V.min(axis=0), 1e-6)
        u0 = 0.03 + 0.32 * k
        for x, y, z in V:
            verts_all.append((float(x), float(y), float(z)))
            u = u0 + 0.28 * float((x - lo[0]) / hi[0])
            v = 0.05 + 0.90 * float((z - lo[2]) / hi[2])
            uvs_all.append((u, v))
        for a, b, c in F:
            idx_all.extend([int(a + off), int(b + off), int(c + off)])
    blob = b"".join(struct.pack("<3f", *v) for v in verts_all)
    uv_off = len(blob)
    blob += b"".join(struct.pack("<2f", *u) for u in uvs_all)
    idx_off = len(blob)
    blob += struct.pack(f"<{len(idx_all)}I", *idx_all)
    png = tb._png_bytes(64, 64, (220, 185, 110))
    png_off = len(blob)
    blob += png
    while len(blob) % 4:
        blob += b"\0"
    vmin = [min(v[i] for v in verts_all) for i in range(3)]
    vmax = [max(v[i] for v in verts_all) for i in range(3)]
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts_all), "type": "VEC3", "min": vmin, "max": vmax},
            {"bufferView": 1, "componentType": 5126, "count": len(verts_all), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": len(idx_all), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": uv_off},
            {"buffer": 0, "byteOffset": uv_off, "byteLength": idx_off - uv_off},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_all) * 4},
            {"buffer": 0, "byteOffset": png_off, "byteLength": len(png)},
        ],
        "buffers": [{"byteLength": len(blob)}],
        "materials": [{"name": "LampGlass", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
    }
    glb_tools.write_glb(path, doc, blob)
    return path

# ------------------------------------------------------------------ FYM-KL1: the aggressive route + the missed-budget exit
import aggressive  # noqa: E402


def _icosphere(sub: int, r: float = 1.0, c=(0.0, 0.0, 0.0)):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [tuple(x / (sum(y * y for y in p) ** 0.5) for x in p) for p in v]
    for _ in range(sub):
        mid, nf = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = [(v[a][i] + v[b][i]) / 2 for i in range(3)]
                n = sum(x * x for x in p) ** 0.5
                v.append(tuple(x / n for x in p))
                mid[k] = len(v) - 1
            return mid[k]
        for a, b, cc in f:
            ab, bc, ca = m(a, b), m(b, cc), m(cc, a)
            nf += [(a, ab, ca), (b, bc, ab), (cc, ca, bc), (ab, bc, ca)]
        f = nf
    return [tuple(c[i] + r * p[i] for i in range(3)) for p in v], f


def generated_prop(path: Path) -> Path:
    """A synthetic 'generated prop': an outer sphere split into 8 UNWELDED colour / UV patches (by octant: every patch
    has its own vertex copies, as glTF writes UV seams), a second, inside-out shell 2 % inside it (a double wall) and a
    hidden inner blob. 1280 + 1280 + 80 triangles."""
    verts, uvs, idx = [], [], []
    ov, of = _icosphere(3)
    patches: dict = {}
    for fa in of:
        cx = [sum(ov[k][i] for k in fa) for i in range(3)]
        patches.setdefault(tuple(x >= 0 for x in cx), []).append(fa)
    for pid, (key, faces) in enumerate(sorted(patches.items())):
        local: dict = {}
        for fa in faces:
            for k in fa:
                if k not in local:
                    local[k] = len(verts)
                    verts.append(ov[k])
                    uvs.append(((pid % 4) / 4 + 0.2 * (ov[k][0] + 1) / 2, (pid // 4) / 2 + 0.4 * (ov[k][1] + 1) / 2))
            idx += [local[k] for k in fa]
    for r, c, sub, flip in ((0.98, (0, 0, 0), 3, True), (0.3, (0.1, 0.0, 0.0), 1, False)):
        sv, sf = _icosphere(sub, r, c)
        base = len(verts)
        verts += sv
        uvs += [(0.9, 0.9)] * len(sv)
        for a, b, cc in sf:
            idx += [base + a, base + cc, base + b] if flip else [base + a, base + b, base + cc]
    return tb._write_custom_glb(path, verts, uvs, idx, tex_png=tb._png_bytes(32, 32, (200, 60, 40)))


def test_inner_parts_default_is_keep_except_on_the_aggressive_route():
    # FYM-KL2 (K1v grammar kept): --inner-parts unset = keep on every route but aggressive, where it is drop
    ap = make_lods.build_parser()
    assert make_lods.resolve_inner_parts(ap.parse_args(["--in", "a", "--out", "o"])) == "keep"
    assert make_lods.resolve_inner_parts(ap.parse_args(["--in", "a", "--out", "o", "--route", "aggressive"])) == "drop"
    assert make_lods.resolve_inner_parts(ap.parse_args(["--in", "a", "--out", "o", "--route", "aggressive",
                                                        "--inner-parts", "keep,drop"])) == "keep,drop"


def test_cage_is_measured_on_double_walled_sources_only():
    single = {"diagnose": {"double_walls_area_share": 0.05, "double_walls_gap": 0.01, "bbox_diag": 2.0}}
    assert aggressive.cage_for(single, 0.02)[0] == "auto"
    double = {"diagnose": {"double_walls_area_share": 0.8, "double_walls_gap": 0.01, "bbox_diag": 2.0}}
    c, why = aggressive.cage_for(double, 0.004)
    assert float(c) == pytest.approx(0.02) and why["mode"].startswith("measured")  # 2 x wall gap
    assert float(aggressive.cage_for(double, 0.024)[0]) == pytest.approx(0.03)  # 1.25 x the low's deviation
    assert float(aggressive.cage_for(double, 10.0)[0]) == pytest.approx(0.04)  # clamped to 2 % of the diagonal


def test_geometry_takes_the_first_watertight_attempt_that_reaches_the_budget(tmp_path, monkeypatch):
    seen = []

    def fake(run, cli, kind, prep, target, wd):
        seen.append(kind)
        # FYM-KL2: the closing is a radius ladder (smallest radius first); r1 still misses, r2 reaches
        faces = {"decimate": 180, "closed_r1": 150, "closed_r2": 100, "closed_r3": 100, "voxel": 100}[kind]
        return {"attempt": kind, "mesh": str(wd / kind), "faces": faces, "watertight": True,
                "missed_pct": aggressive.missed_pct(faces, target), "reached": faces <= target * 1.02}
    monkeypatch.setattr(aggressive, "_attempt", fake)
    g = aggressive.geometry(None, "cli", {}, 100, tmp_path)
    assert (g["pick"], g["faces"], seen) == ("closed_r2", 100, ["decimate", "closed_r1", "closed_r2"])
    seen.clear()
    g = aggressive.geometry(None, "cli", {}, 50, tmp_path)  # nothing reaches 50: the fewest faces, marked missed
    assert g["missed"] and g["faces"] == 100 and seen == list(aggressive.ATTEMPTS)


@needs_cli
def test_aggressive_geometry_welds_drops_inner_parts_closes_and_reaches_the_budget(tmp_path):
    m = generated_prop(tmp_path / "gen.glb")
    prep = aggressive.prepare(make_lods._run, BIN, m, tmp_path / "aggr", [200])
    assert prep["ok"], prep.get("error")
    cf = prep["clean"]["facts"]
    assert cf["watertight"] and cf["components"] == 1, cf  # 8 patches welded, double wall + blob gone
    g = aggressive.geometry(make_lods._run, BIN, prep, 200, tmp_path / "aggr" / "LOD1")
    assert g["ok"] and not g.get("missed") and g["faces"] <= 204, g
    f = aggressive.mesh_facts(make_lods._run, BIN, Path(g["mesh"]))
    assert f["watertight"] and f["components"] == 1, f


@needs_cli
def test_a_missed_budget_exits_non_zero(tmp_path):  # FYM-KL1 + FYM-BH1
    m = generated_prop(tmp_path / "gen.glb")  # 8 UV patches + 2 more shells: keep-UV cannot reach 30 faces
    out = tmp_path / "miss"
    r = run("--in", m, "--out", out, "--faces", "30", "--route", "keep-uv", "--fymesher", BIN)
    doc = json.loads((out / "lods.json").read_text())
    e = doc["lods"][1]
    assert e["file"] == "LOD1.glb" and e["reached"] is False and e["faces"] > 30 * 1.02
    # FYM-BH1: exit 4 (was 3, FYM-KL1): one code with the CLI's EXIT_BUDGET_MISSED
    assert r.returncode == 4 and doc["all_reached"] is False, r.stderr
    assert "budget missed" in r.stderr and "(exit 4;" in r.stderr
    # the keep-UV CLI run itself exits 4 now (written over budget) and its mesh is still the LOD (read as written)
    keep = (e.get("candidates") or {}).get("keep-uv") or {}
    assert keep.get("rc") == 4 and keep.get("ok") is True, keep
    # --allow-over-budget: exit 0, lods.json still says so
    out2 = tmp_path / "miss_ok"
    r2 = run("--in", m, "--out", out2, "--faces", "30", "--route", "keep-uv", "--fymesher", BIN, "--allow-over-budget")
    doc2 = json.loads((out2 / "lods.json").read_text())
    assert r2.returncode == 0 and doc2["all_reached"] is False and doc2["lods"][1]["file"] == "LOD1.glb", r2.stderr
    assert "warning: budget missed" in r2.stderr and "accepted: --allow-over-budget" in r2.stderr


@pytest.mark.blender
@needs_cli
def test_k1v_lamp_with_bulb_per_lod_drop_from(tmp_path):
    lamp_glb = _write_textured_lamp_bulb_glb(tmp_path / "lamp_bulb.glb")
    out_drop = tmp_path / "lods_drop_from_3"
    r = run("--in", lamp_glb, "--out", out_drop, "--lods", "50,25,10,4", "--tex", "512",
            "--inner-parts", "drop-from:3", "--fymesher", BIN, timeout=1800, blender=True)
    assert r.returncode == 0, r.stderr
    doc = json.loads((out_drop / "lods.json").read_text(encoding="utf-8"))
    assert doc["inner_parts"] == "drop-from:3"
    assert [e["inner_parts"] for e in doc["lods"][1:]] == ["keep", "keep", "drop", "drop"]

    def diag_inner(mesh_path: Path) -> int:
        p = subprocess.run([BIN, "diagnose", str(mesh_path)], capture_output=True, text=True, check=True, timeout=120)
        return int(json.loads(p.stdout)["route_signals"]["inner_parts"])

    assert diag_inner(out_drop / "LOD1.glb") >= 1, "bulb must be kept in LOD1"
    assert diag_inner(out_drop / "LOD3.glb") == 0, "bulb must be gone from LOD3 under drop-from:3"

    # Compare LOD3 at the same 10% target with --inner-parts keep: dropping the hidden bulb reaches lower visible error
    # or lower face count at the same budget
    out_keep = tmp_path / "lods_all_keep"
    r2 = run("--in", lamp_glb, "--out", out_keep, "--lods", "10", "--route", "bake", "--tex", "512",
             "--inner-parts", "keep", "--fymesher", BIN, timeout=1800, blender=True)
    assert r2.returncode == 0, r2.stderr
    assert diag_inner(out_keep / "LOD1.glb") >= 1
    sc_drop = json.loads(subprocess.run([BIN, "bench-score", str(lamp_glb), str(out_drop / "LOD3.glb")],
                                        capture_output=True, text=True, check=True, timeout=120).stdout)["metrics"]
    sc_keep = json.loads(subprocess.run([BIN, "bench-score", str(lamp_glb), str(out_keep / "LOD1.glb")],
                                        capture_output=True, text=True, check=True, timeout=120).stdout)["metrics"]
    assert sc_drop["mean_vis"] < sc_keep["mean_vis"] or sc_drop["tris_out"] < sc_keep["tris_out"], (sc_drop, sc_keep)


@pytest.mark.blender
@needs_cli
def test_aggressive_route_end_to_end_bakes_new_uvs(tmp_path):
    m = generated_prop(tmp_path / "gen.glb")
    out = tmp_path / "aggr"
    r = run("--in", m, "--out", out, "--faces", "600,200", "--route", "aggressive", "--tex", "256",
            "--fymesher", BIN, timeout=1800, blender=True)
    assert r.returncode == 0, r.stderr
    doc = json.loads((out / "lods.json").read_text())
    assert doc["inner_parts"] == "drop" and doc["all_reached"]
    for e in doc["lods"][1:]:
        c = e["candidates"]["aggressive"]
        assert e["route"] == "aggressive" and e["reached"] and e["watertight"] and e["components"] == 1, c
        js, _ = glb_tools.read_glb(out / e["file"])
        assert js["materials"][0]["pbrMetallicRoughness"].get("baseColorTexture")
        assert max(v for v in c["report"]["ray_miss_pct"].values() if v is not None) < 2.0, c["report"]


def _fake_fn_run(rc_search: int, faces: int, watertight: bool, mv_fn: float, mv_dec: float):
    def run(cmd, timeout, cwd=None):
        cmd = [str(c) for c in cmd]
        if cmd[1] == "decimate":
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"x")
            return 0, "{}", "", 0.1
        if cmd[1].endswith("run.py"):
            # run.py refuses --families without the terms engine (exit 2): FS11's patch family lives there
            assert cmd[cmd.index("--engine") + 1] == "terms" and cmd[cmd.index("--families") + 1] == "+brep_patches"
            out = Path(cmd[cmd.index("--out") + 1])
            if rc_search == 0:
                out.mkdir(parents=True, exist_ok=True)
                (out / "structure.obj").write_text("v 0 0 0\n")
            return rc_search, "", "", 1.0
        if cmd[1] == "info":
            return 0, json.dumps({"watertight": {"faces": faces, "watertight": watertight}, "topology": {}}), "", 0.1
        if cmd[1] == "bench-score":
            mv = mv_fn if cmd[3].endswith(".obj") else mv_dec
            return 0, json.dumps({"metrics": {"mean_vis": mv}}), "", 0.1
        raise AssertionError(cmd)
    return run


@pytest.mark.parametrize("rc,faces,wt,mvf,kept,status", [
    (0, 100, True, 1.0e-3, True, "emitted"),     # ties within 5 %: kept
    (0, 100, True, 1.2e-3, False, "emitted"),    # worse on visible error
    (0, 100, False, 0.5e-3, False, "emitted"),   # not watertight
    (0, 120, True, 0.5e-3, False, "emitted"),    # over the budget
    (10, 0, True, 0.0, False, "declined"),       # the search declined: a recorded result
])
def test_functions_candidate_is_kept_only_when_it_wins_or_ties(tmp_path, rc, faces, wt, mvf, kept, status):
    prep = {"clean_mesh": str(tmp_path / "clean.glb")}
    geo = {"mesh": str(tmp_path / "dec.glb")}
    fn = aggressive.functions_candidate(_fake_fn_run(rc, faces, wt, mvf, 1.0e-3 / 1.04), "cli", "py",
                                        tmp_path / "src.glb", prep, geo, 100, tmp_path)
    assert (fn["kept"], fn["status"]) == (kept, status), fn
    assert fn.get("mesh") is None or fn["mesh"].endswith("structure.obj")


def test_prepare_retries_the_plain_clean_when_close_outer_opens_a_closed_input(tmp_path):
    calls = []

    def run(cmd, timeout, cwd=None):
        cmd = [str(c) for c in cmd]
        closing = "--params" in cmd and "close" in json.loads(cmd[cmd.index("--params") + 1])
        calls.append(cmd[1:3] + (["close"] if closing else []))
        if cmd[1] == "diagnose":
            return 0, json.dumps({"mesh": {"bbox_diag": 1.0, "faces": 10}}), "", 0.1
        if cmd[1] == "clean":
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"x")
            return (3, "", "fymesher: watertight rule broken", 0.1) if closing else (0, "{}", "", 0.1)
        if cmd[1] == "info":
            return 0, json.dumps({"watertight": {"faces": 10, "watertight": True}, "topology": {"components": 1}}), "", 0.1
        if cmd[1] == "dist":  # FYM-KL2 step 3: the skin invents nothing here
            return 0, json.dumps({"distance": {"ref_to_cand": {"p99": 0.0, "max": 0.0}}}), "", 0.1
        raise AssertionError(cmd)
    prep = aggressive.prepare(run, "cli", tmp_path / "in.glb", tmp_path / "w", [5])
    assert prep["ok"] and prep["clean"]["retry"]["rc"] == 0 and "watertight rule" in prep["clean"]["first_error"]
    assert [c[0] for c in calls] == ["diagnose", "clean", "clean", "info", "dist"]  # KL2: + the invented-surface check
    # FYM-KL2 (K1 base: clean keeps inner parts by default): the drop policy's retry keeps inner_parts drop, no close
    assert prep["clean"]["retry"]["params"] == {"inner_parts": "drop"} and calls[2] == ["clean", str(tmp_path / "in.glb")]


# ------------------------------------------------------------------ FYM-FIX211: the cap of _run
def _cap_survivor(pid: int, wait_s: float = 3.0) -> str | None:
    end = time.monotonic() + wait_s
    while (live := survivor(pid)) and time.monotonic() < end:
        time.sleep(0.05)
    if live:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    return live


def test_run_timeout_leaves_no_grandchild_in_another_session(tmp_path):
    """bake.py starts Blender, and route.py its arms, in their own sessions: the cap must reach them too."""
    own, same, cleaned = tmp_path / "own.pid", tmp_path / "same.pid", tmp_path / "cleaned"
    script = (f"trap 'echo x > {cleaned}; exit 0' TERM; "
              f"setsid sleep 40 >/dev/null 2>&1 & echo $! > {own}; "
              f"sleep 40 >/dev/null 2>&1 & echo $! > {same}; wait")
    rc, _, _, secs = make_lods._run(["sh", "-c", script], 2)
    survivors = {f.name: live for f in (own, same) if (live := _cap_survivor(int(f.read_text())))}
    assert not survivors, survivors
    assert rc == 124 and secs < 15.0
    assert cleaned.is_file(), "the child got no SIGTERM, so it could not clean up"


def test_run_cap_bounds_a_leftover_that_holds_the_pipe(tmp_path):
    pidfile = tmp_path / "left.pid"
    rc, _, _, secs = make_lods._run(["sh", "-c", f"sleep 40 & echo $! > {pidfile}; exit 3"], 2)
    live = _cap_survivor(int(pidfile.read_text()))
    assert not live, live
    assert rc == 3 and secs < 15.0


def test_run_keeps_exit_codes_when_sigchld_was_ignored():
    import signal

    prev = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        assert make_lods._run(["sh", "-c", "exit 3"], 10)[0] == 3
    finally:
        signal.signal(signal.SIGCHLD, prev)


def test_unchecked_obj_libraries_are_refused(tmp_path):
    names = " ".join(["y", "..\\x\\o.mtl", *(f"y{i}" for i in range(255))])  # 257 tokens
    (tmp_path / "m.obj").write_text(f"mtllib {names}\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    with pytest.raises(make_lods.Refused, match="257 tokens"):
        make_lods.check_obj_libraries(tmp_path / "m.obj")


# ------------------------------------------------------------------ FYM-LOD351: --reduce-first
def _record_cli_and_fake_bake(monkeypatch) -> list[list[str]]:
    """make_lods._run stays real for the CLI; bake.py (Blender) is replaced: it writes LOW as the baked mesh."""
    calls: list[list[str]] = []
    real = make_lods._run

    def fake(cmd, timeout, cwd=None):
        c = [str(x) for x in cmd]
        calls.append(c)
        if any(x.endswith("bake.py") for x in c):
            out = Path(c[c.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "low_baked.glb").write_bytes(Path(c[c.index("--low") + 1]).read_bytes())
            (out / "bake_report.json").write_text("{}")
            return 0, "", "", 0.0
        return real(cmd, timeout, cwd)

    monkeypatch.setattr(make_lods, "_run", fake)
    return calls


def _flag(c: list[str], name: str) -> str:
    return c[c.index(name) + 1]


@needs_cli
@pytest.mark.parametrize("route", [["--source", "generated"], ["--route", "bake"], []],
                         ids=["aggressive", "bake", "default"])
def test_reduce_first_runs_the_geometry_on_the_reduced_mesh_and_bakes_from_the_original(tmp_path, monkeypatch, route):
    m = generated_prop(tmp_path / "gen.glb")  # 2640 triangles
    calls = _record_cli_and_fake_bake(monkeypatch)
    out = tmp_path / "o"
    rc = make_lods.main(["--in", str(m), "--out", str(out), "--faces", "300", "--reduce-first", "1200",
                         "--fymesher", BIN, "--allow-over-budget", *route])
    assert rc == 0
    reduced = str(out.resolve() / "work" / "reduced.glb")
    assert calls[0][1:3] == ["decimate", str(m.resolve())] and _flag(calls[0], "--target-faces") == "1200"
    assert _flag(calls[0], "-o") == reduced
    doc = json.loads((out / "lods.json").read_text())
    r = doc["reduce_first"]
    assert r["requested"] == 1200 and 300 < r["faces"] <= 1320 and r["file"] == "work/reduced.glb"
    assert doc["input"]["faces"] == 2640 and sha(out / "LOD0.glb") == sha(m)
    assert doc["route_mode"] == ("aggressive" if route[:1] == ["--source"] else "bake")
    bakes = [c for c in calls if any(x.endswith("bake.py") for x in c)]
    assert bakes and all(_flag(c, "--high") == str(m.resolve()) for c in bakes), bakes
    # every geometry step reads the reduced mesh (or a file made from it), never the original
    geo = [c for c in calls[1:] if not any(x.endswith("bake.py") for x in c)
           and c[1:2] != ["dist"] and c[1:2] != ["bench-score"]]
    assert geo and not any(str(m.resolve()) in c for c in geo), [c for c in geo if str(m.resolve()) in c]


@needs_cli
def test_reduce_first_off_or_not_below_the_input_changes_nothing(tmp_path):
    m = textured(tmp_path)
    outs = []
    for i, extra in enumerate(([], ["--reduce-first", "off"], ["--reduce-first", "100000"])):
        out = tmp_path / f"o{i}"
        r = run("--in", m, "--out", out, "--lods", "50", "--route", "keep-uv", "--fymesher", BIN, *extra)
        assert r.returncode == 0, r.stderr
        doc = json.loads((out / "lods.json").read_text())
        assert "reduce_first" not in doc and not (out / "work" / "reduced.glb").exists()
        outs.append([sha(out / f"LOD{k}.glb") for k in (0, 1)])
    assert outs[0] == outs[1] == outs[2]


def test_reduce_first_refusals(tmp_path, fake_cli):
    m = textured(tmp_path, grid=12)  # 288 triangles
    nt = textured(tmp_path, "nt.glb", grid=12, texture=False)
    cases = [
        (m, ["--reduce-first", "x"], "--reduce-first"),
        (m, ["--reduce-first", "2"], "--reduce-first"),
        (m, ["--reduce-first", "100", "--route", "keep-uv"], "keep-uv"),
        (m, ["--reduce-first", "100", "--route", "best"], "best"),
        (m, ["--reduce-first", "100", "--faces", "100"], "largest LOD"),
        (nt, ["--reduce-first", "100", "--faces", "50"], "base-colour texture"),
    ]
    for i, (src, extra, msg) in enumerate(cases):
        r = run("--in", src, "--out", tmp_path / f"o{i}", *extra, "--fymesher", fake_cli)
        assert r.returncode == 2 and msg in r.stderr, (extra, r.returncode, r.stderr)
        assert not (tmp_path / f"o{i}").exists()


@pytest.mark.parametrize("extra,said", [([], True), (["--reduce-first", "off"], True),
                                        (["--route", "keep-uv"], False)])
def test_a_big_input_without_reduce_first_names_the_option_once(tmp_path, monkeypatch, capsys, fake_cli, extra, said):
    m = textured(tmp_path)  # 288 triangles; the threshold is lowered instead of writing 4M faces
    assert make_lods.BIG_INPUT_FACES == 4_000_000
    monkeypatch.setattr(make_lods, "BIG_INPUT_FACES", 100)
    make_lods.main(["--in", str(m), "--out", str(tmp_path / "o"), "--lods", "50", "--fymesher", str(fake_cli), *extra])
    lines = [x for x in capsys.readouterr().err.splitlines() if "--reduce-first" in x]
    assert len(lines) == (1 if said else 0), lines


def test_fix352_no_hint_without_texture(tmp_path, monkeypatch, capsys, fake_cli):
    m = textured(tmp_path, texture=False)
    monkeypatch.setattr(make_lods, "BIG_INPUT_FACES", 100)
    make_lods.main(["--in", str(m), "--out", str(tmp_path / "o"), "--lods", "50", "--fymesher", str(fake_cli)])
    assert "--reduce-first" not in capsys.readouterr().err


def test_fix352_solid_does_not_override_other_choices(tmp_path, fake_cli):
    m = textured(tmp_path)
    for extra in ([], ["--source", "generated", "--route", "bake"],
                  ["--source", "generated", "--inner-parts", "keep"],
                  ["--source", "generated", "--functions", sys.executable]):
        out = tmp_path / "o"
        r = run("--in", m, "--out", out, "--faces", "50", "--fymesher", fake_cli, "--solid", *extra)
        assert r.returncode == 2 and "--solid" in r.stderr and not out.exists(), r.stderr


@needs_cli
def test_fix352_solid_voxelizes_reduced_input_and_bakes_original(tmp_path, monkeypatch):
    m = generated_prop(tmp_path / "gen.glb")
    calls = _record_cli_and_fake_bake(monkeypatch)
    out = tmp_path / "o"
    assert make_lods.main(["--in", str(m), "--out", str(out), "--faces", "300", "--reduce-first", "1200",
                           "--source", "generated", "--solid", "--fymesher", BIN, "--allow-over-budget"]) == 0
    voxel, = [c for c in calls if c[1] == "voxel"]
    assert "--solid" in voxel and Path(voxel[2]) == out.resolve() / "work/reduced.glb"
    assert not any(c[1] == "clean" for c in calls)
    bake, = [c for c in calls if any(x.endswith("bake.py") for x in c)]
    assert _flag(bake, "--high") == str(m.resolve())
    doc = json.loads((out / "lods.json").read_text())
    assert doc["lods"][1]["candidates"]["aggressive"]["geometry"]["pick"] == "voxel_solid"


@needs_cli
def test_fix352_clean_has_own_stage_and_bad_surface_warns(tmp_path, monkeypatch, capsys):
    m = generated_prop(tmp_path / "gen.glb")
    _record_cli_and_fake_bake(monkeypatch)
    out = tmp_path / "o"
    monkeypatch.setattr(make_lods.aggressive, "dist_p99", lambda *a: 1.0)
    assert make_lods.main(["--in", str(m), "--out", str(out), "--faces", "300", "--reduce-first", "1200",
                           "--source", "generated", "--fymesher", BIN, "--allow-over-budget",
                           "--progress", str(tmp_path / "events")]) == 0
    events = [json.loads(s) for s in (tmp_path / "events").read_text().splitlines()]
    assert events[-1]["stage_count"] == 3
    lod = json.loads((out / "lods.json").read_text())["lods"][1]
    assert "p99" in lod["surface_warning"] and capsys.readouterr().err.count(lod["surface_warning"]) == 1


@needs_cli
def test_guard_folds_passes_through_aggressive_decimations(tmp_path, monkeypatch):
    m = generated_prop(tmp_path / "gen.glb")
    calls = _record_cli_and_fake_bake(monkeypatch)
    for mode, flags in [("plain", []), ("guard", ["--guard-folds"]),
                        ("crossings", ["--close-reject-crossings"]),
                        ("both", ["--guard-folds", "--close-reject-crossings"])]:
        calls.clear()
        assert make_lods.main(["--in", str(m), "--out", str(tmp_path / mode), "--faces", "300",
                               "--source", "generated", "--reduce-first", "1200", "--fymesher", BIN,
                               "--allow-over-budget", *flags]) == 0
        reductions = [c for c in calls if c[1] == "decimate"]
        assert len(reductions) >= 2
        assert all(("--guard-folds" in c) == ("--guard-folds" in flags) for c in reductions)
        params = json.loads(_flag(next(c for c in calls if c[1] == "clean"), "--params"))
        assert params.get("close_reject_crossings", False) == ("--close-reject-crossings" in flags)


@pytest.mark.parametrize("flag", ["--guard-folds", "--close-reject-crossings"])
def test_aggressive_guard_refusals(tmp_path, capsys, flag):
    for args in ([], ["--route", "auto"], ["--route", "keep-uv"], ["--route", "bake"], ["--route", "best"],
                 ["--source", "generated", "--route", "keep-uv"], ["--source", "generated", "--solid"]):
        assert make_lods.main(["--in", "in.glb", "--out", str(tmp_path / "out"), "--fymesher", sys.executable,
                               flag, *args]) == 2
        assert "require --route aggressive without --solid" in capsys.readouterr().err


@pytest.mark.parametrize("guard", [False, True])
def test_guard_closed_retries_and_functions(tmp_path, guard):
    calls = []

    def record(cmd, timeout):
        calls.append(cmd)
        return 1, "", "", 0

    prep = dict(dir=str(tmp_path), clean_mesh="clean.glb", solid_input="in.glb", guard_folds=guard)
    for key in ("closed_work_r1", "closed_work_r2", "closed_work"):
        prep[key] = {"mesh": key + ".glb"}
    for kind in ("closed_r1", "closed_r2", "closed_r3", "closed_decimate", "voxel", "voxel_solid"):
        aggressive._attempt(record, "cli", kind, prep, 100, tmp_path)
        cmd, = calls
        assert cmd[1] == ("voxel" if kind.startswith("voxel") else "decimate")
        assert ("--guard-folds" in cmd) == (guard and cmd[1] == "decimate")
        calls.clear()
    aggressive.functions_candidate(record, "cli", "py", tmp_path / "in.glb", prep, {}, 100, tmp_path)
    cmd, = calls
    assert cmd[1] == "decimate" and ("--guard-folds" in cmd) == guard


@pytest.mark.parametrize("policy", ["keep", "drop"])
def test_exit3_retry_keeps_closing_disabled(tmp_path, policy):
    params = []

    def run(cmd, timeout):
        if cmd[1] == "info":
            return 0, '{"watertight":{"watertight":true}}', "", 0
        if cmd[1] == "dist":
            return 0, '{"distance":{"ref_to_cand":{"p99":0.1,"max":0.2}}}', "", 0
        assert cmd[1] == "clean"
        params.append(json.loads(_flag(cmd, "--params")) if "--params" in cmd else {})
        if len(params) == 1:
            return 3, "", "opened closed input", 0
        Path(_flag(cmd, "-o")).touch()
        return 0, "", "", 0

    skin = aggressive._make_skin(run, "cli", tmp_path / "in.glb", tmp_path, policy, 1, close_reject_crossings=True)
    retry = {} if policy == "keep" else {"inner_parts": "drop"}
    assert skin["ok"] and skin["clean"]["retry"]["params"] == retry
    assert params == [dict(retry, close="outer", close_reject_crossings=True), retry, dict(retry, keep_closed=True)]


def test_fix352_surface_thresholds_are_relative_and_independent():
    warn = make_lods.surface_warning
    assert not warn({"cage": {"bbox_diag": 5, "dist_p99_low_to_high": .1},
                     "report": {"ray_miss_pct": {"basecolor": 16.8}}})
    assert "missed" in warn({"report": {"ray_miss_pct": {"basecolor": 26.4}}})
    assert "p99" in warn({"cage": {"bbox_diag": 1, "dist_p99_low_to_high": .1}})
