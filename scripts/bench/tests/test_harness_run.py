"""End-to-end and safety tests for `scripts/bench/run.py` and `scripts/bench/score.py` (FYM-L2b).

Builds a tiny synthetic set into a tmp dir via `scripts/bench/gen/build_set.py` and runs the
CLI binary copy from `FYMESHER_BIN` (no prlimit on pytest; each CLI subprocess runs sequentially
under timeout + prlimit + /usr/bin/time -v inside the harness).
"""
from __future__ import annotations

import errno
import json
import math
import os
import select
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fymesher_mcp import tools
from scripts._test_process import killed

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import _safety as S  # noqa: E402
from baselines.arms import parse_elapsed_seconds, parse_time_v  # noqa: E402
import run as run_mod  # noqa: E402
import score as score_mod  # noqa: E402

BUILD_SET = BENCH_DIR / "gen" / "build_set.py"
RUN_PY = BENCH_DIR / "run.py"
SCORE_PY = BENCH_DIR / "score.py"


def _need_bin() -> str:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit and not Path(explicit).exists():
        pytest.fail(f"FYMESHER_BIN is set but does not exist: {explicit}")
    try:
        return tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI absent ({e}); searched: {tools._candidates()}")


def _candidates_from_manifest(out: Path) -> dict:
    """(item, arm) -> the candidate mesh path the run wrote (run_manifest.json entries)."""
    doc = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    return {(e["item"], e["arm"]): Path(e["candidate"]) for e in doc["entries"]}


@pytest.fixture(scope="module")
def synth_set(tmp_path_factory) -> Path:
    dest = tmp_path_factory.mktemp("l2b_synth") / "synthetic"
    r = subprocess.run(
        [sys.executable, str(BUILD_SET), "--dest", str(dest), "--max-items", "4", "--jobs", "2"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, f"build_set failed:\n{r.stdout}\n{r.stderr}"
    assert (dest / "manifest.json").is_file()
    return dest


def test_parse_time_v_formats(tmp_path):
    assert parse_elapsed_seconds("0:01.25") == pytest.approx(1.25)
    assert parse_elapsed_seconds("1:02:03") == pytest.approx(3723.0)
    tf = tmp_path / "t.txt"
    tf.write_text(
        "\tCommand being timed: \"fymesher\"\n"
        "\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:02.50\n"
        "\tMaximum resident set size (kbytes): 123456\n",
        encoding="utf-8",
    )
    wall, rss = parse_time_v(tf)
    assert wall == pytest.approx(2.50)
    assert rss == 123456


def test_byte_equal_csv_on_rerun_3_items_x_3_arms(synth_set, tmp_path, meshfile):
    cli = _need_bin()
    manifest = synth_set / "manifest.json"
    out1 = tmp_path / "run_a"
    out2 = tmp_path / "run_b"

    common = [
        "--manifest", str(manifest),
        "--arms", "qem", "vclust", "vc_ours",
        "--budgets", "500",
        "--max-items", "3",
        "--bin", cli,
        "--python", sys.executable,
        "--samples", "10000",
        "--seed", "1",
    ]
    r1 = subprocess.run([sys.executable, str(RUN_PY), "--out", str(out1), *common], capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, str(RUN_PY), "--out", str(out2), *common], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr

    csv1_text = (out1 / "scores.csv").read_text(encoding="utf-8")
    csv2_text = (out2 / "scores.csv").read_text(encoding="utf-8")
    stripped1 = score_mod.strip_timing_columns(csv1_text)
    stripped2 = score_mod.strip_timing_columns(csv2_text)
    assert stripped1 == stripped2

    meta, rows = score_mod.read_csv(out1 / "scores.csv")
    meta_map = dict(meta)
    assert meta_map["schema"] == score_mod.CSV_SCHEMA
    assert meta_map["boundary_edges_source"] == "bench-score"
    assert len(rows) == 9  # 3 items x 3 arms x 1 budget
    # FYM-STR1: the written candidates, not only the CSV: qem / vc_ours land exactly on the 500 budget, closed;
    # vertex clustering overshoots a little and may open (its known trait), but never by more than 4 %
    cands = _candidates_from_manifest(out1)
    for row in rows:
        m = meshfile(cands[(row["item"], row["arm"])])
        assert m.tris == int(row["tris_out"]), (row["item"], row["arm"], m.tris, row["tris_out"])
        if row["arm"] == "vclust":
            assert 500 <= m.tris <= 520, (row["item"], m.tris)
        else:
            assert m.tris == 500 and m.boundary_edges == 0, (row["item"], row["arm"], m.tris, m.boundary_edges)
    assert list(rows[0].keys()) == score_mod.CSV_COLUMNS

    man1 = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
    truths = {r["truth"] for r in rows}
    assert truths == {"input", "design"}
    for e, r in zip(man1["entries"], rows):
        assert r["rc"] == "0"
        assert r["status"] == "ok"
        assert int(r["tris_out"]) > 0
        for col in ("mean_vis", "t2c_mean_vis", "haus_vis", "normal_dev_vis_deg", "normal_dev_vis_p95_deg",
                    "back_facing_vis_share", "hidden_tri_share", "hidden_area_share", "sliver_area_share",
                    "sliver_tri_share", "area_out", "area_ratio", "component_coverage", "components_out",
                    "boundary_edges", "wall_s", "peak_kb"):
            assert r[col] != "", f"expected {col} populated on {r['item']}/{r['arm']}"
        assert math.isfinite(float(r["wall_s"])) and float(r["wall_s"]) >= 0.0
        assert int(r["peak_kb"]) > 0
        score_dir = out1.joinpath(*e["work_rel"])
        score_doc = json.loads((score_dir / "score.json").read_text(encoding="utf-8"))
        # FYM-L2c bench-score emits hidden_area_share, sliver shares, area_out, boundary_edges natively.
        ha = float(r["hidden_area_share"])
        assert math.isfinite(ha) and 0.0 <= ha <= 1.0
        assert r["hidden_area_share"] == score_mod._fmt_cell("hidden_area_share", score_doc["metrics"]["hidden_area_share"])
        sa = float(r["sliver_area_share"])
        assert math.isfinite(sa) and 0.0 <= sa <= 1.0
        assert r["sliver_area_share"] == score_mod._fmt_cell("sliver_area_share", score_doc["metrics"]["sliver_area_share"])
        st = float(r["sliver_tri_share"])
        assert math.isfinite(st) and 0.0 <= st <= 1.0
        assert r["sliver_tri_share"] == score_mod._fmt_cell("sliver_tri_share", score_doc["metrics"]["sliver_tri_share"])
        ao = float(r["area_out"])
        assert math.isfinite(ao) and ao > 0.0
        assert r["area_out"] == score_mod._fmt_cell("area_out", score_doc["metrics"]["area_out"])
        # FYM-M2 bench-score emits back_facing_vis_share, area_ratio, component_coverage natively.
        bf = float(r["back_facing_vis_share"])
        assert math.isfinite(bf) and 0.0 <= bf <= 1.0
        assert r["back_facing_vis_share"] == score_mod._fmt_cell("back_facing_vis_share", score_doc["metrics"]["back_facing_vis_share"])
        ar = float(r["area_ratio"])
        assert math.isfinite(ar) and ar > 0.0
        assert r["area_ratio"] == score_mod._fmt_cell("area_ratio", score_doc["metrics"]["area_ratio"])
        cc = float(r["component_coverage"])
        assert math.isfinite(cc) and 0.0 <= cc <= 1.0
        assert r["component_coverage"] == score_mod._fmt_cell("component_coverage", score_doc["metrics"]["component_coverage"])
        assert not (score_dir / "info.json").exists(), "native bench-score boundary_edges must skip fymesher info"
        if r["truth"] == "design":
            assert r["degrader_calibrated"] == "false"  # synthetic_v3 is built on the invented magnitudes
            # with the L14 file, only the arm with a registered unregularised counterpart (qem: itself) is guarded
            assert r["guard"] == ("pass" if r["arm"] == "qem" else "uncalibrated"), r["arm"]


def test_builtin_recipe_arm_matches_legacy_qem(synth_set, tmp_path, meshfile):
    cli = _need_bin()
    out = tmp_path / "run_builtin"
    r = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(synth_set / "manifest.json"),
            "--out", str(out),
            "--arms", "qem", "builtin:decimate",
            "--budgets", "500",
            "--max-items", "1",
            "--bin", cli,
            "--samples", "10000",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    _, rows = score_mod.read_csv(out / "scores.csv")
    assert len(rows) == 2
    by_arm = {row["arm"]: row for row in rows}
    assert by_arm["builtin:decimate"]["rc"] == "0"
    assert by_arm["builtin:decimate"]["status"] == "ok"
    assert by_arm["builtin:decimate"]["module_version"] == "decimate.qem@1"
    assert by_arm["builtin:decimate"]["mean_vis"] == by_arm["qem"]["mean_vis"]
    assert by_arm["builtin:decimate"]["t2c_mean_vis"] == by_arm["qem"]["t2c_mean_vis"]
    # FYM-STR1: both written candidates: below the input, at the 500 budget, closed (the synthetic box is closed)
    cands = _candidates_from_manifest(out)
    ref = meshfile(json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["entries"][0]["reference"])
    for arm in ("qem", "builtin:decimate"):
        m = meshfile(cands[("box_00__clean", arm)])
        assert m.tris <= 500 < ref.tris and m.boundary_edges == 0, (arm, m.tris, ref.tris, m.boundary_edges)


def test_failing_arms_yield_rows_never_crash(synth_set, tmp_path):
    cli = _need_bin()
    out = tmp_path / "run_fail"
    # Budget 2 causes vc_ours (`fymesher voxel --faces 2`) to exit 2 cleanly;
    # builtin:nonexistent exits 2 cleanly; bogus_arm returns unknown_arm; qem runs cleanly.
    r = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(synth_set / "manifest.json"),
            "--out", str(out),
            "--arms", "qem", "vc_ours", "builtin:does_not_exist", "bogus_arm",
            "--budgets", "2",
            "--max-items", "1",
            "--bin", cli,
            "--samples", "5000",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    _, rows = score_mod.read_csv(out / "scores.csv")
    assert len(rows) == 4
    by_arm = {row["arm"]: row for row in rows}

    assert by_arm["vc_ours"]["rc"] == "2"
    assert by_arm["vc_ours"]["status"] == "arm_error"
    assert by_arm["vc_ours"]["mean_vis"] == ""

    assert by_arm["builtin:does_not_exist"]["rc"] == "2"
    assert by_arm["builtin:does_not_exist"]["status"] == "arm_error"
    assert by_arm["builtin:does_not_exist"]["mean_vis"] == ""

    assert by_arm["bogus_arm"]["rc"] == "2"
    assert by_arm["bogus_arm"]["status"] == "unknown_arm"
    assert by_arm["bogus_arm"]["mean_vis"] == ""

    # Failing row is refused by win().
    ok, reasons = score_mod.win(by_arm["vc_ours"], by_arm["qem"])
    assert ok is False
    assert any("rc=2" in x for x in reasons)


def test_broken_candidate_mesh_yields_status_row(synth_set, tmp_path):
    cli = _need_bin()
    manifest_doc = json.loads((synth_set / "manifest.json").read_text(encoding="utf-8"))
    ref_mesh = synth_set / manifest_doc["items"][0]["mesh"]
    empty_obj = tmp_path / "empty.obj"
    empty_obj.write_text("# empty mesh\nv 0 0 0\n", encoding="utf-8")

    out_root = tmp_path / "score_empty"
    out_root.mkdir()
    row = score_mod.score_entry(
        {
            "set": "synthetic_v3",
            "item": "box_00__clean",
            "shape_id": "box_00",
            "labels": "planar_hard",
            "provenance": "synthetic-clean",
            "truth": "input",
            "budget": 500,
            "arm": "broken_arm",
            "module_version": "broken/1",
            "rc": 0,
            "status": "ok",
            "reference": str(ref_mesh),
            "candidate": str(empty_obj),
            "design": None,
            "degrader_calibrated": None,
            "wall_s": 0.01,
            "peak_kb": 1000,
            "work_rel": ("outputs", "box_00__clean", "broken_arm", "b500"),
        },
        fymesher_bin=cli,
        out_root=out_root,
        samples=5000,
    )
    assert row["rc"] == 0
    assert row["status"] == "empty"
    assert row["tris_out"] == 0
    assert row["mean_vis"] is None


def test_safety_refusals_run_and_score(synth_set, tmp_path, monkeypatch):
    home = tmp_path / "fakehome"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    gitwt = tmp_path / "gitwt"
    (gitwt / ".git").mkdir(parents=True)

    manifest = synth_set / "manifest.json"
    bad_dirs = [
        S.REPO / "should_not_exist_l2b",
        gitwt / "out",
        home,
        Path("/run/media") / "user/vol/l2b_out",
        synth_set / "nested_out",  # inside read-only dataset dir
    ]
    for bad in bad_dirs:
        r = subprocess.run(
            [
                sys.executable, str(RUN_PY),
                "--manifest", str(manifest),
                "--out", str(bad),
                "--arms", "vclust",
                "--budgets", "500",
                "--max-items", "1",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 2, f"expected refusal for {bad}, got rc={r.returncode}"
        assert "unsafe" in r.stderr
        assert "\n" not in r.stderr.strip()
        if bad not in (home, Path("/run/media") / "user/vol/l2b_out"):
            assert not bad.exists()

    # score.py refuses unsafe --run-dir and unsafe --out.
    r_sc = subprocess.run(
        [sys.executable, str(SCORE_PY), "--run-dir", str(gitwt / "run")],
        capture_output=True,
        text=True,
    )
    assert r_sc.returncode == 2
    assert "unsafe" in r_sc.stderr

    # Planted symlink inside an accepted --out pointing into gitwt is refused before writing.
    sneaky = tmp_path / "sneaky_out"
    sneaky.mkdir()
    (sneaky / "outputs").symlink_to(gitwt)
    r_sym = subprocess.run(
        [
            sys.executable, str(RUN_PY),
            "--manifest", str(manifest),
            "--out", str(sneaky),
            "--arms", "vclust",
            "--budgets", "500",
            "--max-items", "1",
        ],
        capture_output=True,
        text=True,
    )
    assert r_sym.returncode == 2
    assert "unsafe" in r_sym.stderr
    assert sorted(p.name for p in gitwt.iterdir()) == [".git"]



# ---- REV-FYM-L2b: CSV == direct bench-score, bounded / killed subprocesses, no stale results ----

def _assert_file_is_what_was_reported(mesh, reference, tris_out):
    """FYM-STR7: open the judged mesh: its face count is the reported one and it lies inside the reference's bounds."""
    trimesh = pytest.importorskip("trimesh")
    m, ref = (trimesh.load(str(p), force="mesh", process=False) for p in (mesh, reference))
    assert len(m.faces) == int(tris_out), (str(mesh), len(m.faces), tris_out)
    (lo, hi), (rlo, rhi) = m.bounds, ref.bounds
    eps = 0.005 * math.dist(rlo, rhi)
    assert all(lo[k] >= rlo[k] - eps and hi[k] <= rhi[k] + eps for k in range(3)), (str(mesh), m.bounds, ref.bounds)


def test_csv_rows_equal_direct_bench_score_and_info(synth_set, tmp_path):
    """Every CSV metric equals a direct `fymesher bench-score` (+ `fymesher info`) call with the same arguments;
    2 budgets keep separate outputs (tris_out <= 1.02 x budget); design items are scored with --design."""
    cli = _need_bin()
    out = tmp_path / "run_direct"
    r = subprocess.run([sys.executable, str(RUN_PY), "--manifest", str(synth_set / "manifest.json"), "--out", str(out),
                        "--arms", "qem", "vclust", "--budgets", "200", "500", "--max-items", "2", "--bin", cli,
                        "--samples", "5000", "--seed", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    meta, rows = score_mod.read_csv(out / "scores.csv")
    assert dict(meta)["boundary_edges_source"] == "bench-score"
    assert len(rows) == len(man["entries"]) == 8
    assert {row["truth"] for row in rows} == {"input", "design"}
    for e, row in zip(man["entries"], rows):
        assert row["status"] == "ok", row
        assert 0 < int(row["tris_out"]) <= 1.02 * int(row["budget"])
        _assert_file_is_what_was_reported(e["candidate"], e["reference"], row["tris_out"])
        cmd = [cli, "bench-score", e["reference"], e["candidate"], "--samples", "5000", "--seed", "1", "--json"]
        if e.get("design"):
            cmd += ["--design", e["design"]]
        d = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        info = json.loads(subprocess.run([cli, "info", e["candidate"]], capture_output=True, text=True, check=True).stdout)
        assert d["metrics"]["boundary_edges"] == info["topology"]["boundary_edges"]
        assert not (out.joinpath(*e["work_rel"]) / "info.json").exists()
        direct = dict(d["metrics"], t2c_mean_vis=d["truth_to_candidate"]["mean_vis"], tris_out=d["tris_out"])
        for col, val in direct.items():
            if col in row:
                assert row[col] == score_mod._fmt_cell(col, val), (row["item"], row["arm"], row["budget"], col)


def _child_prog(code: str) -> str:
    return f"import json, sys; sys.path.insert(0, {str(BENCH_DIR)!r})\nfrom baselines import arms\n" + code


def _bounded_in_child(code: str, timeout: float = 60.0) -> dict:
    """Run a run_bounded call in a child Python (so a broken bound fails this test instead of hanging it)."""
    r = subprocess.run([sys.executable, "-c", _child_prog(code)], capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


# Wait-only owner for tests that orphan a process on purpose. It is a subreaper for its own descendants only and it
# never sends a signal. It reports the target's PID, then its exit status (WNOWAIT: the PID stays pinned), and holds
# every dead child as a zombie until stdin reaches EOF. Then it reaps only dead or irrevocably killed children:
# 0 = no child left (ECHILD), 3 = a live survivor, which passes unharmed to the next ancestor (a strict runner sees it).
_OWNER_SRC = """\
import ctypes, json, os, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
from scripts._test_process import killed

def say(**msg):
    sys.stdout.write(json.dumps(msg) + "\\n")
    sys.stdout.flush()

signal.signal(signal.SIGCHLD, signal.SIG_DFL)
libc = ctypes.CDLL(None, use_errno=True)
one, zero = ctypes.c_ulong(1), ctypes.c_ulong(0)
if libc.prctl(36, one, zero, zero, zero) != 0:  # PR_SET_CHILD_SUBREAPER
    raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
with open(sys.argv[1], "wb") as out, open(sys.argv[2], "wb") as err:
    target = subprocess.Popen(sys.argv[4:], stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                              start_new_session=sys.argv[3] == "new-session")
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
        # WNOHANG can miss a child already sent SIGKILL. Reap only a proven kill,
        # never block on a survivor or give it another chance to exit.
        children = list(map(int, Path('/proc/thread-self/children').read_text().split()))
        if not children or not all(killed(p) for p in children):
            echild = False
            break
        pid, status = os.waitpid(children[0], 0)
    reaped[pid] = os.waitstatus_to_exitcode(status)
say(reaped=reaped, echild=echild)
sys.exit(0 if echild else 3)
"""


def _owner_argv(work: Path, argv: list[str], new_session: bool = False) -> list[str]:
    work.mkdir()
    return [sys.executable, "-c", _OWNER_SRC, str(BENCH_DIR.parents[1]), str(work / "out"), str(work / "err"),
            "new-session" if new_session else "same-session", *argv]


class _Owner:
    """Test side of _OWNER_SRC. `target` is the PID to signal, never `p`. Until release() no PID of the tree is reused.
    `new_session` applies to the target only. `preexec_fn` runs before the owner; the target inherits the SIGINT
    disposition it sets (the signal tests assert that on the target itself)."""

    def __init__(self, work: Path, argv: list[str], *, new_session: bool = False, preexec_fn=None):
        self.work = work
        self.target: int | None = None
        self.rc: int | None = None
        self.report: dict | None = None
        # Unbuffered: a buffered readline could swallow the next message and make select() miss it.
        self.p = subprocess.Popen(_owner_argv(work, argv, new_session), bufsize=0, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=preexec_fn)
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

    def wait_target(self, timeout: float) -> int:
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
        if self.rc is None and self.target is not None and self.p.poll() is None:
            os.kill(self.target, signal.SIGKILL)  # the target hung (as subprocess.run(timeout=) does); PID still pinned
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


def _proc_ids(pid: int) -> tuple[str, int, int, int]:
    """(state, ppid, pgid, sid) from /proc."""
    f = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()
    return f[0], int(f[1]), int(f[2]), int(f[3])


def _wait_zombie(pid: int, timeout: float = 5.0) -> None:
    """The owner must still hold the dead child: a missing /proc entry (reaped too early) is an error here."""
    deadline = time.monotonic() + timeout
    while _proc_ids(pid)[0] != "Z":
        assert time.monotonic() < deadline, f"process {pid} is still running: {_proc_ids(pid)}"
        time.sleep(0.01)


def _assert_arm_killed_then_release(own: _Owner, pid: int) -> None:
    """After the harness has exited: the arm is dead by the harness's own kill, and so is everything else it started.
    One look, no grace period and no kill, so a survivor fails here and stays visible to a strict runner.
    `pid` may be missing from the report: a dying /usr/bin/time can still reap its killed child itself."""
    assert not _pid_alive(pid), f"arm process {pid} survived the harness: {_proc_ids(pid)}"
    report = own.release()
    assert report["echild"] is True, f"another process of the harness is still alive: {report}"
    assert report["reaped"].get(str(pid), -signal.SIGKILL) == -signal.SIGKILL, report
    assert own.p.returncode == 0


_ORPHAN_SLEEP = "sleep 30 >/dev/null 2>&1 & echo $!"


def test_owner_reaps_a_dead_orphan_only_after_release(tmp_path):
    with _Owner(tmp_path / "owner", ["sh", "-c", _ORPHAN_SLEEP + "; exit 7"]) as own:
        assert own.wait_target(20.0) == 7  # the target's own exit status, not the owner's
        orphan = int(own.output())
        assert _pid_alive(orphan) and _proc_ids(orphan)[1] == own.p.pid
        os.kill(orphan, signal.SIGKILL)
        _wait_zombie(orphan)
        report = own.release()
    assert report == {"reaped": {str(own.target): 7, str(orphan): -signal.SIGKILL}, "echild": True}
    assert own.p.returncode == 0


def test_owner_leaves_a_live_survivor_running_and_reports_it(tmp_path):
    """The inner owner is released at once (stdin = /dev/null) while its orphan lives; the outer one adopts that orphan,
    so this test itself leaves nothing behind."""
    inner = _owner_argv(tmp_path / "inner", ["sh", "-c", _ORPHAN_SLEEP])
    with _Owner(tmp_path / "outer", inner) as own:
        assert own.wait_target(20.0) == 3, own.output("err")
        survivor = int((tmp_path / "inner" / "out").read_text())
        inner_report = json.loads(own.output().splitlines()[-1])
        assert inner_report["echild"] is False and str(survivor) not in inner_report["reaped"]
        assert _pid_alive(survivor) and _proc_ids(survivor)[1] == own.p.pid
        os.kill(survivor, signal.SIGKILL)
        _wait_zombie(survivor)
        report = own.release()
    assert report["echild"] is True and report["reaped"][str(survivor)] == -signal.SIGKILL


def test_owner_start_failure_reaches_the_test(tmp_path):
    with pytest.raises(AssertionError, match="(?s)owner died.*FileNotFoundError"):
        _Owner(tmp_path / "owner", [str(tmp_path / "missing")])


def test_owner_with_a_hanging_target_fails_the_test_and_is_cleaned_up(tmp_path):
    with pytest.raises(AssertionError, match="no message from the owner"):
        with _Owner(tmp_path / "owner", ["sleep", "30"]) as own:
            own.wait_target(0.3)
    assert own.report == {"reaped": {str(own.target): -signal.SIGKILL}, "echild": True}


@pytest.mark.parametrize("sigint_ignored", [False, True], ids=["sigint-default", "sigint-ignored"])
def test_owner_gives_the_target_its_own_session_and_the_sigint_state(tmp_path, sigint_ignored):
    """A group signal to the target's session must reach the target itself and must not reach the owner or pytest."""
    pre = _sigint_ignored_in_child if sigint_ignored else _sigint_default_in_child
    with _Owner(tmp_path / "owner", ["sleep", "30"], new_session=True, preexec_fn=pre) as own:
        assert _proc_ids(own.target)[1:] == (own.p.pid, own.target, own.target)
        assert _proc_ids(own.p.pid)[2] == os.getpgrp()
        assert bool(_sig_mask(own.target, "SigIgn") & (1 << (signal.SIGINT - 1))) is sigint_ignored
        os.killpg(own.target, signal.SIGTERM)
        assert own.wait_target(20.0) == -signal.SIGTERM
        report = own.release()
    assert report == {"reaped": {str(own.target): -signal.SIGTERM}, "echild": True}
    assert own.p.returncode == 0


@pytest.mark.parametrize("harness", ["timeout", "score", "run"])
def test_owner_keeps_a_missed_kill_of_the_harness_visible(tmp_path, request, harness):
    """Negative control for the tests that use _assert_arm_killed_then_release: the same harness with _kill_group
    disabled. The check must fail, and the inner owner must exit 3 and leave the arm running. The outer owner adopts
    the arm, so this test can end it after the observation and leaves nothing behind."""
    if harness == "timeout":
        fake, pidfile = _sigterm_ignoring_bin(tmp_path)
        code = (f"arms.run_bounded([{str(fake)!r}, 'x'], arms.Path({str(tmp_path / 'm.time')!r}), timeout_s=1, "
                "kill_after_s=1)\n")
    else:
        if harness == "score":
            fake, pidfile, run_dir = _score_run_dir_with_hanging_bin(tmp_path, "mutant")
            argv = [str(SCORE_PY), "--run-dir", str(run_dir)]
        else:
            fake, pidfile = _sigterm_ignoring_bin(tmp_path)
            argv = [str(RUN_PY), "--manifest", str(request.getfixturevalue("synth_set") / "manifest.json"),
                    "--out", str(tmp_path / "run_mutant"), "--arms", "qem", "--budgets", "500", "--max-items", "1"]
        argv += ["--timeout", "120", "--bin", str(fake)]
        code = f"import runpy\nsys.argv = {argv!r}\nrunpy.run_path(sys.argv[0], run_name='__main__')\n"
    prog = _child_prog("arms._kill_group = lambda proc: None\n" + code)
    inner = _owner_argv(tmp_path / "inner", [sys.executable, "-c", prog])
    with _Owner(tmp_path / "outer", inner) as own:
        if harness != "timeout":
            deadline = time.monotonic() + 30
            while not (pidfile.exists() and pidfile.read_text().strip()) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pidfile.exists(), "fake arm never started"
            os.kill(json.loads(own.output().splitlines()[0])["target"], signal.SIGTERM)  # the harness, not an owner
        assert own.wait_target(30.0) == 3, own.output("err")
        _, inner_rc, inner_report = (json.loads(line) for line in own.output().splitlines())
        assert inner_rc == {"rc": 0 if harness == "timeout" else 130}, (tmp_path / "inner" / "err").read_text()
        arm = int(pidfile.read_text())
        assert inner_report["echild"] is False and str(arm) not in inner_report["reaped"]
        with pytest.raises(AssertionError, match="survived the harness"):
            _assert_arm_killed_then_release(own, arm)
        assert own.report is None  # the failed check has not released (reaped) anything

        # Test-owned cleanup, only now: the arm and its live ancestors below the outer owner. Topmost first, so that
        # each one is the owner's own child, and thus pinned, when it is killed.
        chain = [arm]
        while (parent := _proc_ids(chain[-1])[1]) != own.p.pid:
            assert parent > 1 and len(chain) < 5, f"the arm is not below the outer owner: {chain}, {parent}"
            chain.append(parent)
        for pid in reversed(chain):
            assert _proc_ids(pid)[1] == own.p.pid
            os.kill(pid, signal.SIGKILL)
            _wait_zombie(pid)
        report = own.release()
    assert report["echild"] is True and report["reaped"][str(arm)] == -signal.SIGKILL


@pytest.mark.parametrize("kill_works", [True, False], ids=["real", "noop-mutant"])
def test_run_bounded_kills_a_background_process_left_in_the_arm_group(tmp_path, kill_works):
    """`real`: _kill_group's SIGKILL, and nothing else, ends the leftover. `noop-mutant`: without it the same liveness
    check sees a survivor, so the owner does not hide a missed kill."""
    pidf = tmp_path / "bg.pid"
    arm = ["sh", "-c", 'sleep 30 >/dev/null 2>&1 & echo $! > "$1"', "sh", str(pidf)]
    code = (("" if kill_works else "arms._kill_group = lambda proc: None\n")
            + f"r = arms.run_bounded({arm!r}, arms.Path({str(tmp_path / 'bg.time')!r}), timeout_s=10)\n"
            "print(json.dumps({'rc': r.rc}))")
    with _Owner(tmp_path / "owner", [sys.executable, "-c", _child_prog(code)]) as own:
        assert own.wait_target(30.0) == 0, own.output("err")
        assert json.loads(own.output()) == {"rc": 0}
        pid = int(pidf.read_text())
        if kill_works:
            # No cleanup kill on failure: a survivor must stay visible to a strict runner (it ends by itself in 30 s).
            assert not _pid_alive(pid), f"leftover arm process survived run_bounded: {_proc_ids(pid)}"
        else:
            assert _pid_alive(pid)
            _, ppid, pgid, _ = _proc_ids(pid)
            assert ppid == own.p.pid and pgid not in (pid, os.getpgrp())  # orphaned, still in the arm's own group
            os.kill(pid, signal.SIGKILL)
        _wait_zombie(pid)
        report = own.release()
    assert report["echild"] is True and report["reaped"][str(pid)] == -signal.SIGKILL


def _sigint_default_in_child() -> None:
    """preexec_fn: undo an inherited SIGINT=ignore (a shell starting pytest as a background job sets it), so the
    child's Python installs its KeyboardInterrupt handler."""
    import signal as _signal
    _signal.signal(_signal.SIGINT, _signal.SIG_DFL)


def _sigint_ignored_in_child() -> None:
    import signal as _signal
    _signal.signal(_signal.SIGINT, _signal.SIG_IGN)


def _sig_mask(pid: int, field: str) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1], 16)
    raise AssertionError(f"{field} missing in /proc/{pid}/status")


def _assert_sigint_state(pid: int, *, caught: bool) -> None:
    """Precondition of the signal tests, asserted: SIGINT is caught (Python handler) or ignored in the child."""
    bit = 1 << (2 - 1)
    got = bool(_sig_mask(pid, "SigCgt") & bit)
    ign = bool(_sig_mask(pid, "SigIgn") & bit)
    want = "SIGINT caught by the child's Python handler" if caught else "SIGINT ignored at start"
    assert (got if caught else ign), (
        f"test precondition broken: expected {want} (SigCgt={got}, SigIgn={ign}); the test process inherited a "
        "SIGINT disposition the child start did not reset")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
    except ProcessLookupError:  # gone between the open and the read
        return False
    except FileNotFoundError:
        return not Path("/proc/self/stat").exists()  # no /proc at all: the signal probe above decides
    return st.split(")")[-1].split()[0] != "Z" and not killed(pid)


def _stat_read_gives(monkeypatch, pid: int, outcome) -> None:
    """`/proc/<pid>/stat` raises `outcome` (an exception) or reads as `outcome` (a string); no real race."""
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if str(self) != f"/proc/{pid}/stat":
            return real(self, *args, **kwargs)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="simulates reads of Linux /proc")
@pytest.mark.parametrize("outcome, expected", [
    pytest.param(FileNotFoundError(errno.ENOENT, 'gone before the open'), False, id='enoent'),
    pytest.param(OSError(errno.ESRCH, 'gone between open and read'), False, id='esrch'),
    pytest.param(PermissionError(errno.EACCES, 'denied'), PermissionError, id='eacces'),
])
def test_pid_alive_when_the_stat_read_goes_wrong(monkeypatch, outcome, expected):
    pid = os.getpid()  # alive, so a signal probe passes and only the simulated read decides
    _stat_read_gives(monkeypatch, pid, outcome)
    if isinstance(expected, type):
        with pytest.raises(expected):
            _pid_alive(pid)
    else:
        assert _pid_alive(pid) is expected


def test_arm_verdict_with_pending_signals(monkeypatch):
    pid = os.getpid()
    real = Path.read_text
    reads = []

    def read(self, *args, **kwargs):
        if self != Path(f"/proc/{pid}/status"):
            return real(self, *args, **kwargs)
        reads.append(self)
        return f"State:\tR (running)\nSigPnd:\t{private:016x}\nShdPnd:\t{shared:016x}\n"

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("no grace period"))
    monkeypatch.setattr(os, "kill", lambda p, sig: None if sig == 0 else pytest.fail("no cleanup kill"))
    for private, shared in ((0, 0), (0x4000, 0x200)):
        reads.clear()
        with pytest.raises(AssertionError, match="survived the harness"):
            _assert_arm_killed_then_release(None, pid)  # must fail before release
        assert len(reads) <= 1
    for private, shared in ((0x100, 0), (0, 0x4100)):
        reads.clear()
        assert not _pid_alive(pid)
        assert len(reads) == 1


def _sigterm_ignoring_bin(tmp_path: Path) -> tuple[Path, Path]:
    pidfile = tmp_path / "hang.pid"
    fake = tmp_path / "fake_hang"
    fake.write_text('#!/bin/bash\n[ "$1" = "--version" ] && { echo fake 0; exit 0; }\n'
                    f'trap "" TERM INT\npidfile={shlex.quote(str(pidfile))}\n'
                    'echo $$ > "$pidfile.part" && mv "$pidfile.part" "$pidfile" || exit 1\n'
                    'exec sleep 300\n', encoding="utf-8")
    fake.chmod(0o755)
    return fake, pidfile


def test_arm_ignoring_sigterm_ends_at_timeout_without_orphan(tmp_path):
    fake, pidfile = _sigterm_ignoring_bin(tmp_path)
    prog = _child_prog(
        f"r = arms.run_bounded([{str(fake)!r}, 'x'], arms.Path({str(tmp_path / 'a.time')!r}), timeout_s=1, kill_after_s=1)\n"
        "print(json.dumps({'rc': r.rc, 'status': arms.classify_rc(r.rc), 'wall': r.wall_s}))")
    with _Owner(tmp_path / "owner", [sys.executable, "-c", prog]) as own:
        # a generous 60s timeout (>= 20x the ~2s idle time, well below sleep 300)
        assert own.wait_target(60.0) == 0, own.output("err")
        res = json.loads(own.output().strip().splitlines()[-1])
        assert res["rc"] == 124 and res["status"] == "timeout"
        assert res["wall"] >= 1.0
        _assert_arm_killed_then_release(own, int(pidfile.read_text()))


def test_arm_over_the_memory_cap_is_a_status_row(tmp_path):
    res = _bounded_in_child(
        f"r = arms.run_bounded([sys.executable, '-c', 'b = bytearray(1_500_000_000)'], arms.Path({str(tmp_path / 'm.time')!r}),"
        " timeout_s=60, mem_bytes=400_000_000)\n"
        "print(json.dumps({'rc': r.rc, 'status': arms.classify_rc(r.rc)}))")
    assert res["rc"] != 0 and res["status"] != "ok"


def test_sigterm_mid_run_kills_the_arm_and_leaves_no_stale_results(synth_set, tmp_path):
    import signal as _signal
    import time as _time
    fake, pidfile = _sigterm_ignoring_bin(tmp_path)
    out = tmp_path / "run_sig"
    out.mkdir()
    (out / "run_manifest.json").write_text('{"schema": "fymesher.bench_run/1", "entries": []}\n', encoding="utf-8")  # a previous, complete run
    (out / "scores.csv").write_text("# schema: fymesher.bench_csv/1\nset\nold\n", encoding="utf-8")
    argv = [sys.executable, str(RUN_PY), "--manifest", str(synth_set / "manifest.json"), "--out", str(out),
            "--arms", "qem", "--budgets", "500", "--max-items", "1", "--timeout", "120", "--bin", str(fake)]
    with _Owner(tmp_path / "owner", argv) as own:
        deadline = _time.monotonic() + 30
        while not pidfile.exists() and _time.monotonic() < deadline:
            _time.sleep(0.1)
        assert pidfile.exists(), "fake arm never started"
        os.kill(own.target, _signal.SIGTERM)
        rc = own.wait_target(30.0)
        err = own.output("err")
        assert rc == 130, err
        assert "interrupted" in err and "Traceback" not in err
        assert not (out / "run_manifest.json").exists() and not (out / "scores.csv").exists()
        _assert_arm_killed_then_release(own, int(pidfile.read_text()))


def test_score_refuses_unsafe_out_before_scoring_anything(synth_set, tmp_path, monkeypatch):
    cli = _need_bin()
    good = tmp_path / "good"
    r = subprocess.run([sys.executable, str(RUN_PY), "--manifest", str(synth_set / "manifest.json"), "--out", str(good),
                        "--arms", "qem", "--budgets", "500", "--max-items", "1", "--bin", cli, "--no-score"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    gitwt = tmp_path / "gitwt"
    (gitwt / ".git").mkdir(parents=True)
    before = sorted(str(x) for x in good.rglob("*"))
    r2 = subprocess.run([sys.executable, str(SCORE_PY), "--run-dir", str(good), "--out", str(gitwt / "s.csv"), "--bin", cli],
                        capture_output=True, text=True)
    assert r2.returncode == 2 and "unsafe" in r2.stderr
    assert sorted(str(x) for x in good.rglob("*")) == before  # no score.json / info.json written first
    assert sorted(x.name for x in gitwt.iterdir()) == [".git"]


def test_missing_design_mesh_is_a_status_row_not_a_silent_input_score(synth_set, tmp_path):
    cli = _need_bin()
    doc = json.loads((synth_set / "manifest.json").read_text(encoding="utf-8"))
    ref = synth_set / doc["items"][0]["mesh"]
    out_root = tmp_path / "score_nodesign"
    out_root.mkdir()
    row = score_mod.score_entry(
        {"set": "s", "item": "i", "truth": "design", "budget": 500, "arm": "qem", "rc": 0, "status": "ok",
         "reference": str(ref), "candidate": str(ref), "design": str(tmp_path / "gone.glb"),
         "degrader_calibrated": False, "work_rel": ("outputs", "i", "qem", "b500")},
        fymesher_bin=cli, out_root=out_root, samples=2000)
    assert row["status"] == "missing_design" and row["rc"] == 2 and row["mean_vis"] is None


# ---- REV-FYM-L2br: unreaped group kill safety, setsid non-hang, bounded output, score SIGINT/SIGTERM, atomic .partial ----

def test_kill_group_runs_before_reap_and_never_targets_foreign_pgids(tmp_path, monkeypatch):
    from baselines import arms

    seen: list[tuple[int, bool]] = []
    real_killpg = os.killpg

    def spy_killpg(pgid: int, sig: int) -> None:
        seen.append((pgid, Path(f"/proc/{pgid}").exists()))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", spy_killpg)
    res = arms.run_bounded(["/bin/true"], tmp_path / "ok.time", timeout_s=5)
    assert res.rc == 0
    assert len(seen) == 1
    pgid, proc_existed = seen[0]
    assert pgid > 1 and pgid not in (os.getpgrp(), os.getpid())
    assert proc_existed is True  # proc.pid must still be an unreaped child when killpg fires (no PID reuse window)

    # _kill_group refuses already-reaped processes and dangerous pgids (0, 1, negative, harness pgrp/pid).
    calls: list[int] = []
    monkeypatch.setattr(os, "killpg", lambda g, _s: calls.append(g))

    class _DummyProc:
        def __init__(self, pid, returncode):
            self.pid = pid
            self.returncode = returncode
            self.waited = False

        def kill(self):
            pass

        def wait(self):
            self.waited = True
            self.returncode = 0

    arms._kill_group(_DummyProc(99999, returncode=0))  # already reaped
    for bad_pid in (0, 1, -1, os.getpgrp(), os.getpid()):
        arms._kill_group(_DummyProc(bad_pid, returncode=None))
    assert calls == []


def test_detached_setsid_grandchild_does_not_hang_run_bounded(tmp_path):
    import signal as _signal

    pidf = tmp_path / "setsid.pid"
    code = (
        f"import os, time, pathlib\n"
        f"pid = os.fork()\n"
        f"if pid == 0:\n"
        f"    os.setsid()\n"
        f"    part = pathlib.Path({str(pidf)!r} + '.part')\n"
        f"    part.write_text(str(os.getpid()))\n"
        f"    os.replace(part, {str(pidf)!r})\n"
        f"    time.sleep(60)\n"
        f"    os._exit(0)\n"
        f"p, end = pathlib.Path({str(pidf)!r}), time.monotonic() + 5\n"
        f"while not (p.exists() and p.read_text()) and time.monotonic() < end:\n"
        f"    time.sleep(0.01)\n"
        f"print('parent_ok')\n"
    )
    prog = _child_prog(
        f"r = arms.run_bounded([sys.executable, '-c', {code!r}], arms.Path({str(tmp_path / 's.time')!r}), timeout_s=10)\n"
        "print(json.dumps({'rc': r.rc, 'stdout': r.stdout}))")
    with _Owner(tmp_path / "owner", [sys.executable, "-c", prog]) as own:
        try:
            # 20s timeout (>= 20x the ~0.3s idle time, well below the grandchild's 60s sleep)
            assert own.wait_target(20.0) == 0, own.output("err")
            res = json.loads(own.output().strip().splitlines()[-1])
            assert res["rc"] == 0 and res["stdout"].strip() == "parent_ok"
            grandchild = int(pidf.read_text())
            # It outlived its parent and the arm's group kill, in its own session; the owner has adopted it.
            assert _pid_alive(grandchild)
            assert _proc_ids(grandchild)[1:] == (own.p.pid, grandchild, grandchild)
        finally:
            if pidf.exists():
                try:
                    os.kill(int(pidf.read_text()), _signal.SIGKILL)
                except (ProcessLookupError, ValueError):
                    pass
        _wait_zombie(grandchild)
        report = own.release()
    assert report["echild"] is True and report["reaped"][str(grandchild)] == -_signal.SIGKILL


def test_unbounded_output_arm_is_capped_in_ram_and_on_disk(tmp_path):
    from baselines import arms

    cap = 256 * 1024
    code = (
        "import sys\n"
        "sys.stdout.buffer.write(b'O' * (8 * 1024 * 1024))\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stderr.buffer.write(b'E\\n' * (2 * 1024 * 1024) + b'FINAL_ERR_TAIL\\n')\n"
        "sys.stderr.buffer.flush()\n"
        "sys.exit(3)\n"
    )
    res = arms.run_bounded([sys.executable, "-c", code], tmp_path / "b.time", timeout_s=30, max_output_bytes=cap)
    assert res.rc == 3
    assert res.stdout_truncated is True and res.stderr_truncated is True
    assert len(res.stdout.encode("utf-8")) <= cap
    assert len(res.stderr.encode("utf-8")) <= cap
    assert "FINAL_ERR_TAIL" in res.stderr

    # Also through run_arm against the default 4 MiB cap (printing 16 MiB).
    spam = tmp_path / "fake_spam"
    spam.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "sys.stdout.buffer.write(b'X' * (16 * 1024 * 1024))\n"
        "sys.stderr.buffer.write(b'Y\\n' * (4 * 1024 * 1024) + b'ARM_TAIL_ERR\\n')\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    spam.chmod(0o755)
    mesh = tmp_path / "in.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    out_root = tmp_path / "out_cap"
    ar = arms.run_arm("qem", mesh, 100, out_root, ("outputs", "i", "qem", "b100"), fymesher_bin=str(spam), timeout_s=30)
    assert ar["rc"] == 2 and ar["error"] == "ARM_TAIL_ERR"
    assert (out_root / "outputs/i/qem/b100/arm.stdout.txt").stat().st_size <= arms.MAX_OUTPUT_BYTES
    assert (out_root / "outputs/i/qem/b100/arm.stderr.txt").stat().st_size <= arms.MAX_OUTPUT_BYTES


@pytest.mark.parametrize("sig_name", ["SIGINT", "SIGTERM"])
def test_signal_during_score_removes_stale_csv_and_incomplete_run_is_refused(tmp_path, sig_name):
    import signal as _signal
    import time as _time

    fake, pidfile = _sigterm_ignoring_bin(tmp_path)
    mesh = tmp_path / "ref.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    run_dir = tmp_path / f"run_{sig_name}"
    (run_dir / "outputs/it/qem/b100").mkdir(parents=True)
    cand = run_dir / "outputs/it/qem/b100/candidate.obj"
    cand.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    (run_dir / "scores.csv").write_text("# schema: fymesher.bench_csv/1\nSTALE\n", encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(
        json.dumps({
            "schema": "fymesher.bench_run/1", "set": "s", "arms": ["qem"], "budgets": [100],
            "entries": [{"set": "s", "item": "it", "shape_id": "it", "labels": "x", "provenance": "input",
                         "truth": "input", "budget": 100, "arm": "qem", "module_version": "qem", "rc": 0,
                         "status": "ok", "reference": str(mesh), "design": None, "candidate": str(cand),
                         "work_rel": ["outputs", "it", "qem", "b100"]}],
        }),
        encoding="utf-8",
    )
    argv = [sys.executable, str(SCORE_PY), "--run-dir", str(run_dir), "--bin", str(fake), "--timeout", "120"]
    with _Owner(tmp_path / "owner", argv, new_session=True, preexec_fn=_sigint_default_in_child) as own:
        deadline = _time.monotonic() + 20
        while not pidfile.exists() and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert pidfile.exists(), "fake bench-score never started"
        _assert_sigint_state(own.target, caught=True)
        if sig_name == "SIGINT":
            os.killpg(own.target, _signal.SIGINT)
        else:
            os.kill(own.target, _signal.SIGTERM)
        rc = own.wait_target(20.0)
        err = own.output("err")
        assert rc == 130, err
        assert "interrupted" in err and "Traceback" not in err
        assert not (run_dir / "scores.csv").exists()
        assert not (run_dir / "scores.csv.partial").exists()
        _assert_arm_killed_then_release(own, int(pidfile.read_text()))

    # score.py --run-dir on an interrupted run.py directory (missing run_manifest.json) is refused with exit 2.
    inc = tmp_path / f"incomplete_{sig_name}"
    (inc / "outputs/it/qem/b100").mkdir(parents=True)
    r_inc = subprocess.run([sys.executable, str(SCORE_PY), "--run-dir", str(inc), "--bin", str(fake)],
                           capture_output=True, text=True)
    assert r_inc.returncode == 2 and "run_manifest.json" in r_inc.stderr
    assert not (inc / "scores.csv").exists()


def _score_run_dir_with_hanging_bin(tmp_path: Path, tag: str):
    fake, pidfile = _sigterm_ignoring_bin(tmp_path)
    mesh = tmp_path / "ref.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    run_dir = tmp_path / f"run_{tag}"
    (run_dir / "outputs/it/qem/b100").mkdir(parents=True)
    cand = run_dir / "outputs/it/qem/b100/candidate.obj"
    cand.write_text(mesh.read_text(), encoding="utf-8")
    (run_dir / "scores.csv").write_text("# schema: fymesher.bench_csv/1\nSTALE\n", encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "schema": "fymesher.bench_run/1", "set": "s", "arms": ["qem"], "budgets": [100],
        "entries": [{"set": "s", "item": "it", "shape_id": "it", "labels": "x", "provenance": "input",
                     "truth": "input", "budget": 100, "arm": "qem", "module_version": "qem", "rc": 0,
                     "status": "ok", "reference": str(mesh), "design": None, "candidate": str(cand),
                     "work_rel": ["outputs", "it", "qem", "b100"]}]}), encoding="utf-8")
    return fake, pidfile, run_dir


def test_sigterm_with_sigint_ignored_at_start_still_cleans_up_score(tmp_path):
    """T39 item 2: a shell that starts the harness as a background job leaves SIGINT ignored; SIGTERM must still clean up."""
    import signal as _signal
    import time as _time
    fake, pidfile, run_dir = _score_run_dir_with_hanging_bin(tmp_path, "sigign")
    argv = [sys.executable, str(SCORE_PY), "--run-dir", str(run_dir), "--bin", str(fake), "--timeout", "120"]
    with _Owner(tmp_path / "owner", argv, new_session=True, preexec_fn=_sigint_ignored_in_child) as own:
        deadline = _time.monotonic() + 20
        while not pidfile.exists() and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert pidfile.exists(), "fake bench-score never started"
        _assert_sigint_state(own.target, caught=False)
        os.kill(own.target, _signal.SIGTERM)
        rc = own.wait_target(20.0)
        err = own.output("err")
        assert rc == 130, err
        assert "interrupted" in err and "Traceback" not in err
        assert not (run_dir / "scores.csv").exists() and not (run_dir / "scores.csv.partial").exists()
        _assert_arm_killed_then_release(own, int(pidfile.read_text()))


def test_sigterm_with_sigint_ignored_at_start_still_cleans_up_run(synth_set, tmp_path):
    import signal as _signal
    import time as _time
    fake, pidfile = _sigterm_ignoring_bin(tmp_path)
    out = tmp_path / "run_sigign"
    out.mkdir()
    (out / "run_manifest.json").write_text('{"schema": "fymesher.bench_run/1", "entries": []}\n', encoding="utf-8")
    (out / "scores.csv").write_text("# schema: fymesher.bench_csv/1\nset\nold\n", encoding="utf-8")
    argv = [sys.executable, str(RUN_PY), "--manifest", str(synth_set / "manifest.json"), "--out", str(out),
            "--arms", "qem", "--budgets", "500", "--max-items", "1", "--timeout", "120", "--bin", str(fake)]
    with _Owner(tmp_path / "owner", argv, preexec_fn=_sigint_ignored_in_child) as own:
        deadline = _time.monotonic() + 30
        while not pidfile.exists() and _time.monotonic() < deadline:
            _time.sleep(0.1)
        assert pidfile.exists(), "fake arm never started"
        _assert_sigint_state(own.target, caught=False)
        os.kill(own.target, _signal.SIGTERM)
        rc = own.wait_target(30.0)
        err = own.output("err")
        assert rc == 130, err
        assert "interrupted" in err and "Traceback" not in err
        assert not (out / "run_manifest.json").exists() and not (out / "scores.csv").exists()
        _assert_arm_killed_then_release(own, int(pidfile.read_text()))


def test_atomic_partial_replace_for_csv_and_manifest(tmp_path, monkeypatch):
    out = tmp_path / "atomic_out"
    out.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    mesh = data / "m.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    man = data / "manifest.json"
    man.write_text(json.dumps({"set": "s", "items": [{"id": "m", "mesh": "m.obj"}]}), encoding="utf-8")
    fake = tmp_path / "fake_ok"
    fake.write_text(
        f"#!{sys.executable}\nimport pathlib, sys\n"
        "if '--version' in sys.argv: print('fake 0.1'); sys.exit(0)\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "pathlib.Path(out).write_bytes(b'glb')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    replaces: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        src_p, dst_p = Path(src), Path(dst)
        replaces.append((src_p.name, dst_p.name))
        assert src_p != dst_p and src_p.name == dst_p.name + ".partial"
        assert src_p.is_file()
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    run_mod.run_benchmark(man, out, data_dir=data, arms=["qem"], budgets=[100], fymesher_bin=str(fake), do_score=False)
    score_mod.write_csv(out / "scores.csv", [{"set": "s", "item": "m", "budget": 100, "arm": "qem"}], out_root=out)
    assert ("run_manifest.json.partial", "run_manifest.json") in replaces
    assert ("scores.csv.partial", "scores.csv") in replaces
    assert not (out / "run_manifest.json.partial").exists()
    assert not (out / "scores.csv.partial").exists()


def test_failed_info_probe_marks_row_info_error_not_ok(tmp_path):
    mesh = tmp_path / "m.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    fake = tmp_path / "fake_bs_ok_info_fail"
    fake.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "if sys.argv[1] == 'bench-score':\n"
        "    print(json.dumps({'status': 'ok', 'truth': 'input', 'tris_out': 10, 'metrics': {'mean_vis': 0.01},"
        "                      'truth_to_candidate': {'mean_vis': 0.01}}))\n"
        "    sys.exit(0)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    out = tmp_path / "out_info_err"
    out.mkdir()
    row = score_mod.score_entry(
        {"set": "s", "item": "i", "truth": "input", "budget": 100, "arm": "qem", "rc": 0, "status": "ok",
         "reference": str(mesh), "candidate": str(mesh), "design": None, "work_rel": ("outputs", "i", "qem", "b100")},
        fymesher_bin=str(fake), out_root=out, samples=1000,
    )
    assert row["rc"] == 2 and row["status"] == "info_error" and row["boundary_edges"] is None


# ---- FYM-L2bt: native bench-score guard fields (no extra info call) + old-JSON fallback ----

def test_native_boundary_edges_skips_info_and_matches_fymesher_info(synth_set, tmp_path):
    """When bench-score JSON provides boundary_edges, score_entry does not invoke `fymesher info`
    and its boundary_edges equals a direct `fymesher info` call."""
    cli = _need_bin()
    manifest_doc = json.loads((synth_set / "manifest.json").read_text(encoding="utf-8"))
    # Pick one generated-like (often open) item if available, else the first item.
    it = next((x for x in manifest_doc["items"] if x.get("log")), manifest_doc["items"][0])
    mesh = synth_set / it["mesh"]

    # Wrapper binary that delegates bench-score to real CLI but aborts if `info` is ever invoked.
    wrapper = tmp_path / "fymesher_no_info"
    wrapper.write_text(
        f"#!/bin/bash\n"
        f'if [ "$1" = "info" ]; then echo "unexpected info call" >&2; exit 99; fi\n'
        f'exec "{cli}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    out_root = tmp_path / "native_only"
    out_root.mkdir()
    entry_meta: dict = {}
    row = score_mod.score_entry(
        {"set": "s", "item": it["id"], "truth": "input", "budget": 500, "arm": "qem", "rc": 0, "status": "ok",
         "reference": str(mesh), "candidate": str(mesh), "design": None,
         "work_rel": ("outputs", it["id"], "qem", "b500")},
        fymesher_bin=str(wrapper), out_root=out_root, samples=5000, meta_out=entry_meta,
    )
    info = json.loads(subprocess.run([cli, "info", str(mesh)], capture_output=True, text=True, check=True).stdout)
    assert row["rc"] == 0 and row["status"] == "ok"
    assert row["boundary_edges"] == info["topology"]["boundary_edges"]
    assert entry_meta["boundary_edges_source"] == "bench-score"
    assert not (out_root / "outputs" / it["id"] / "qem" / "b500" / "info.json").exists()
    for col in ("hidden_area_share", "sliver_area_share", "sliver_tri_share"):
        assert isinstance(row[col], (int, float)) and math.isfinite(row[col]) and 0.0 <= row[col] <= 1.0
    assert isinstance(row["area_out"], (int, float)) and math.isfinite(row["area_out"]) and row["area_out"] > 0.0


def test_old_bench_score_json_without_new_fields_uses_info_fallback_and_provenance_header(tmp_path):
    """An old bench-score binary omitting hidden_area_share / boundary_edges / sliver_* / area_out
    still yields a valid row via `fymesher info` fallback and records that in the CSV provenance header."""
    mesh = tmp_path / "m.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    old_bin = tmp_path / "fake_old_fymesher"
    old_bin.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "if sys.argv[1] == 'bench-score':\n"
        "    print(json.dumps({'schema': 'fymesher.bench_score/1', 'status': 'ok', 'truth': 'input', 'tris_out': 12,\n"
        "                      'metrics': {'mean_vis': 0.01, 'haus_vis': 0.02, 'sil_iou_min': 0.98,\n"
        "                                  'sil_contour_px_max': 1.0, 'normal_dev_vis_deg': 0.5,\n"
        "                                  'hidden_tri_share': 0.0, 'manifold': True, 'watertight': False,\n"
        "                                  'pinch_vertices': 0, 'components_out': 1},\n"
        "                      'truth_to_candidate': {'mean_vis': 0.01}}))\n"
        "    sys.exit(0)\n"
        "if sys.argv[1] == 'info':\n"
        "    print(json.dumps({'topology': {'boundary_edges': 17}}))\n"
        "    sys.exit(0)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    old_bin.chmod(0o755)

    run_dir = tmp_path / "old_run"
    (run_dir / "outputs/it/qem/b100").mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps({
            "schema": "fymesher.bench_run/1", "set": "legacy_set", "arms": ["qem"], "budgets": [100],
            "entries": [{"set": "legacy_set", "item": "it", "shape_id": "it", "labels": "x",
                         "provenance": "input", "truth": "input", "budget": 100, "arm": "qem",
                         "module_version": "qem", "rc": 0, "status": "ok", "reference": str(mesh),
                         "design": None, "candidate": str(mesh),
                         "work_rel": ["outputs", "it", "qem", "b100"]}],
        }),
        encoding="utf-8",
    )

    csv_path, scored_rows = score_mod.score_run_dir(run_dir, fymesher_bin=str(old_bin), samples=1000)
    assert len(scored_rows) == 1
    assert scored_rows[0]["rc"] == 0 and scored_rows[0]["status"] == "ok"
    assert scored_rows[0]["boundary_edges"] == 17
    assert (run_dir / "outputs/it/qem/b100/info.json").is_file()

    meta, csv_rows = score_mod.read_csv(csv_path)
    meta_map = dict(meta)
    assert meta_map["boundary_edges_source"] == "fymesher-info-fallback"
    assert len(csv_rows) == 1
    r = csv_rows[0]
    assert r["rc"] == "0" and r["status"] == "ok" and r["boundary_edges"] == "17"
    assert r["hidden_area_share"] == ""
    assert r["sliver_area_share"] == ""
    assert r["sliver_tri_share"] == ""
    assert r["area_out"] == ""
    assert r["back_facing_vis_share"] == ""
    assert r["area_ratio"] == ""
    assert r["component_coverage"] == ""


# ---- REV-FYM-L2bt: inherited SIGCHLD=SIG_IGN, malformed native boundary_edges, mixed provenance, Python gate ----

def test_inherited_sigchld_ignore_keeps_exit_status_and_never_signals_an_unpinned_pid(tmp_path, monkeypatch):
    """A harness started with SIGCHLD = SIG_IGN (inherited across exec) must still report the arm's real exit status
    and must never killpg a pid the kernel already reaped (that number may belong to a foreign process group)."""
    import signal as _signal
    from baselines import arms

    seen: list[tuple[int, bool]] = []
    real_killpg = os.killpg

    def spy_killpg(pgid: int, sig: int) -> None:
        seen.append((pgid, Path(f"/proc/{pgid}").exists()))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", spy_killpg)
    prev = _signal.signal(_signal.SIGCHLD, _signal.SIG_IGN)
    try:
        r_exit = arms.run_bounded([sys.executable, "-c", "import sys; sys.exit(3)"], tmp_path / "e.time", timeout_s=30)
        r_abort = arms.run_bounded([sys.executable, "-c", "import os; os.abort()"], tmp_path / "a.time", timeout_s=30)
    finally:
        _signal.signal(_signal.SIGCHLD, prev)
    assert r_exit.rc == 3 and arms.classify_rc(r_exit.rc) == "arm_error"
    assert r_abort.rc == 134 and arms.classify_rc(r_abort.rc) != "ok"
    assert len(seen) == 2 and all(existed for _, existed in seen), seen

    # _kill_group on a live pid that is NOT our child (a reparented grandchild) must not signal its group.
    calls: list[int] = []
    monkeypatch.setattr(os, "killpg", lambda g, _s: calls.append(g))
    with _Owner(tmp_path / "owner", ["sh", "-c", _ORPHAN_SLEEP]) as own:
        assert own.wait_target(20.0) == 0, own.output("err")
        foreign = int(own.output().strip())
        try:
            class _NotOurChild:
                pid = foreign
                returncode = None

                def kill(self):
                    pass

                def wait(self):
                    self.returncode = -9

            assert _pid_alive(foreign) and _proc_ids(foreign)[1] == own.p.pid  # orphaned: its parent sh has exited
            arms._kill_group(_NotOurChild())
            assert calls == []
            assert _pid_alive(foreign)
        finally:
            try:
                os.kill(foreign, _signal.SIGKILL)
            except ProcessLookupError:
                pass
        _wait_zombie(foreign)
        report = own.release()
    assert report["echild"] is True and report["reaped"][str(foreign)] == -_signal.SIGKILL


def _fake_bench_bin(tmp_path: Path, name: str, body: str) -> Path:
    fake = tmp_path / name
    fake.write_text(f"#!{sys.executable}\nimport json, sys\n" + body, encoding="utf-8")
    fake.chmod(0o755)
    return fake


_FAKE_METRICS = ("{'mean_vis': 0.01, 'haus_vis': 0.02, 'sil_iou_min': 0.98, 'sil_contour_px_max': 1.0, "
                 "'normal_dev_vis_deg': 0.5, 'hidden_tri_share': 0.0, 'hidden_area_share': 0.0, "
                 "'sliver_area_share': 0.0, 'sliver_tri_share': 0.0, 'area_out': 1.0, 'manifold': True, "
                 "'watertight': False, 'pinch_vertices': 0, 'components_out': 1}")


@pytest.mark.parametrize("bad", [-1, -7, 2.5, True, "x", [3]])
def test_malformed_native_boundary_edges_is_score_bad_json_without_info(tmp_path, bad):
    mesh = tmp_path / "m.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    marker = tmp_path / "info_called"
    fake = _fake_bench_bin(tmp_path, "fake_fymesher", (
        f"if sys.argv[1] == 'bench-score':\n"
        f"    m = {_FAKE_METRICS}\n"
        f"    m['boundary_edges'] = {bad!r}\n"
        "    print(json.dumps({'status': 'ok', 'truth': 'input', 'tris_out': 1, 'metrics': m,\n"
        "                      'truth_to_candidate': {'mean_vis': 0.01}}))\n"
        "    sys.exit(0)\n"
        f"open({str(marker)!r}, 'w').write('x')\n"
        "print(json.dumps({'topology': {'boundary_edges': 3}}))\n"
    ))
    out_root = tmp_path / "o"
    out_root.mkdir()
    meta: dict = {}
    row = score_mod.score_entry(
        {"set": "s", "item": "it", "truth": "input", "budget": 1, "arm": "qem", "rc": 0, "status": "ok",
         "reference": str(mesh), "candidate": str(mesh), "design": None, "work_rel": ("outputs", "it", "qem", "b1")},
        fymesher_bin=str(fake), out_root=out_root, samples=1000, meta_out=meta,
    )
    assert row["rc"] == 2 and row["status"] == "score_bad_json" and row["boundary_edges"] is None, row
    assert not marker.exists() and not (out_root / "outputs/it/qem/b1/info.json").exists()
    assert meta["boundary_edges_source"] == "bench-score"


def test_mixed_boundary_edges_sources_are_named_in_the_csv_header(tmp_path):
    new_mesh, old_mesh = tmp_path / "new.obj", tmp_path / "old.obj"
    for m in (new_mesh, old_mesh):
        m.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    fake = _fake_bench_bin(tmp_path, "fake_mixed", (
        "if sys.argv[1] == 'bench-score':\n"
        f"    m = {_FAKE_METRICS}\n"
        "    if sys.argv[3].endswith('new.obj'):\n"
        "        m['boundary_edges'] = 4\n"
        "    print(json.dumps({'status': 'ok', 'truth': 'input', 'tris_out': 1, 'metrics': m,\n"
        "                      'truth_to_candidate': {'mean_vis': 0.01}}))\n"
        "    sys.exit(0)\n"
        "print(json.dumps({'topology': {'boundary_edges': 9}}))\n"
    ))
    run_dir = tmp_path / "mixed_run"
    entries = []
    for name, mesh in (("new", new_mesh), ("old", old_mesh)):
        (run_dir / "outputs" / name / "qem" / "b1").mkdir(parents=True)
        entries.append({"set": "s", "item": name, "shape_id": name, "labels": "x", "provenance": "input",
                        "truth": "input", "budget": 1, "arm": "qem", "module_version": "qem", "rc": 0,
                        "status": "ok", "reference": str(mesh), "design": None, "candidate": str(mesh),
                        "work_rel": ["outputs", name, "qem", "b1"]})
    (run_dir / "run_manifest.json").write_text(json.dumps(
        {"schema": "fymesher.bench_run/1", "set": "s", "arms": ["qem"], "budgets": [1], "entries": entries}),
        encoding="utf-8")
    csv_path, rows = score_mod.score_run_dir(run_dir, fymesher_bin=str(fake), samples=1000)
    assert [(r["item"], r["status"], r["boundary_edges"]) for r in rows] == [("new", "ok", 4), ("old", "ok", 9)]
    meta, _ = score_mod.read_csv(csv_path)
    assert dict(meta)["boundary_edges_source"] == "bench-score+fymesher-info-fallback"


def test_too_old_python_is_one_line_exit_2_before_any_write(tmp_path, monkeypatch, capsys):
    from baselines import arms

    assert arms.python_version_error("run") is None  # the suite's own interpreter is new enough
    assert arms.python_version_error("run", (3, 11, 0)) is None
    too_old = arms.python_version_error("run", (3, 10, 19))
    assert too_old is not None and too_old.startswith("run: needs Python >= 3.11") and "3.10.19" in too_old
    monkeypatch.setattr(arms, "MIN_PYTHON", (99, 0))
    out = tmp_path / "never"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"set": "s", "items": []}), encoding="utf-8")
    assert run_mod.main(["--manifest", str(manifest), "--out", str(out)]) == 2
    assert score_mod.main(["--run-dir", str(tmp_path / "run")]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 2
    assert err[0].startswith("run: needs Python >= 99.0") and err[1].startswith("score: needs Python >= 99.0")
    assert not out.exists() and not (tmp_path / "run").exists()
