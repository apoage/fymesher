#!/usr/bin/env python3
"""The nightly's own checks must be able to go red. usage: python3 scripts/nightly/selftest.py   (stdlib, seconds)"""
import argparse
import errno
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lease_held"))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from scripts._test_process import killed  # noqa: E402
import common  # noqa: E402
import determinism  # noqa: E402
import hostile  # noqa: E402
import nightly  # noqa: E402

FAKE_RES = """#!/bin/sh
# the machine's lease, faked: FAKE_WAIT s of a busy slot, then the command
[ "$2" = other ] && { echo real-orch-res; exit 0; }
shift 2; W=3600; [ "$1" = -w ] && { W=$2; shift 2; }; [ "$1" = -- ] && shift
if [ "${FAKE_WAIT:-0}" -gt "$W" ]; then sleep "$W"; echo "res: timed out waiting for blender" >&2; exit 75; fi
sleep "${FAKE_WAIT:-0}"
exec "$@"
"""


def fake_res_env(d: Path, wait: int) -> dict:
    (d / "res").mkdir(exist_ok=True)
    (d / "res/orch-res").write_text(FAKE_RES)
    (d / "res/orch-res").chmod(0o755)
    return dict(os.environ, PATH=f"{d / 'res'}{os.pathsep}{os.environ['PATH']}", FAKE_WAIT=str(wait))


def gone_or_zombie(pid: int) -> bool:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):  # ENOENT at the open, ESRCH at the read: gone
        return True
    return text.rsplit(")", 1)[1].split()[0] == "Z" or killed(pid)


class Checks(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_hostile_judge(self):
        one = "fymesher: cannot read x\n"
        self.assertIsNone(hostile.judge("info", "c", 2, "", "warning: w\n" + one))
        for rc, err in ((0, ""), (1, one), (2, ""), (2, one + "more\n"), (101, "thread 'main' panicked at x\n"),
                        (-6, "memory allocation failed\n"), (None, "")):
            self.assertIsNotNone(hostile.judge("info", "c", rc, "", err), (rc, err))
        self.assertIsNone(hostile.judge("bench-score/candidate", "c", 0, '{"status": "nan"}', ""))
        self.assertIsNotNone(hostile.judge("bench-score/candidate", "c", 0, '{"status": "ok"}', ""))
        self.assertIsNotNone(hostile.judge("bench-score/reference", "c", 0, '{"status": "nan"}', ""))

    def test_hostile_matrix_is_red_on_a_binary_that_accepts_everything_and_has_a_new_command(self):
        fake = self.d / "fake"
        fake.write_text("#!/bin/sh\n[ \"$1\" = --help ] && printf 'Commands:\\n  info  x\\n  newcmd  y\\nOptions:\\n'\nexit 0\n")
        fake.chmod(0o755)
        self.assertEqual(hostile.main([str(fake), str(self.d / "w")]), 1)

    def test_determinism_compare(self):
        a, b = self.d / "a", self.d / "b"
        a.mkdir(), b.mkdir()
        for p, sec, mesh in ((a, 1, b"v 0"), (b, 2, b"v 0")):
            (p / "r.json").write_text('{"seconds": %d, "faces": 4}' % sec)
            (p / "m.obj").write_bytes(mesh)
        self.assertIsNone(determinism.compare(a, b))
        (b / "m.obj").write_bytes(b"v 1")
        self.assertIn("m.obj", determinism.compare(a, b))
        (b / "m.obj").unlink()
        self.assertIn("different files", determinism.compare(a, b))

    def test_known_defects_are_found_by_reason(self):
        t = self.d / "crates/pkg/tests"
        t.mkdir(parents=True)
        (t / "t.rs").write_text('#[test]\n#[ignore = "FYM-STR7 defect: d"]\nfn bad() {}\n#[ignore = "measurement"]\nfn m() {}\n')
        self.assertEqual(nightly.discover_known(self.d), [("bad", "pkg", ["--test", "t"], "FYM-STR7 defect: d")])

    def test_summary_verdict(self):
        R = nightly.Row
        green = [R("a", "PASS"), R("b", "FAIL", required=False), R("c", "SKIP", environmental=True),
                 R("known/x", "KNOWN-DEFECT", required=False, detail="boom")]
        self.assertFalse(any(r.red() for r in green))
        self.assertIn("NIGHTLY PASS abc: known defects 1 (0 now passing)", nightly.render(green, "abc", True, 1, []))
        for row in (R("d", "FAIL"), R("d", "SKIP", detail="total cap reached")):
            self.assertIn("NIGHTLY FAIL", nightly.render([*green, row], "abc", True, 1, []))

    def test_pytest_counts_and_zero_tests_is_not_a_pass(self):
        self.assertEqual(common.pytest_counts("= 3 passed, 1 skipped, 2 deselected in 1.0s ="),
                         {"passed": 3, "skipped": 1, "deselected": 2})
        for text in ("5 deselected in 0.1s", "no tests ran in 0.1s", "", "1 failed, 2 passed in 1.0s",
                     "2 passed, 1 skipped in 1.0s"):
            self.assertIsNotNone(nightly.Nightly.pytest_check(text)[0], text)
        self.assertIsNone(nightly.Nightly.pytest_check("2 passed, 1 warning in 1.0s (0:00:01)")[0])

    def test_gone_or_zombie_when_the_stat_read_goes_wrong(self):
        for exc in (FileNotFoundError(errno.ENOENT, "gone"), OSError(errno.ESRCH, "gone during the read")):
            with mock.patch.object(Path, "read_text", side_effect=exc):
                self.assertTrue(gone_or_zombie(os.getpid()), exc)
        with mock.patch.object(Path, "read_text", side_effect=PermissionError(errno.EACCES, "denied")):
            self.assertRaises(PermissionError, gone_or_zombie, os.getpid())
        with mock.patch.object(Path, "read_text", return_value="no closing paren"):
            self.assertRaises(IndexError, gone_or_zombie, os.getpid())

    def test_pending_kill_counts_but_term_does_not(self):
        for mask, killed in (("4000", False), ("0100", True)):
            with mock.patch.object(Path, "read_text", side_effect=["1 (sleep) R", f"State: R\nSigPnd: 0\nShdPnd: {mask}\n"]):
                self.assertEqual(gone_or_zombie(os.getpid()), killed)

    def test_a_hung_command_is_cut_and_leaves_nothing_behind(self):
        pidfile = self.d / "pid"
        rc, sec = common.run(["bash", "-c", f"setsid -f sleep 0.1; sleep 60 & echo $! > {pidfile}; wait"],
                             self.d / "log", 2, cwd=self.d, env=dict(os.environ))
        self.assertIn(rc, (124, 137))
        self.assertLess(sec, 30)
        pid = int(pidfile.read_text())
        self.assertTrue(gone_or_zombie(pid))

    def test_the_wait_for_a_slot_is_not_the_commands_time(self):
        import leased
        p = leased.run_leased(["sh", "-c", "echo done"], 2, fake_res_env(self.d, 4), wait_s=30)
        self.assertEqual((p.returncode, p.stdout), (0, "done\n"), p.stderr)

    def test_a_hang_after_the_wait_is_still_cut_at_the_work_limit(self):
        import leased
        t0 = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired) as e:
            leased.run_leased(["sleep", "30"], 2, fake_res_env(self.d, 3), wait_s=30)
        self.assertEqual(e.exception.timeout, 2)
        self.assertLess(time.monotonic() - t0, 20)

    def test_no_slot_says_so(self):
        import leased
        with self.assertRaisesRegex(leased.NoSlot, "NOT RUN: no blender slot in 1 s"):
            leased.run_leased(["true"], 30, fake_res_env(self.d, 9), wait_s=1)

    def test_held_lease_passes_blender_through_and_nothing_else(self):
        env = fake_res_env(self.d, 9)
        env["PATH"] = f"{Path(__file__).resolve().parents[1] / 'lease_held'}{os.pathsep}{env['PATH']}"
        for args, out in ((["blender", "--"], "in"), (["blender", "-w", "5", "--"], "in"), (["other", "--"], "real-orch-res")):
            p = subprocess.run(["orch-res", "run", *args, "echo", "in"], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(p.stdout.strip(), out, p.stderr)

    def fake_nightly(self, wait: int) -> "nightly.Nightly":
        n = nightly.Nightly(argparse.Namespace(repo=self.d, root=self.d / "runs", summary_root=self.d / "sum", only=None,
                                               cap=3600))
        n.logs.mkdir(parents=True)
        n.env, n.clone = fake_res_env(self.d, wait), self.d
        return n

    def test_a_step_without_a_slot_is_not_run_and_the_nightly_does_not_pass(self):
        n = self.fake_nightly(9999)
        with mock.patch.object(n, "left", return_value=61.0), mock.patch.object(common, "kill_session"), \
                mock.patch("nightly.run", lambda cmd, log, timeout, **kw: common.run(cmd, log, timeout, **{**kw, "lease_wait": 1})):
            self.assertFalse(n.proof("G12/x", ["true"], 30, lease="blender"))
        row = n.rows[-1]
        self.assertEqual((row.status, row.red()), ("NOT RUN", True))
        self.assertIn("no blender slot", row.line())
        head = nightly.render([nightly.Row("a", "PASS"), row], "abc", True, 1, []).splitlines()[0]
        self.assertTrue(head.startswith("NIGHTLY INCOMPLETE abc:"), head)
        self.assertIn("not run 1", head)
        both = nightly.render([row, nightly.Row("b", "FAIL")], "abc", True, 1, []).splitlines()[0]
        self.assertTrue(both.startswith("NIGHTLY FAIL abc:"), both)

    def test_exit_75_of_the_command_itself_is_a_failure(self):
        n = self.fake_nightly(0)
        n.proof("G12/x", ["sh", "-c", "exit 75"], 30, lease="blender")
        self.assertEqual(n.rows[-1].status, "FAIL")

    def test_mutants_without_a_slot_are_not_run_but_a_survivor_is_a_failure(self):
        tail = "mutants: 1 KILLED, 0 SURVIVES\n"
        none = "m1\tERROR\tbaseline: no cargo lease (orch-res exit 75)\n"
        self.assertTrue(nightly.mutants_check(none + tail)[0].startswith("NOT RUN"))
        self.assertFalse(nightly.mutants_check(none + "m2\tSURVIVES\tx\n" + tail)[0].startswith("NOT RUN"))
        self.assertIsNone(nightly.mutants_check(tail)[0])

    def test_blender_tests_that_lease_for_themselves_wait_outside_the_group_limit(self):
        n = self.fake_nightly(0)
        n.a.scene_variant, n.a.only = str(self.d / "none"), "groups/blender"
        for f in ("scripts/bake/test_a.py",):
            (self.d / f).parent.mkdir(parents=True)
            (self.d / f).write_text("mark.blender\n")
        subprocess.run("git init -q . && git add scripts", shell=True, cwd=self.d, check=True)
        n.env["PATH"] = f"{self.d / 'res'}{os.pathsep}{n.env['PATH']}"
        (self.d / "res/blender").write_text("#!/bin/sh\n")
        (self.d / "res/blender").chmod(0o755)
        n.real_home, n.xdist, seen = self.d, [], {}
        with mock.patch.object(n, "proof", lambda pid, cmd, timeout, **kw: seen.update({pid: (cmd, kw)})):
            n.markers()
        cmd, kw = seen["groups/blender-self-leased"]
        self.assertEqual(kw["lease"], "blender")
        self.assertTrue(cmd[0] == "env" and cmd[1].startswith(f"PATH={nightly.HELD}{os.pathsep}"), cmd[:2])

    def test_a_cut_mutant_run_still_names_the_mutants_that_are_not_killed(self):
        n = nightly.Nightly(argparse.Namespace(repo=self.d, root=self.d / "runs", summary_root=self.d / "sum", only=None,
                                               cap=3600))
        n.logs.mkdir(parents=True)
        n.env, n.clone = dict(os.environ), self.d
        log = "M17\tERROR\t0s\t`search` matches 0 times\nM01\tKILLED\t1s\tt\nM20\tERROR\t0s\tx\n"
        (self.d / "log").write_text(log)
        self.assertFalse(n.proof("G9/mutants", ["sh", "-c", f"cat '{self.d / 'log'}'; sleep 30"], 1, check=nightly.mutants_check))
        line = n.rows[-1].line()
        for word in ("FAIL G9/mutants", "timeout after", "2 not killed: M17, M20"):
            self.assertIn(word, line)
    def test_no_advisory_step_runs_before_a_required_one(self):
        """A run cut at the total cap must lose advisory rows only. The real steps(), with every command faked."""
        files = {"crates/pkg/tests/t.rs": '#[ignore = "BUG: d"]\nfn bad() {}\n#[ignore = "needs the bench cache"]\nfn cached() {}\n'
                                          "// fymesher-bench\n",
                 "scripts/bake/test_a.py": "mark.blender\n", "scripts/x/test_b.py": "mark.blender\n",
                 "target/release/fymesher": "", "bin/blender": "#!/bin/sh\n"}
        for name, text in files.items():
            (self.d / name).parent.mkdir(parents=True, exist_ok=True)
            (self.d / name).write_text(text)
        (self.d / "bin/blender").chmod(0o755)
        (self.d / ".cache/fymesher-bench").mkdir(parents=True)
        subprocess.run("git init -q . && git add crates scripts", shell=True, cwd=self.d, check=True)
        n = self.fake_nightly(0)
        n.a.scene_variant, n.a.blender, n.real_home = str(self.d / "none"), str(self.d / "bin/blender"), self.d
        n.env["PATH"] = f"{self.d / 'bin'}{os.pathsep}{n.env['PATH']}"
        n.bin.parent.mkdir(parents=True)
        with mock.patch.object(n, "clone_it", return_value=True), mock.patch("builtins.print"), \
                mock.patch.object(n, "cmd", return_value=(0, 0.0, "test result: ok. 1 passed")):
            n.steps()
        ids = [r.pid for r in n.rows]
        for pid in ("G9/mutants", "G8/cargo-fmt", "advisory/bench-cache", "advisory/bench-cache-ignored", "known/bad"):
            self.assertIn(pid, ids)
        # known/ rows keep their early place: the step also reports a required FAIL when a test does not run
        rows = [r for r in n.rows if not r.pid.startswith("known/")]
        first = next(i for i, r in enumerate(rows) if not r.required)
        self.assertEqual([r.pid for r in rows[first:] if r.required], [], ids)

    def test_mutants_skipped_at_the_cap_say_so_and_stay_red(self):
        n = self.fake_nightly(0)
        with mock.patch.object(n, "left", return_value=59.0):
            n.mutants()
        row = n.rows[-1]
        self.assertEqual((row.pid, row.status, row.red()), ("G9/mutants", "SKIP", True))
        self.assertIn("total cap reached: less than 60 s left", row.line())


if __name__ == "__main__":
    unittest.main()
