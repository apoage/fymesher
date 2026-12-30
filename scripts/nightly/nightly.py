#!/usr/bin/env python3
"""FYM-STR9: the nightly runner. Start it through scripts/nightly/nightly.sh (heavy lease + clean environment).

Clones the commit under test into its own run directory and runs every proof there, each with its own timeout, all of
them under one total cap. Writes the nightly summary directory (<UTC>/SUMMARY.md) (rewritten after every proof, so a killed run still
leaves what it had). Stdlib only."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import first_failing_line, pytest_counts, run  # noqa: E402

TOTAL_CAP = 3 * 3600
DEFAULT_ROOT = Path.home() / ".cache/orch-tmp/fymesher-nightly"
PASS, FAIL, SKIP, KNOWN = "PASS", "FAIL", "SKIP", "KNOWN-DEFECT"
NOT_RUN = "NOT RUN"  # the step got no lease: neither a failure of the product nor a pass
HELD = HERE.parent / "lease_held"  # the `orch-res` for children of a step that already holds the blender slot


def no_slot(rc: int, text: str) -> bool:
    return rc == 75 and "res: timed out waiting for " in text


class Row:
    def __init__(self, pid, status, seconds=0.0, detail="", required=True, environmental=False):
        self.pid, self.status, self.seconds, self.detail = pid, status, seconds, detail
        self.required, self.environmental = required, environmental

    def red(self) -> bool:
        """Does this row fail the run?"""
        return self.required and (self.status in (FAIL, NOT_RUN) or (self.status == SKIP and not self.environmental))

    def line(self) -> str:
        kind = "" if self.required else " (advisory)"
        return f"- {self.status} {self.pid}{kind} [{self.seconds:.0f} s]" + (f": {self.detail}" if self.detail else "")


def render(rows: list[Row], head: str, done: bool, total: float, notes: list[str]) -> str:
    known = [r for r in rows if r.pid.startswith("known/")]
    healed = sum(r.status == KNOWN and r.detail.startswith("NOW PASSES") for r in known)
    red = [r for r in rows if r.red() and r.status != NOT_RUN]
    unrun = [r for r in rows if r.red() and r.status == NOT_RUN]
    verdict = ("FAIL" if red else "INCOMPLETE" if unrun else "PASS") if done else "RUNNING"
    first = (f"NIGHTLY {verdict} {head}: known defects {sum(r.status == KNOWN for r in known) - healed}"
             f" ({healed} now passing), required proofs red {len(red)}"
             + (f", not run {len(unrun)}" if unrun else "") + f", {total:.0f} s")
    return "\n".join([first, "", *(r.line() for r in rows), "", *notes]) + "\n"


def discover_known(tree: Path) -> list[tuple[str, str, list[str], str]]:
    """(test name, package, cargo target args, reason) of every test ignored as a KNOWN DEFECT."""
    return discover_ignored(tree, r'(?:FYM-STR7|BUG:)[^"]*')


def discover_ignored(tree: Path, reason: str) -> list[tuple[str, str, list[str], str]]:
    """The same, for every `#[ignore = "..."]` whose text matches the regex `reason`."""
    found = []
    for path in sorted((tree / "crates").rglob("*.rs")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r'#\[ignore = "(' + reason + r')"\]\s*(?:#\[[^\]]*\]\s*)*fn (\w+)', text):
            rel = path.relative_to(tree / "crates").parts
            target = ["--test", path.stem] if rel[1] == "tests" else ["--lib"]
            found.append((m.group(2), rel[0], target, m.group(1)))
    return found


class Nightly:
    def __init__(self, a):
        self.a = a
        self.repo = Path(a.repo).resolve()
        self.stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.run_dir = Path(a.root).resolve() / self.stamp
        self.logs, self.clone, self.tmp = self.run_dir / "logs", self.run_dir / "clone", self.run_dir / "tmp"
        self.summary = Path(a.summary_root).resolve() / self.stamp / "SUMMARY.md"
        self.rows: list[Row] = []
        self.notes: list[str] = []
        self.start = time.monotonic()
        self.head = "?"
        self.bin = self.run_dir / "bin" / "fymesher"
        self.facts = self.run_dir / "facts.json"

    # ------------------------------------------------------------------------------------------ plumbing
    def prepare(self):
        for d in (self.logs, self.tmp, self.run_dir / "bin", self.run_dir / "home" / ".cache", self.run_dir / "empty-home"):
            d.mkdir(parents=True, exist_ok=True)
        inside = subprocess.run(["git", "-C", str(self.run_dir), "rev-parse", "--show-toplevel"], capture_output=True)
        if inside.returncode == 0 or Path("/tmp") in self.run_dir.parents:
            raise SystemExit(f"nightly: the run directory {self.run_dir} is inside a git checkout or /tmp")
        real = Path(os.environ["HOME"])
        cache = real / ".cache/fymesher-bench"
        if cache.is_dir():
            (self.run_dir / "home/.cache/fymesher-bench").symlink_to(cache)
        self.env = dict(
            os.environ,
            HOME=str(self.run_dir / "home"),
            TMPDIR=str(self.tmp),
            CARGO_HOME=str(real / ".cargo"),
            RUSTUP_HOME=str(real / ".rustup"),
            CARGO_NET_OFFLINE="true",
            CARGO_TERM_COLOR="never",
            CARGO_TARGET_DIR=str(self.clone / "target"),
            UV_OFFLINE="1",
            UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR", str(real / ".cache/uv")),
            UV_PYTHON_INSTALL_DIR=str(real / ".local/share/uv/python"),
            ORCH_RES_DIR=str(real / ".cache/orch-res"),  # the machine-wide leases, not a private set
        )
        self.real_home = real

    def write(self, done=False):
        self.summary.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.summary.with_suffix(".tmp")
        tmp.write_text(render(self.rows, self.head, done, time.monotonic() - self.start, self.notes))
        tmp.replace(self.summary)

    def add(self, row: Row):
        self.rows.append(row)
        print(row.line(), flush=True)
        self.write()

    def left(self) -> float:
        return self.a.cap - (time.monotonic() - self.start)

    def cmd(self, name, cmd, timeout, *, lease=None, env=None, cwd=None):
        """(exit code, seconds, log text of this command)."""
        log = self.logs / f"{name}.log"
        before = log.stat().st_size if log.exists() else 0
        merged = {k: v for k, v in {**self.env, **(env or {})}.items() if v is not None}  # None = unset
        rc, sec = run(cmd, log, min(timeout, self.left()), cwd=cwd or self.clone, env=merged,
                      lease=lease, lease_wait=max(1, int(min(3600, self.left()))))
        return rc, sec, log.read_bytes()[before:].decode(errors="replace")

    def wanted(self, pid) -> bool:
        return not self.a.only or any(pid.startswith(o) for o in self.a.only.split(","))

    def proof(self, pid, cmd, timeout, *, required=True, check=None, **kw) -> bool:
        """One command = one row. check(log text) -> (reason it failed | None, detail of a pass)."""
        if not self.wanted(pid):
            return False
        if self.left() < 60:
            self.add(Row(pid, SKIP, detail="total cap reached: less than 60 s left, not run", required=required))
            return False
        rc, sec, text = self.cmd(pid.replace("/", "_"), cmd, timeout, **kw)
        why, note = check(text) if check else (None, "")
        if rc in (124, 137):
            why = f"timeout after {sec:.0f} s" + (f"; {why}" if why else "")  # what it had found
        elif kw.get("lease") and no_slot(rc, text):
            why = f"{NOT_RUN}: no {kw['lease']} slot"
        elif rc != 0 and not why:
            why = f"exit {rc}: {first_failing_line(text)}"
        status = NOT_RUN if why and why.startswith(NOT_RUN) else FAIL if why else PASS
        self.add(Row(pid, status, sec, why or note, required))
        return not why

    def skip(self, pid, reason, required=True):
        if self.wanted(pid):
            self.add(Row(pid, SKIP, detail=reason, required=required, environmental=True))

    @staticmethod
    def pytest_check(text):
        c = pytest_counts(text)
        note = ", ".join(f"{n} {k}" for k, n in c.items())
        if c.get("skipped"):
            line = next((ln for ln in text.splitlines() if ln.startswith("SKIPPED")), note)
            return f"{c['skipped']} skipped: {line[:200]}", note
        if not c.get("passed"):
            return f"no test passed: {first_failing_line(text)}", note
        if c.get("failed") or c.get("error"):
            line = next((ln for ln in text.splitlines() if ln.startswith(("FAILED ", "ERROR "))), first_failing_line(text))
            return f"{note}: {line[:240]}", note
        return None, note

    def pytest(self, pid, args, timeout, *, python=None, env=None, required=True, lease=None, held=False):
        py = python or self.clone / ".venv/bin/python"
        # pytest gets the user's real HOME, as the gate does: the output-safety tests assume the home directory sits
        # under /home. Caches that honour XDG still land in the run directory.
        env = {"HOME": str(self.real_home), "XDG_CACHE_HOME": str(self.run_dir / "home/.cache"), **(env or {})}
        base = self.tmp / ("pt-" + pid.replace("/", "-"))
        full = ["setsid", "-w", py, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", f"--basetemp={base}", *args]
        if held:  # in the command, not in `env`: the outer `orch-res` must be the real one
            full = ["env", f"PATH={HELD}{os.pathsep}{self.env['PATH']}", *full]
        ok = self.proof(pid, full, timeout, env=env, required=required, lease=lease, check=self.pytest_check)
        shutil.rmtree(base, ignore_errors=True)
        return ok

    # ------------------------------------------------------------------------------------------ the proofs
    def clone_it(self) -> bool:
        sha = subprocess.run(["git", "-C", str(self.repo), "rev-parse", f"{self.a.rev}^{{commit}}"], check=True,
                             capture_output=True, text=True).stdout.strip()
        self.head = sha[:8]
        q = f"git clone -q --no-hardlinks '{self.repo}' '{self.clone}' && git -C '{self.clone}' checkout -q --detach {sha}"
        return self.proof_always("G1/clone", ["bash", "-c", q], 600, cwd=self.run_dir)

    def proof_always(self, pid, cmd, timeout, **kw) -> bool:
        only, self.a.only = self.a.only, None
        try:
            return self.proof(pid, cmd, timeout, **kw)
        finally:
            self.a.only = only

    def build(self) -> bool:
        def warnings(text):
            n = len(re.findall(r"^warning(\[\w+\])?: (?!`.*generated \d+ warning)", text, re.M))
            self.release_warnings = n
            return None, ""
        ok = self.proof_always("G1/release-build", ["cargo", "build", "--locked", "--release", "-p", "fymesher-cli"], 1800,
                               lease="cargo", check=warnings)
        if ok:
            shutil.copy2(self.clone / "target/release/fymesher", self.bin)
            self.env["FYMESHER_BIN"] = str(self.bin)
        return ok

    def python_package(self) -> bool:
        venv_py = str(self.clone / ".venv/bin/python")
        script = ("uv venv --python 3.12 --python-preference only-managed .venv && "
                  "uv pip install --python .venv/bin/python -r requirements-dev.txt && source .venv/bin/activate && "
                  "maturin develop --locked --release -m crates/fymesher-py/Cargo.toml && "
                  "python -c 'import fymesher'")
        ok = self.proof_always("G1/python-package", ["bash", "-c", "set -e; " + script], 1500, lease="cargo")
        self.xdist = []
        if ok:
            rc, _, _ = self.cmd("xdist", ["uv", "pip", "install", "--python", venv_py, "pytest-xdist"], 300)
            if rc == 0:
                self.xdist = ["-n", "4"]
                self.notes.append("note: pytest-xdist is not in requirements-dev.txt (the gate uses -n 4); installed from the uv cache.")
        return ok

    def known_defects(self):
        tests = discover_known(self.clone)
        if not tests:
            self.notes.append("note: no test is marked as a known defect (ignore reason FYM-STR7... / BUG:...).")
        for name, pkg, target, reason in tests:
            pid = f"known/{name}"
            if not self.wanted(pid):
                continue
            rc, sec, text = self.cmd("known_" + name, ["cargo", "test", "--locked", "-p", pkg, *target, "--", "--ignored",
                                                       *(["--exact"] if target[0] == "--test" else []), name,
                                                       "--nocapture"], 900, lease="cargo")
            if re.search(r"test result: ok\. [1-9]\d* passed", text):
                row = Row(pid, KNOWN, sec, f"NOW PASSES: its fix has landed, un-ignore it ({reason})", required=False)
            elif re.search(r"test result: FAILED\. 0 passed; [1-9]", text):
                line = re.search(r"panicked at [^\n]*\n?([^\n]*)", text)
                row = Row(pid, KNOWN, sec, f"{(line.group(1) or line.group(0)).strip()[:200] if line else 'failed'} ({reason})",
                          required=False)
            elif no_slot(rc, text):
                row = Row(pid, NOT_RUN, sec, "no cargo slot")
            else:  # did not run at all: that is the harness's failure, not the defect
                row = Row(pid, FAIL, sec, f"the test did not run (exit {rc}): {first_failing_line(text)}")
            self.add(row)

    def bench_cache_ignored(self):
        """The tests ignored because they need the external bench cache: run them where the cache is (advisory)."""
        tests = discover_ignored(self.clone, r'[^"]*bench cache[^"]*')
        if not tests or not self.wanted("advisory/bench-cache"):
            return
        if not (self.real_home / ".cache/fymesher-bench").is_dir():
            return self.skip("advisory/bench-cache-ignored", f"{len(tests)} tests; no ~/.cache/fymesher-bench", required=False)
        bad, sec, passed, unrun = [], 0.0, 0, 0
        for name, pkg, target, _ in tests:
            rc, s, text = self.cmd(f"ignored_{name}", ["cargo", "test", "--locked", "-p", pkg, *target, "--", "--ignored",
                                                      *(["--exact"] if target[0] == "--test" else []), name], 900, lease="cargo")
            sec += s
            if rc == 0 and re.search(r"test result: ok\. [1-9]\d* passed", text):
                passed += 1
            elif no_slot(rc, text):
                unrun += 1
            else:
                bad.append(f"{name}: {first_failing_line(text)[:120]}")
        self.add(Row("advisory/bench-cache-ignored", FAIL if bad else NOT_RUN if unrun else PASS, sec,
                     f"{passed} of {len(tests)} ignored bench-cache tests passed" + (f"; {'; '.join(bad)}" if bad else "")
                     + (f"; {unrun} got no cargo slot" if unrun else ""), required=False))

    def markers(self):
        tier2 = "structure_tier2 and not blender and not uvdeps and not scene and not rddeps and not factsreal"
        self.pytest("groups/structure_tier2", [*self.xdist, "-m", tier2], 2400)

        blender = shutil.which("blender", path=self.env["PATH"])
        if blender:
            env = {"BLENDER": blender}
            tops = subprocess.run(["git", "grep", "-l", "mark.blender", "--", "*test_*.py"], cwd=self.clone,
                                  capture_output=True, text=True).stdout.split()
            own = [t for t in tops if t.startswith(("scripts/bake/", "scripts/lod/"))]
            leased = [t for t in tops if t not in own and not t.endswith("conftest.py")]
            if leased:
                self.pytest("groups/blender-leased", ["-m", "blender", *leased], 1500, env=env, lease="blender")
            if own:  # these lease for themselves: hold the slot for the group, so no limit inside it counts a wait
                self.pytest("groups/blender-self-leased", ["-m", "blender", *own], 1500, env=env, lease="blender",
                            held=True)
        else:
            self.skip("groups/blender", "no `blender` on PATH")

        for marker, packages, paths in (("uvdeps", ["xatlas", "uvunwrap"], ["scripts/uv"]),
                                        ("rddeps", ["etcpak", "texture2ddecoder", "meshoptimizer", "zstandard"], ["scripts/rd"])):
            venv = self.run_dir / f"venv-{marker}"
            make = (f"set -e; uv venv -q --python 3.12 --python-preference only-managed '{venv}'; "
                    f"uv pip install -q --python '{venv}/bin/python' -r requirements-dev.txt {' '.join(packages)}")
            if not self.wanted(f"groups/{marker}"):
                continue
            rc, _, text = self.cmd(f"venv-{marker}", ["bash", "-c", make], 600)
            if rc == 0:
                self.pytest(f"groups/{marker}", ["-m", marker, *paths], 900, python=venv / "bin/python")
            elif "network was disabled" in text:
                self.skip(f"groups/{marker}", f"{' + '.join(packages)} are not all in the offline uv cache")
            else:
                self.add(Row(f"groups/{marker}", FAIL, 0, f"venv: {first_failing_line(text)}"))

        variant = Path(self.a.scene_variant)
        if (variant / "input.obj").is_file() and (variant / "gt.json").is_file():
            local = self.run_dir / "scene-variant"
            shutil.copytree(variant, local, dirs_exist_ok=True)
            self.pytest("groups/scene", ["-m", "scene", "scripts/structure/tests/test_scene_fs6.py"], 2700,
                        env={"FYM_OWNER_SCENE_VARIANT": str(local)})
        else:
            self.skip("groups/scene", f"no owner-scene variant at {variant} (it is not in the repository)")

        # without FYMESHER_FACTS: with it set, only the tests that collect for real are `factsreal`; without it all are.
        # The one test that needs the file runs in G1/python-suite (it is not `factsreal` when the variable is set).
        facts_test = "python/fymesher_py_tests/test_refresh_facts.py"
        by_file = f"{facts_test}::test_with_facts_file_cargo_free_tests_do_not_skip"
        self.pytest("groups/factsreal", ["-m", "factsreal", facts_test, "--deselect", by_file], 1500, lease="cargo",
                    env={"FYMESHER_FACTS": None})
        self.pytest("groups/m3d", [*self.xdist, "-m", "m3d and not scene and not blender"], 900)

    def determinism(self):
        self.proof("G5/core-1M-ignored-test",
                   ["cargo", "test", "--locked", "--release", "-p", "fymesher-core", "--test", "determinism", "--",
                    "--ignored", "--exact", "large_1m_is_deterministic"], 1500, lease="cargo",
                   check=lambda t: (None, "1.3 M tris, clean+features+decimate+remesh, 1 vs 4 threads")
                   if re.search(r"test result: ok\. 1 passed", t) else (first_failing_line(t), ""))
        mesh = self.run_dir / "ico8.ply"
        self.cmd("icosphere", [self.clone / ".venv/bin/python", HERE / "icosphere.py", mesh, "8"], 600)

        def per_command(text):
            bad = [ln for ln in text.splitlines() if ln.startswith("FAIL")]
            summary = next((ln for ln in text.splitlines() if ln.startswith("determinism:")), "")
            names = "; ".join(ln[5:120] for ln in bad)
            return (f"{len(bad)} command(s): {names}" if bad else None if summary else first_failing_line(text)), summary
        self.proof("G5/per-command-1M", [sys.executable, "-I", "-c", isolated("determinism.py"), self.bin,
                                          self.run_dir / "det", mesh], 3000, check=per_command)

    def blender_smoke(self):
        blender = self.a.blender
        if not Path(blender).is_file():
            return self.skip("G12/blender-smoke", f"no Blender at {blender}")

        def smoke(text):
            m = re.search(r"SMOKE RESULT (\w+) \(([^)]*)\)", text)
            fails = [ln for ln in text.splitlines() if re.match(r"SMOKE \S+: FAIL", ln)]
            if not m or m.group(1) != "PASS" or " 0 skip" not in m.group(2):
                return (fails or [first_failing_line(text)])[0][:200], ""
            return None, f"{m.group(2)}; covers install, classes, documented names, remesh == CLI, recipes, unregister; no window: panels are never drawn"
        self.proof("G12/blender-smoke", ["timeout", "-s", "KILL", "900", blender, "-b", "--factory-startup",
                                          "--python-exit-code", "1", "-P", "tests/blender/smoke_addon.py"], 960,
                   lease="blender", check=smoke)

    def docs(self):
        def lines(summary_prefix):
            def check(text):
                bad = [ln for ln in text.splitlines() if ln.startswith("FAIL ")]
                summary = next((ln for ln in text.splitlines() if ln.startswith(summary_prefix)), "")
                if bad:
                    return f"{len(bad)} problem(s): {bad[0][5:220]}", summary
                return (None if summary else first_failing_line(text)), summary
            return check
        py = self.clone / ".venv/bin/python"
        self.proof("G1/quickstart", [py, "-I", "-c", isolated("guides.py"), "quickstart", self.clone], 900,
                   check=lines("quickstart:"))
        self.proof("G13/everyday-guide", [py, "-I", "-c", isolated("guides.py"), "everyday", self.clone,
                                           self.run_dir / "everyday", self.bin], 2400, check=lines("everyday:"))
        self.proof("G13/docs-map", ["bash", "-c",
                                     f"set -e; '{py}' scripts/docs/build_map.py --cli-bin '{self.bin}' --html-out "
                                     f"'{self.run_dir}/map.html' --data-out '{self.run_dir}/map.json'; "
                                     f"'{py}' -m unittest scripts/docs/test_build_map.py; "
                                     f"'{py}' scripts/docs/build_status_index.py --check"], 900)

    def mutants(self):
        out = self.run_dir / "mutants"
        # already under the heavy lease (nightly.sh): the runner is NOT wrapped a second time; it takes `cargo` per mutant
        self.proof("G9/mutants", [sys.executable, "scripts/mutants/run.py", "--out", out, "--scratch", self.tmp],
                   7500, check=mutants_check)

    def advisory(self):
        def fmt(text):
            n = len(re.findall(r"^Diff in ", text, re.M))
            return (f"{n} rustfmt hunks (goal G8 is not done)" if n else None), "0 hunks"
        self.proof("G8/cargo-fmt", ["cargo", "fmt", "--all", "--check"], 300, required=False, check=fmt)
        n = getattr(self, "release_warnings", None)
        if n is not None:
            self.add(Row("G14/release-warnings", FAIL if n else PASS, 0, f"{n} warnings in the release build", required=False))
        files = subprocess.run(["git", "grep", "-l", "fymesher-bench", "--", "crates/*/tests/*.rs"], cwd=self.clone,
                               capture_output=True, text=True).stdout.split()
        if files and self.wanted("advisory/bench-cache"):
            empty, green, sec, unrun = str(self.run_dir / "empty-home"), [], 0.0, 0
            for f in files:
                pkg, target = Path(f).parts[1], Path(f).stem
                rc, s, text = self.cmd(f"bench-cache_{target}", ["cargo", "test", "--locked", "-p", pkg, "--test", target,
                                                               "--", "--nocapture", "--test-threads=1"], 900,
                                      lease="cargo", env={"HOME": empty})
                sec += s
                unrun += no_slot(rc, text)
                current = "?"
                for ln in text.splitlines():
                    m = re.match(r"test (\S+) \.\.\. ", ln)
                    current = m.group(1) if m else current
                    if "skipping" in ln and re.search(r"absent|unset|missing", ln):
                        green.append(f"{target}::{current}")
            self.add(Row("advisory/bench-cache", FAIL if green else NOT_RUN if unrun else PASS, sec,
                         (f"{len(green)} test(s) return green with nothing to check: {', '.join(green)}; " if green else "")
                         + (f"{unrun} file(s) got no cargo slot; " if unrun else "")
                         + f"files that read the bench cache: {', '.join(Path(f).stem for f in files)}", required=False))

    def steps(self):
        if not self.clone_it() or not self.build():
            return
        package = self.python_package()
        if package:
            facts = self.proof_always("G13/readme-facts", [self.clone / ".venv/bin/python", "scripts/docs/refresh_facts.py",
                                                           "--check", "--dump-facts", self.facts], 2400, lease="cargo")
            env = {"FYMESHER_FACTS": str(self.facts)} if self.facts.is_file() else {}
            if not facts and not env:
                self.notes.append("note: no facts file; the Python suite runs without FYMESHER_FACTS.")
            self.env.update(env)
            self.pytest("G1/python-suite", self.xdist, 3600)
        self.proof("G3/hostile-inputs", [sys.executable, "-I", HERE / "hostile.py", self.bin, self.run_dir / "hostile"], 900,
                   check=hostile_check)
        if package:
            self.docs()
        self.determinism()
        self.blender_smoke()
        self.known_defects()
        if package:
            self.markers()
        self.mutants()  # required, so before the advisory steps: a run cut at the total cap loses advisory rows only
        self.advisory()
        self.bench_cache_ignored()

    def main(self) -> int:
        self.prepare()

        def stop(signum, _frame):
            raise KeyboardInterrupt(signum)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
        print(f"nightly: run {self.run_dir}\nnightly: summary {self.summary}", flush=True)
        self.notes += [f"run directory: {self.run_dir} (logs/ kept; clone, targets and meshes removed unless --keep)",
                       f"repository: {self.repo}, rev {self.a.rev}; harness: {HERE}"]
        if self.a.only:
            self.notes.append(f"note: PARTIAL run (--only {self.a.only}); this is not the nightly's verdict.")
        interrupted = False
        try:
            self.steps()
        except KeyboardInterrupt:
            interrupted = True
            self.rows.append(Row("harness", FAIL, 0, "interrupted"))
        except Exception as e:  # noqa: BLE001 - the summary must say so, whatever broke
            self.rows.append(Row("harness", FAIL, 0, f"{type(e).__name__}: {e}"))
        finally:
            self.write(done=True)
            if not self.a.keep:
                for d in ("clone", "tmp", "det", "everyday", "hostile", "venv-uvdeps", "venv-rddeps", "scene-variant", "home"):
                    shutil.rmtree(self.run_dir / d, ignore_errors=True)
                (self.run_dir / "ico8.ply").unlink(missing_ok=True)
        print(self.summary.read_text(), flush=True)
        return 2 if interrupted else 1 if any(r.red() for r in self.rows) else 0


def mutants_check(text):
    """(reason | None, counts). The reason names every mutant not killed: a cut run has no closing line."""
    m = re.search(r"^mutants: (\d+ KILLED[^\n]*)", text, re.M)
    bad = [ln for ln in text.splitlines() if re.match(r"\S+\t(SURVIVES|KILLER-MISSING|ERROR|NOT-RUN)\t", ln)]
    if bad:
        unrun = all("no cargo lease" in ln for ln in bad)
        return (f"{NOT_RUN}: no cargo slot for " if unrun else "") + f"{len(bad)} not killed: {', '.join(ln.split()[0] for ln in bad)}; first: {bad[0][:200]}", ""
    return (None if m else first_failing_line(text)), m.group(1) if m else ""


def hostile_check(text):
    bad = [ln for ln in text.splitlines() if ln.startswith("FAIL ")]
    summary = next((ln for ln in text.splitlines() if ln.startswith("hostile:")), "")
    if bad:
        return f"{len(bad)} case(s): {bad[0][5:200]}", summary
    return (None if summary else first_failing_line(text)), summary


def isolated(script: str) -> str:
    """-c program that runs a helper beside this file under `python -I` with only this directory added to the path."""
    path = str(HERE / script)
    return f"import runpy,sys; sys.path.insert(0,{str(HERE)!r}); sys.argv[0]={path!r}; runpy.run_path({path!r}, run_name='__main__')"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nightly.sh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    repo = HERE.parent.parent
    ap.add_argument("--repo", default=repo, help="repository to clone (default: the one this script is in)")
    ap.add_argument("--rev", default="HEAD", help="commit under test (committed state only)")
    ap.add_argument("--root", default=DEFAULT_ROOT, help=f"parent of the run directories (default {DEFAULT_ROOT})")
    ap.add_argument("--summary-root", default=repo / "orch" / "nightly", help="where <UTC>/SUMMARY.md goes")
    ap.add_argument("--blender", default=shutil.which("blender") or str(Path.home() / ".local/bin/blender"))
    ap.add_argument("--scene-variant", default=str(HERE.parents[1] / "out/owner_scene_v01/v2"))
    ap.add_argument("--cap", type=int, default=TOTAL_CAP, help="total seconds, at most 3 h")
    ap.add_argument("--only", help="comma-separated row-id prefixes (debugging; the clone and builds always run)")
    ap.add_argument("--keep", action="store_true", help="keep the clone and its targets")
    a = ap.parse_args(argv)
    a.cap = min(a.cap, TOTAL_CAP)
    if not shutil.which("orch-res"):
        print("nightly: `orch-res` is not on PATH", file=sys.stderr)
        return 2
    return Nightly(a).main()


if __name__ == "__main__":
    sys.exit(main())
