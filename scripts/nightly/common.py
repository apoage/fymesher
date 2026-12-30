"""Bounded subprocesses and small text helpers for the nightly. Stdlib only."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from pathlib import Path


def kill_session(sid: int) -> None:
    """Kill every process of a session (`timeout` and `setsid` children leave the process group, not all the session)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        hit = False
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                if int(stat.read_text().rsplit(")", 1)[1].split()[3]) == sid:
                    os.kill(int(stat.parent.name), sig)
                    hit = True
            except (OSError, ValueError, IndexError):
                pass
        if not hit:
            return
        time.sleep(1)


def run(cmd, log: Path, timeout: float, *, cwd, env, lease: str | None = None, lease_wait: int = 3600) -> tuple[int, float]:
    """Run cmd, all output into `log` (appended), stdin closed, own session. Returns (exit code, seconds).

    With a lease the `timeout` sits INSIDE it, so waiting for the slot does not eat the command's time.
    124 / 137 = timed out; 75 = no lease."""
    full = ["timeout", "-k", "10", str(max(1, int(timeout))), *map(str, cmd)]
    outer = timeout + 60
    if lease:
        full = ["orch-res", "run", lease, "-w", str(int(lease_wait)), "--", *full]
        outer += lease_wait
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with log.open("ab") as fo:
        fo.write(("$ " + " ".join(map(str, cmd)) + "\n").encode())
        fo.flush()
        p = subprocess.Popen(full, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=outer)
        except subprocess.TimeoutExpired:
            rc = 137
        finally:
            kill_session(p.pid)  # also what a finished command left behind
            p.wait()
    return rc, time.monotonic() - t0


FAIL_LINE = re.compile(r"panicked at|^error(\[|:)|^E  |^FAILED |^ERROR |\bFAIL\b|Traceback|^fymesher: |^Diff in|assert", re.M)


def first_failing_line(text: str) -> str:
    """The first line that says what went wrong; else the last non-empty line."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() and not ln.startswith("$ ")]
    for i, ln in enumerate(lines):
        if FAIL_LINE.search(ln):
            if "panicked at" in ln and i + 1 < len(lines):  # libtest puts the message on the next line
                ln = f"{ln} {lines[i + 1]}"
            return ln.strip()[:240]
    return (lines[-1].strip() if lines else "(no output)")[:240]


def pytest_counts(text: str) -> dict:
    """Counts of the LAST pytest summary line: {'passed': n, 'failed': n, 'skipped': n, 'error': n, 'deselected': n}."""
    out: dict = {}
    for ln in text.splitlines():
        if re.search(r"(\d+ (passed|failed|skipped|errors?|deselected)|no tests ran).* in [\d.]+s", ln):
            out = {k.rstrip("s") if k.startswith("error") else k: int(n)
                   for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|deselected)", ln)}
    return out
