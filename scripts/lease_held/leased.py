"""FYM-STR11: a test's time limit covers its work, not its wait for the machine's blender slot. Stdlib only."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

HELD = Path(__file__).resolve().parent  # holds the pass-through `orch-res`
WAIT_S = int(os.environ.get("FYM_TEST_BLENDER_WAIT", "1800"))


class NoSlot(Exception):
    """The command never started: the slot stayed busy."""


def run_leased(cmd, work_s: int, env: dict, wait_s: int = WAIT_S) -> subprocess.CompletedProcess:
    """Take the blender slot (at most `wait_s` s, else NoSlot), then run `cmd` for at most `work_s` s (else
    subprocess.TimeoutExpired). Leases that `cmd` asks for itself pass through. Without `orch-res` there is no wait."""
    cmd = [str(c) for c in cmd]
    path = env.get("PATH", os.defpath)
    orch = shutil.which("orch-res", path=path)
    if orch is None:
        return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=work_s, env=env)
    # SIGTERM first, so that bake.py / make_lods.py can end their Blender, which runs in its own process group
    full = [orch, "run", "blender", "-w", str(wait_s), "--", "env", f"PATH={HELD}{os.pathsep}{path}",
            "timeout", "-k", "10", str(work_s), *cmd]
    p = subprocess.run(full, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=wait_s + work_s + 60,
                       env=env)
    if p.returncode == 75 and "res: timed out waiting for blender" in p.stderr:
        raise NoSlot(f"NOT RUN: no blender slot in {wait_s} s")
    if p.returncode in (124, 137):
        raise subprocess.TimeoutExpired(cmd, work_s, p.stdout, p.stderr)
    return p
