"""Linux test oracle for a one-look survivor check, independent of production cleanup."""
from __future__ import annotations

import os
import signal
from pathlib import Path


def survivor(pid: int) -> str | None:
    """Return evidence from the deciding snapshot, before any emergency cleanup."""
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except ProcessLookupError:
        return None
    except FileNotFoundError:
        if Path("/proc/self/status").exists():
            return None
        try:  # no procfs: only disappearance proves death
            os.kill(pid, 0)
            return f"pid={pid} PGID={os.getpgid(pid)} (no procfs)"
        except ProcessLookupError:
            return None
    status = dict(line.split(":", 1) for line in lines if ":" in line)
    if status["State"].split()[0] == "Z":
        return None
    pending = int(status["SigPnd"], 16) | int(status["ShdPnd"], 16)
    if pending & (1 << (signal.SIGKILL - 1)):
        return None
    fields = " ".join(f"{key}={status.get(key, '?').strip()}" for key in ("State", "SigPnd", "ShdPnd", "PPid"))
    return f"pid={pid} {fields} PGID={status.get('NSpgid', '?').split()[0]}"


def killed(pid: int) -> bool:
    """SIGKILL is irrevocable even when the kernel still reports a runnable task."""
    return survivor(pid) is None


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return not killed(pid)
