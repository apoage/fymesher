"""Linux test oracle for a one-look survivor check, independent of production cleanup."""
import os
import signal
from pathlib import Path


def killed(pid: int) -> bool:
    """SIGKILL is irrevocable even when the kernel still reports a runnable task."""
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except (FileNotFoundError, ProcessLookupError):
        return True
    status = dict(line.split(":", 1) for line in lines if ":" in line)
    if status["State"].split()[0] == "Z":
        return True
    pending = int(status["SigPnd"], 16) | int(status["ShdPnd"], 16)
    return bool(pending & (1 << (signal.SIGKILL - 1)))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return not killed(pid)
