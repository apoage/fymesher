"""Start a child process and later stop everything it left running, also when the child itself has already exited.

Used by scripts/bake/bake.py and scripts/lod/make_lods.py. Stdlib only. A process is signalled only if it is proven ours:
- the child's own process group, while the child is not reaped: its PID, and so its group number, cannot be reused;
- on Linux also its descendants, the members of its session (while it is not reaped), and every process that carries the
  random owner token `spawn` put in the child's environment, wherever it was reparented to. These are signalled through
  a pidfd that is opened before the ownership check is repeated, so a reused PID is never hit.
What cannot be proven is not signalled, and `terminate` then returns False.
"""
from __future__ import annotations

import ctypes
import os
import secrets
import signal
import subprocess
import sys
import time
from typing import Any, Callable

OWNER_ENV = "FYMESHER_PROC_OWNER"  # colon-separated: a nested tool adds its token and keeps the outer ones


def ensure_sigchld_default() -> None:
    """An inherited SIGCHLD = SIG_IGN makes the kernel reap children at exit: a failed child is then reported as exit 0
    and its PID is not pinned any more. Call it from a tool's `main` before it starts a child."""
    if hasattr(signal, "SIGCHLD") and signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)


def spawn(cmd: list[str], **kw: Any) -> subprocess.Popen:
    """`subprocess.Popen` in a new session, with a fresh owner token in its environment and in `proc.fym_owner`."""
    token = secrets.token_hex(16)
    env = dict(os.environ if kw.get("env") is None else kw["env"])
    env[OWNER_ENV] = ":".join(t for t in (env.get(OWNER_ENV), token) if t)
    proc = subprocess.Popen(cmd, **{**kw, "env": env, "start_new_session": True})
    proc.fym_owner = token
    return proc


def _leader_state(proc: subprocess.Popen) -> str:
    """'running' / 'exited' (dead but not reaped) / 'reaped' (its PID may already belong to someone else).
    Never reaps, unlike `proc.poll()`."""
    if proc.returncode is not None:
        return "reaped"
    if not hasattr(os, "waitid"):
        return "running"  # cannot look without reaping; the PID stays ours because nothing here reaps it
    try:
        done = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return "reaped"
    return "running" if done is None else "exited"


def _can_scan() -> bool:
    return sys.platform.startswith("linux") and os.path.exists("/proc/self/stat")


def _has_token(pid: int, token: str) -> bool:
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            entries = f.read().split(b"\0")
    except OSError:
        return False
    prefix = OWNER_ENV.encode() + b"="
    return any(e.startswith(prefix) and token.encode() in e[len(prefix):].split(b":") for e in entries)


def _owned(proc: subprocess.Popen, pinned: bool, descendants: Callable[[int], list[int]]) -> set[int]:
    """PIDs proven ours right now. The leader's own number counts only while it is pinned (not reaped)."""
    owned = set(descendants(proc.pid)) if pinned else set()
    token = getattr(proc, "fym_owner", None)
    children: dict[int, list[int]] = {}
    for name in os.listdir("/proc") if _can_scan() else ():
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/stat", "rb") as f:
                stat = f.read()
            fields = stat[stat.rindex(b")") + 1:].split()
            ppid, sid = int(fields[1]), int(fields[3])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(pid)
        if (pinned and sid == proc.pid) or (token and _has_token(pid, token)):
            owned.add(pid)
    todo = [p for p in owned if p != proc.pid]
    while todo:
        for child in children.get(todo.pop(), ()):
            if child not in owned:
                owned.add(child)
                todo.append(child)
    return owned - {os.getpid()}


def _pidfd_calls() -> tuple[Callable[[int], int], Callable[[int, int], Any]] | None:
    """(open, send), or None. Some Python builds lack the wrappers although the kernel has the calls."""
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        return os.pidfd_open, signal.pidfd_send_signal
    if not (sys.platform.startswith("linux") and sys.maxsize > 2**32
            and os.uname().machine in ("x86_64", "aarch64", "riscv64", "ppc64le", "s390x")):
        return None
    try:
        syscall = ctypes.CDLL(None, use_errno=True).syscall
    except (OSError, AttributeError):
        return None
    syscall.restype = ctypes.c_long

    def call(*args: int) -> int:
        rc = syscall(*(ctypes.c_long(a) for a in args))
        if rc < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return rc

    return (lambda pid: call(434, pid, 0)), (lambda fd, sig: call(424, fd, sig, 0, 0))


def _signal_owned(proc: subprocess.Popen, pinned: bool, descendants: Callable[[int], list[int]], sig: int) -> set[int]:
    """Send `sig` to everything proven ours; return the owned PIDs that were found (signalled or not)."""
    calls = _pidfd_calls()
    fds: dict[int, int] = {}
    try:
        found = _owned(proc, pinned, descendants)
        if calls is not None:
            for pid in found - {proc.pid} if pinned else found:
                try:
                    fds[pid] = calls[0](pid)
                except OSError:
                    pass  # gone, or not supported: never fall back to a plain kill of an unpinned number
        if pinned:
            for send in (os.killpg, os.kill):
                try:
                    send(proc.pid, sig)
                except OSError:
                    pass
        # A pidfd keeps meaning the process it was opened for. If that process still lives, this second look at its
        # number is about it; if it died, the signal goes nowhere.
        confirmed = _owned(proc, pinned, descendants) if fds else set()
        for pid in confirmed & fds.keys():
            try:
                calls[1](fds[pid], sig)
            except OSError:
                pass
        return found
    finally:
        for fd in fds.values():
            os.close(fd)


def _pipes_closed(proc: subprocess.Popen) -> bool:
    """False if some process still holds the write end of the child's stdout / stderr. Discards what is left in them."""
    for pipe in (proc.stdout, proc.stderr):
        if pipe is None or pipe.closed:
            continue
        fd = pipe.fileno()
        os.set_blocking(fd, False)
        try:
            for _ in range(1024):
                if not os.read(fd, 65536):
                    break
            else:
                return False
        except OSError:
            return False
    return True


def terminate(proc: subprocess.Popen, descendants: Callable[[int], list[int]], alive: Callable[[int], bool],
              grace: float = 2.0, kill_wait: float = 5.0) -> bool:
    """SIGTERM everything proven ours, SIGKILL what is left after `grace`, then reap `proc` (and nothing else).

    `descendants(pid)` lists a live PID and its descendants, `alive(pid)` tells a running process from a zombie.
    True only if no owned process is left and nobody holds the child's pipes. False = not proven clean."""
    pinned = _leader_state(proc) != "reaped"
    if not pinned and not (getattr(proc, "fym_owner", None) and _can_scan()):
        return False  # the PID may belong to someone else by now, and nothing else identifies our processes

    def live(pids: set[int]) -> bool:
        return any(_leader_state(proc) == "running" if pinned and p == proc.pid else alive(p) for p in pids)

    done = False
    for sig, limit in ((signal.SIGTERM, grace), (signal.SIGKILL, kill_wait)):
        deadline = time.monotonic() + limit
        found = _signal_owned(proc, pinned, descendants, sig)
        while time.monotonic() < deadline:
            if not live(found):
                if not _can_scan():
                    if sig == signal.SIGKILL:
                        break
                elif not live(_owned(proc, pinned, descendants)):
                    done = True
                    break
                else:  # started after the last look
                    found = _signal_owned(proc, pinned, descendants, sig)
            time.sleep(0.05)
        if done:
            break
    try:
        proc.wait(timeout=0.5)  # from here on the leader's PID is no longer ours
    except subprocess.TimeoutExpired:
        done = False
    return _pipes_closed(proc) and done
