#!/usr/bin/env python3
"""FYM-P1 reference reader of the fymesher progress protocol (docs/API.md, FYM-P1 additions).

The CLI writes newline-delimited JSON events with `--progress <stderr|fd:N|append:PATH|PATH>` (or env
FYMESHER_PROGRESS); this module parses them, keeps a smoothed overall fraction + ETA and renders a one-line bar.
It is what the Blender panel (lane B4) and the wrapper scripts import:

    from scripts.progress.reader import run_cli          # run a CLI call, get events as they come
    rc, out, err = run_cli([bin, "decimate", ...], on_event=lambda st, ev: print(st.line()))

    from scripts.progress.reader import Forwarder        # a wrapper script with its own stage list
    with Forwarder("route.py", target="stderr") as fw:   # sets FYMESHER_PROGRESS for the CLI calls it makes
        fw.stage("arm 3 of 9: quad", 2, 9)

Command line: `python3 scripts/progress/reader.py [FILE]` renders a stream (stdin by default) as a terminal bar.
"""
from __future__ import annotations

import io
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, TextIO

EVENTS = ("start", "progress", "heartbeat", "stage_done", "done", "error")
TERMINAL = ("done", "error")
EXIT_CANCELLED = 130
MIN_GAP_S = 0.101  # the CLI's rate limit (at most 10 events per second)
HEARTBEAT_S = 1.0


class CancelledSignal(KeyboardInterrupt):
    """Raised on SIGINT / SIGTERM inside CancelScope so active child process groups and scratch files unwind cleanly."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


class CancelScope:
    """Install SIGINT / SIGTERM -> CancelledSignal in the main thread (leaving SIG_IGN untouched) and restore on exit."""

    def __init__(self) -> None:
        self._installed = False
        self._prev_term: Any = None
        self._prev_int: Any = None

    def __enter__(self) -> "CancelScope":
        if threading.current_thread() is not threading.main_thread():
            return self
        self._prev_term = signal.getsignal(signal.SIGTERM)
        self._prev_int = signal.getsignal(signal.SIGINT)

        def _handler(signum: int, _frame: Any) -> None:
            raise CancelledSignal(signum)

        if self._prev_term != signal.SIG_IGN:
            signal.signal(signal.SIGTERM, _handler)
        if self._prev_int != signal.SIG_IGN:
            signal.signal(signal.SIGINT, _handler)
        self._installed = True
        return self

    def __exit__(self, _et: Any, _ev: Any, _tb: Any) -> None:
        if not self._installed:
            return
        signal.signal(signal.SIGTERM, self._prev_term)
        signal.signal(signal.SIGINT, self._prev_int)
        self._installed = False


def terminate_pgrp(proc: subprocess.Popen[Any], grace_s: float = 1.0) -> None:
    """Send SIGTERM then SIGKILL to a start_new_session=True child's process group so no descendant survives."""
    pgid = proc.pid
    try:
        if os.name == "posix" and pgid > 0:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.02)
    finally:  # also when a second signal raises inside the grace
        if os.name == "posix" and pgid > 0:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        elif proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def parse_line(line: str) -> Optional[dict[str, Any]]:
    """One event, or None for a blank / non-JSON / non-event line (a stream on stderr carries human notes too)."""
    s = line.strip()
    if not s.startswith("{"):
        return None
    try:
        ev = json.loads(s)
    except ValueError:
        return None
    if not isinstance(ev, dict) or ev.get("event") not in EVENTS:
        return None
    return ev


def _finite(v: Any) -> Optional[float]:
    """A JSON number as a finite float, else None: bool, str, null, NaN, +-Infinity, 1e400 and ints too big for a float
    are all 'unknown' (never read as 0 / 1 / complete)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _counter(v: Any) -> int:
    """A stage counter: an integer stays exact (no float round-trip), an unusable number is 0."""
    f = _finite(v)
    if f is None:
        return 0
    return v if isinstance(v, int) else int(f)


def _exit_code(v: Any) -> Optional[int]:
    """A terminal event's exit_code: None when absent, the integer when it is one in -255..255 (every nonzero value
    there stays nonzero as a process status), else 1 (malformed is never success)."""
    if v is None:
        return None
    f = _finite(v)
    return int(f) if f is not None and f.is_integer() and abs(f) <= 255 else 1


def iter_events(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        ev = parse_line(line)
        if ev is not None:
            yield ev


class ProgressState:
    """Folds events into what a UI shows: stage, overall fraction (monotone), smoothed ETA, finished / exit code."""

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.last: Optional[dict[str, Any]] = None
        self.overall = 0.0
        self.eta_s: Optional[float] = None
        self.stage = ""
        self.stage_index = 0
        self.stage_count = 0
        self.fraction: Optional[float] = None
        self.t = 0.0
        self.events = 0
        self.finished = False
        self.exit_code: Optional[int] = None
        self.reason: Optional[str] = None
        self._rate: Optional[float] = None  # smoothed overall per second
        self._prev: Optional[tuple[float, float]] = None

    def feed(self, ev: dict[str, Any]) -> "ProgressState":
        self.events += 1
        self.last = ev
        t = _finite(ev.get("t"))
        self.t = t if t is not None else 0.0
        self.stage = str(ev.get("stage") or "")
        self.stage_index = _counter(ev.get("stage_index"))
        self.stage_count = _counter(ev.get("stage_count"))
        self.fraction = _finite(ev.get("fraction"))
        ov = _finite(ev.get("overall"))
        if ov is not None:
            self.overall = max(self.overall, min(1.0, ov))  # never runs backwards on screen
        kind = ev.get("event")
        if kind in TERMINAL:
            self.finished = True
            self.exit_code = _exit_code(ev.get("exit_code"))
            self.reason = ev.get("reason")
            if kind == "done":
                self.overall, self.eta_s = 1.0, 0.0
            return self
        # smoothed ETA: exponential average of the overall rate (the CLI's own eta_s is elapsed-proportional)
        if self._prev is not None:
            dt, dv = self.t - self._prev[0], self.overall - self._prev[1]
            if dt > 0:
                r = dv / dt
                if math.isfinite(r):  # a denormal dt overflows to inf, which the average would never leave
                    self._rate = r if self._rate is None else self.alpha * r + (1 - self.alpha) * self._rate
        self._prev = (self.t, self.overall)
        detail = ev.get("detail")
        if isinstance(detail, dict) and detail.get("eta_unknown") is True:
            # FYM-LOD351: `overall` stands still on purpose; a rate (or an ETA) from it would be made up
            self.eta_s, self._rate, self._prev = None, None, None
            return self
        cli_eta = _finite(ev.get("eta_s"))
        own = (1.0 - self.overall) / self._rate if self._rate and self._rate > 1e-9 else None
        if own is not None and cli_eta is not None:
            # a stage without a fraction stalls the rate: never let the smoothed ETA run off beyond 3x the CLI's own
            own = min(own, 3.0 * cli_eta + 1.0)
            self.eta_s = 0.5 * own + 0.5 * cli_eta
        else:
            self.eta_s = own if own is not None else cli_eta
        return self

    @property
    def cancelled(self) -> bool:
        return self.finished and self.reason == "cancelled"

    def line(self, width: int = 30) -> str:
        """`[#########.........]  31%  decimate (2/3)  ETA 12s` (fraction unknown: `working`, never a fake percent)."""
        n = int(round(self.overall * width))
        bar = "#" * n + "." * (width - n)
        if self.finished:
            tail = "done" if self.exit_code in (0, 3) and self.reason is None else f"error: {self.reason} (exit {self.exit_code})"
        else:
            eta = f"ETA {self.eta_s:.0f}s" if self.eta_s is not None else "ETA ?"
            frac = "working" if self.fraction is None else f"{100 * float(self.fraction):.0f}% of stage"
            tail = f"{self.stage} ({self.stage_index + 1}/{max(self.stage_count, 1)}) {frac}  {eta}"
        return f"[{bar}] {100 * self.overall:3.0f}%  {tail}"


def run_cli(cmd: list[str], on_event: Optional[Callable[[ProgressState, dict[str, Any]], None]] = None,
            timeout: Optional[float] = None, cwd: Optional[str] = None,
            env: Optional[dict[str, str]] = None) -> tuple[int, str, str, ProgressState]:
    """Run one CLI call with `--progress fd:N` on a private pipe; `on_event(state, event)` runs in a reader thread
    for every event. Returns (exit code, stdout, stderr, final state). A timeout terminates the CLI (SIGTERM: it
    cancels at its next checkpoint, removes its partial outputs and exits 130)."""
    r, w = os.pipe()
    st = ProgressState()

    def pump() -> None:
        with io.open(r, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                ev = parse_line(line)
                if ev is None:
                    continue
                st.feed(ev)
                if on_event is not None:
                    on_event(st, ev)

    full = list(cmd[:1]) + ["--progress", f"fd:{w}"] + list(cmd[1:])
    env2 = dict(os.environ if env is None else env)
    env2.pop("FYMESHER_PROGRESS", None)  # the flag wins anyway; keep the child's stream private
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    try:
        proc = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                text=True, pass_fds=(w,), cwd=cwd, env=env2, start_new_session=(os.name == "posix"))
    finally:
        os.close(w)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        terminate_pgrp(proc, grace_s=1.5)
        out, err = proc.communicate()
    except BaseException:
        terminate_pgrp(proc, grace_s=1.0)
        th.join(timeout=2)
        raise
    th.join(timeout=5)
    return proc.returncode, out, err, st


def open_target(target: str) -> TextIO:
    """`stderr`, `fd:N` / `N`, `append:PATH` or `PATH` (the CLI's --progress forms)."""
    if target == "stderr":
        return sys.stderr
    if target in ("stdout", "-"):
        raise ValueError("--progress: stdout carries the result; use stderr, fd:N or a file path")
    fd = target[3:] if target.startswith("fd:") else target
    if fd.isdigit():
        return io.open(int(fd), "w", encoding="utf-8", closefd=False)
    if target.startswith("append:"):
        return open(target[len("append:"):], "a", encoding="utf-8")
    return open(target, "w", encoding="utf-8")


class Forwarder:
    """A wrapper script's own progress stream: its stage list on top of the CLI calls it makes.

    On enter it points FYMESHER_PROGRESS (inherited by every CLI subprocess) at a private append-mode file and tails
    it; every inner event is forwarded as the wrapper's event (`stage` = the wrapper's stage, `fraction` = the inner
    run's overall, `detail.inner` = the inner event's cmd / stage / fraction). Same rules as the CLI: at most 10
    events per second, a heartbeat after 1 s of silence, the last event `done` / `error` with the exit code."""

    def __init__(self, cmd: str, target: Optional[str], stage_count: int = 0, sink: Optional[TextIO] = None) -> None:
        self.cmd = cmd
        self.enabled = target is not None or sink is not None
        self.sink = sink if sink is not None else (open_target(target) if target is not None else None)
        self.stage_name = ""
        self.stage_index = 0
        self.stage_count = stage_count
        self.fraction: Optional[float] = None
        self.inner: Optional[dict[str, Any]] = None
        self._eta_unknown = False  # FYM-LOD351: the running inner call cannot say how far it is
        self._stage_calls = 1
        self._inner_runs = 0
        self._max_overall = 0.0
        self.t0 = time.monotonic()
        self._last_emit = -1e9
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._finished = False
        self._tmp: Optional[str] = None
        self._old_env: Optional[str] = None
        self._threads: list[threading.Thread] = []

    # -- lifecycle
    def __enter__(self) -> "Forwarder":
        if not self.enabled:
            return self
        fd, self._tmp = tempfile.mkstemp(prefix="fymesher-progress-", suffix=".jsonl")
        os.close(fd)
        self._old_env = os.environ.get("FYMESHER_PROGRESS")
        os.environ["FYMESHER_PROGRESS"] = f"append:{self._tmp}"
        for fn in (self._tail, self._beat):
            th = threading.Thread(target=fn, daemon=True)
            th.start()
            self._threads.append(th)
        return self

    def __exit__(self, et, ev, tb) -> None:
        if not self.enabled:
            return
        if not self._finished:
            if et is None:
                self.finish(0)
            elif issubclass(et, KeyboardInterrupt):
                self.finish(EXIT_CANCELLED, "cancelled")
            elif et is SystemExit:
                code = ev.code if isinstance(ev.code, int) else (0 if ev.code is None else 1)
                self.finish(code, None if code == 0 else f"exit {code}")
            else:
                self.finish(1, f"{et.__name__}: {ev}")
        self._stop.set()
        for th in self._threads:
            th.join(timeout=2)
        if self._old_env is None:
            os.environ.pop("FYMESHER_PROGRESS", None)
        else:
            os.environ["FYMESHER_PROGRESS"] = self._old_env
        if self._tmp:
            try:
                os.unlink(self._tmp)
            except OSError:
                pass

    # -- the wrapper's own stages
    def stage(self, name: str, index: int, count: Optional[int] = None, calls: int = 1) -> None:
        if not self.enabled:
            return
        with self._lock:
            if count is not None:
                self.stage_count = count
            if self.stage_name and index != self.stage_index:
                self._emit_locked("stage_done", force=False)
            self.stage_name, self.stage_index, self.fraction, self.inner = name, index, None, None
            self._eta_unknown = False
            self._stage_calls = max(1, int(calls))
            self._inner_runs = 0
            self._emit_locked("start", force=False)

    def finish(self, exit_code: int, reason: Optional[str] = None) -> None:
        if not self.enabled or self._finished:
            return
        with self._lock:
            self._emit_locked("done" if reason is None else "error", force=True, exit_code=exit_code, reason=reason)
            self._finished = True

    # -- internals
    def _overall(self) -> float:
        if self.stage_count <= 0:
            return self._max_overall
        f = self.fraction if isinstance(self.fraction, (int, float)) else 0.0
        raw = max(0.0, min(1.0, (self.stage_index + f) / self.stage_count))
        self._max_overall = max(self._max_overall, raw)
        return self._max_overall

    def _emit_locked(self, kind: str, force: bool, exit_code: Optional[int] = None, reason: Optional[str] = None) -> bool:
        if self._finished or self.sink is None:
            return False
        now = time.monotonic()
        gap = now - self._last_emit
        if gap < MIN_GAP_S:  # the one rate limit of the wrapper stream
            if not force:
                return False
            time.sleep(MIN_GAP_S - gap)
        t = time.monotonic() - self.t0
        ov = 1.0 if kind == "done" else self._overall()
        ev: dict[str, Any] = {
            "event": kind, "t": round(t, 3), "cmd": self.cmd, "stage": self.stage_name,
            "stage_index": self.stage_index, "stage_count": self.stage_count,
            "fraction": 1.0 if kind == "done" else self.fraction, "overall": round(ov, 4),
            "eta_s": 0.0 if kind == "done" else (round(t * (1 - ov) / ov, 1) if 0.01 <= ov < 1 else None),
            "detail": {"inner": self.inner} if self.inner else {},
        }
        if self._eta_unknown and kind != "done":
            ev["eta_s"], ev["detail"]["eta_unknown"] = None, True
        if exit_code is not None:
            ev["exit_code"] = exit_code
        if reason is not None:
            ev["reason"] = reason
        try:
            self.sink.write(json.dumps(ev) + "\n")
            self.sink.flush()
        except (OSError, ValueError):
            pass
        self._last_emit = time.monotonic()
        return True

    def _tail(self) -> None:
        pos = 0
        buf = ""
        while not self._stop.is_set():
            try:
                with open(self._tmp, "r", encoding="utf-8", errors="replace") as f:  # type: ignore[arg-type]
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
            except OSError:
                chunk = ""
            if chunk:
                buf += chunk
                *lines, buf = buf.split("\n")
                for line in lines:
                    ev = parse_line(line)
                    if ev is not None:
                        self._consume(ev)
            self._stop.wait(0.05)

    def _consume(self, ev: dict[str, Any]) -> None:
        """Fold one inner event into the wrapper's stage (the body of the tail loop, callable synchronously)."""
        with self._lock:
            if not self.stage_name:
                return
            inner: dict[str, Any] = {"event": ev.get("event")}
            for k in ("cmd", "stage"):  # labels: a string or null, so no number (Infinity) or container gets through
                v = ev.get(k)
                inner[k] = v if isinstance(v, str) else None
            inner["fraction"] = _finite(ev.get("fraction"))  # bool / NaN / Infinity / huge int -> null, never invalid JSON
            ov = _finite(ev.get("overall"))
            inner["overall"] = ov
            self.inner = inner
            detail = ev.get("detail")
            self._eta_unknown = (ev.get("event") not in TERMINAL and isinstance(detail, dict)
                                 and detail.get("eta_unknown") is True)
            if ev.get("event") in TERMINAL:
                self._inner_runs += 1
                if self._stage_calls > 1:
                    done_f = min(1.0, self._inner_runs / self._stage_calls)
                    self.fraction = max(self.fraction or 0.0, done_f)
            elif ov is not None:
                slot = min(self._inner_runs, self._stage_calls - 1)
                mapped = min(1.0, max(0.0, (slot + ov) / self._stage_calls))
                self.fraction = mapped if self.fraction is None else max(self.fraction, mapped)
            self._emit_locked("progress", force=False)

    def _beat(self) -> None:
        while not self._stop.wait(0.2):
            with self._lock:
                if time.monotonic() - self._last_emit >= HEARTBEAT_S and self.stage_name:
                    self._emit_locked("heartbeat", force=False)


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    src: TextIO = open(args[0], encoding="utf-8") if args else sys.stdin
    st = ProgressState()
    tty = sys.stderr.isatty()
    for ev in iter_events(src):
        st.feed(ev)
        line = st.line()
        sys.stderr.write(("\r" + line.ljust(100)) if tty else line + "\n")
        sys.stderr.flush()
    if tty:
        sys.stderr.write("\n")
    return 0 if st.exit_code is None else st.exit_code


if __name__ == "__main__":
    sys.exit(main())
