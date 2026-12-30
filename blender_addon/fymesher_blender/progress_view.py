"""FYM-B5: what the Mesh panel shows while a job runs, from the CLI's progress stream (no bpy import).

The CLI (and the wrapper scripts make_lods.py / route.py / structure/run.py) write the FYM-P1 protocol (docs/API.md
"FYM-P1 additions", docs/schemas/progress_event.schema.json): one JSON object per line, at most 10 per second, a
heartbeat after 1 s of silence, the last line `done` / `error` with the exit code.

Sink = a FILE in the job's work directory (`--progress <workdir>/_progress.jsonl`), not a pipe (`fd:N`). Why: the Rust
CLI drops events on a full pipe (FYM-P1v D2, AsyncWriter), but the Python wrappers' `Forwarder` writes with a plain
blocking write: if Blender stops reading for a while (a long import of a big result, a modal dialog, a background
script that never ticks) a 64 KiB pipe fills and the wrapper's mesher stalls behind it. A file never pushes back,
needs no fd inheritance through the wrappers, and is read here by byte offset (`FileTail`) from the panel's timer.

`ProgressFold` folds events into the panel's view: stage + index, overall (never runs backwards), stage fraction (None
= no fraction known: 'working', never a fake percent), a smoothed ETA (shown only for decimate / uv / quad, the stages
whose ETA FYM-P1v calls reasonable; clean / remesh / voxel ETAs are coarse and are not shown), elapsed time always, and
'no signal' when nothing new arrived for `NO_SIGNAL_S` (5 s; the protocol's heartbeat is 1 s, so 5 s of silence means
the process is stalled or gone, not 'still crunching').
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

EVENTS = ("start", "progress", "heartbeat", "stage_done", "done", "error")
TERMINAL = ("done", "error")
NO_SIGNAL_S = 5.0
ETA_CMDS = ("decimate", "uv", "quad")  # FYM-P1v 'Blender Panel Consumption Lines' 5: reasonable ETAs
EXIT_CANCELLED = 130
PROGRESS_FILE = "_progress.jsonl"
MAX_RECORD_BYTES = 64 << 20  # longest record read; the schema sets no limit, 4 MiB dropped valid ones


def parse_line(line: str) -> Optional[dict[str, Any]]:
    """One event, or None for a blank / partial / non-JSON / non-event line."""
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


class FileTail:
    """Reads the complete new lines of a growing file (by byte offset; a partial last line waits for its newline).

    A call reads one `max_bytes` chunk; while that holds no newline (a big record) it reads on. A pending line longer
    than `max_record` is taken for a stream that never ends one: it is dropped up to its next newline.
    """

    def __init__(self, path: str, max_bytes: Optional[int] = None, max_record: Optional[int] = None):
        self.path = path
        self.pos = 0
        self.buf = bytearray()
        self._discard = False  # inside an oversized record: drop bytes up to its newline
        self.max_bytes = int(1 << 20 if max_bytes is None else max_bytes)  # per read
        if max_record is None:  # a caller with its own small chunk keeps a proportionally small cap
            max_record = MAX_RECORD_BYTES if max_bytes is None else 4 * self.max_bytes
        self.max_record = int(max_record)

    def read_events(self) -> list[dict[str, Any]]:
        lines = []
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.pos)
                while True:  # bounded: ends at a newline, at EOF or past max_record
                    chunk = fh.read(self.max_bytes)
                    if not chunk:
                        break
                    self.pos += len(chunk)
                    full = len(chunk) == self.max_bytes
                    if self._discard:
                        nl = chunk.find(b"\n")
                        if nl < 0:
                            break
                        chunk, self._discard = chunk[nl + 1:], False
                    last = chunk.rfind(b"\n")
                    if last >= 0:
                        self.buf += chunk[:last]
                        lines = self.buf.split(b"\n")
                        self.buf = bytearray(chunk[last + 1:])
                    else:
                        self.buf += chunk
                    if len(self.buf) > self.max_record:  # the buffer must not grow without bound
                        self.buf, self._discard = bytearray(), True  # its rest must not be read as a new record
                        break
                    if last >= 0 or not full:
                        break
        except OSError:
            return []
        out = []
        for raw in lines:
            ev = parse_line(raw.decode("utf-8", errors="replace"))
            if ev is not None:
                out.append(ev)
        return out


def _num(v: Any) -> Optional[float]:
    """A finite float from a JSON number; None for strings, bools, null, NaN / +-Infinity (json.loads accepts those)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:  # an int with hundreds of digits
        return None
    return f if f - f == 0.0 else None


def _int(v: Any) -> Optional[int]:
    """An exact int from a JSON number (ints never pass through float); None where `_num` rejects a non-int."""
    if isinstance(v, int) and not isinstance(v, bool):
        return int(v)
    f = _num(v)
    return int(f) if f is not None else None


def _effective_cmd(ev: dict[str, Any]) -> str:
    """The command whose stage this is: a wrapper's event carries the inner CLI event in detail.inner."""
    inner = (ev.get("detail") or {}).get("inner") if isinstance(ev.get("detail"), dict) else None
    if isinstance(inner, dict) and inner.get("cmd"):
        return str(inner.get("cmd"))
    return str(ev.get("cmd") or "")


def eta_allowed(cmd: str, stage: str) -> bool:
    """ETA only for decimate / uv / quad (also a recipe step `decimate.qem`, a stage `uv.pack`)."""
    for name in (cmd or "", stage or ""):
        head = name.split(".")[0].split(" ")[0]
        if head in ETA_CMDS:
            return True
    return False


class ProgressFold:
    """The panel's view of one stream. `feed(ev, now)`; `view(now, elapsed)` -> dict for drawing."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = float(alpha)
        self.events = 0
        self.cmd = ""
        self.inner_cmd = ""
        self.stage = ""
        self.inner_stage = ""
        self.stage_index = 0
        self.stage_count = 0
        self.fraction: Optional[float] = None
        self.overall = 0.0
        self.eta_s: Optional[float] = None
        self.t = 0.0
        self.finished = False
        self.exit_code: Optional[int] = None
        self.reason: Optional[str] = None
        self.last_wall: Optional[float] = None
        self._rate: Optional[float] = None
        self._prev: Optional[tuple[float, float]] = None

    def feed(self, ev: dict[str, Any], now: float) -> "ProgressFold":
        self.events += 1
        self.last_wall = float(now)
        self.t = _num(ev.get("t")) or 0.0
        self.cmd = str(ev.get("cmd") or self.cmd)
        self.inner_cmd = _effective_cmd(ev)
        inner = (ev.get("detail") or {}).get("inner") if isinstance(ev.get("detail"), dict) else None
        self.inner_stage = str(inner.get("stage") or "") if isinstance(inner, dict) else ""
        self.stage = str(ev.get("stage") or "")
        self.stage_index = max(0, _int(ev.get("stage_index")) or 0)
        self.stage_count = max(0, _int(ev.get("stage_count")) or 0)
        self.fraction = _num(ev.get("fraction"))
        ov = _num(ev.get("overall"))
        if ov is not None:
            self.overall = max(self.overall, min(1.0, ov))
        kind = ev.get("event")
        if kind in TERMINAL:
            self.finished = True
            self.exit_code = _int(ev.get("exit_code"))
            self.reason = ev.get("reason")
            if kind == "done":
                self.overall, self.eta_s = 1.0, 0.0
            return self
        if self._prev is not None:  # exponential average of the overall rate (as scripts/progress/reader.py)
            dt, dv = self.t - self._prev[0], self.overall - self._prev[1]
            if dt > 0:
                r = dv / dt
                self._rate = r if self._rate is None else self.alpha * r + (1 - self.alpha) * self._rate
        self._prev = (self.t, self.overall)
        cli_eta = _num(ev.get("eta_s"))
        own = (1.0 - self.overall) / self._rate if self._rate and self._rate > 1e-9 else None
        if own is not None and cli_eta is not None:
            own = min(own, 3.0 * cli_eta + 1.0)
            self.eta_s = 0.5 * own + 0.5 * cli_eta
        else:
            self.eta_s = own if own is not None else cli_eta
        return self

    def no_signal_s(self, now: float, started: float) -> float:
        """Seconds without a new event (since the start when none came yet)."""
        ref = self.last_wall if self.last_wall is not None else started
        return max(0.0, float(now) - float(ref))

    def view(self, now: float, elapsed: float, started: float | None = None, step: tuple[int, int] | None = None
             ) -> dict[str, Any]:
        """{factor, text, stage, percent, eta_s (None = not shown), elapsed, no_signal, finished}."""
        started = (float(now) - float(elapsed)) if started is None else started
        silent = self.no_signal_s(now, started)
        no_signal = (not self.finished) and silent >= NO_SIGNAL_S
        if self.stage:
            stage = f"{self.stage} ({self.stage_index + 1}/{max(self.stage_count, 1)})"
            if self.inner_stage and self.inner_cmd and self.inner_cmd != self.cmd:
                stage += f": {self.inner_cmd} {self.inner_stage}"
        else:
            stage = "starting"
        if step is not None and step[1] > 1:
            stage = f"step {step[0] + 1}/{step[1]}: {stage}"
        percent = None if self.fraction is None else 100.0 * self.fraction
        eta = None
        if (not self.finished and self.eta_s is not None and self.overall >= 0.01
                and eta_allowed(self.inner_cmd or self.cmd, self.inner_stage or self.stage)):
            eta = float(self.eta_s)
        parts = [stage, "working" if percent is None else f"{percent:.0f} %"]
        if eta is not None:
            parts.append(f"ETA ~{fmt_s(eta)}")
        parts.append(fmt_s(elapsed))
        if no_signal:
            parts.append(f"NO SIGNAL {silent:.0f} s")
        return {"factor": float(self.overall), "text": " | ".join(parts), "stage": stage, "percent": percent,
                "eta_s": eta, "elapsed": float(elapsed), "no_signal": no_signal, "silent_s": silent,
                "finished": self.finished}


def fmt_s(s: float) -> str:
    s = max(0.0, float(s))
    if s < 60:
        return f"{s:.1f} s" if s < 10 else f"{s:.0f} s"
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m} min {sec:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def cancel_message(returncode: int | None, signals_sent: list[str]) -> str:
    """The panel line after a cancel: 'cancelled (exit 130)', or how it ended when the CLI did not exit 130."""
    sent = "+".join(signals_sent) if signals_sent else "nothing sent"
    if returncode == EXIT_CANCELLED:
        return f"cancelled (exit 130, {sent})"
    if returncode is not None and returncode < 0:
        return f"cancelled (killed by signal {-returncode}, {sent})"
    if returncode == 128 + 15:  # make_lods.py keeps its 128 + signum contract (FYM-P1v D4)
        return f"cancelled (exit 143, {sent})"
    return f"cancelled (exit {returncode}, {sent})"


def remove_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass
