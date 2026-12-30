"""Arm command builders and subprocess runner for the FYM-L2b benchmark harness.

Supported arms:
- `qem`: legacy `fymesher decimate <in> -o <out.glb> --target-faces <budget>` with the pre-FYM-DC1 settings passed
  explicitly (`QEM_LEGACY_FLAGS`; equal to `builtin:decimate`)
- `vclust`: QEM vertex clustering baseline (`scripts/bench/baselines/vclust.py`)
- `vc_ours`: voxel + QEM ladder (`fymesher voxel <in> -o <out.glb> --faces <budget>`)
- `uv`, `uv-wrap`: `fymesher uv [--wrap] <in> -o <out.glb>` (FYM-INT309; no budget)
- `builtin:<recipe>`: linear router recipe (`fymesher run builtin:<recipe> <in> -o <dir> --set budget.tris=<budget>`)
- `recipe:<path>`: custom router recipe JSON file (`fymesher run <path> <in> -o <dir> --set budget.tris=<budget>`)
- `bl_collapse`, `bl_collapse_tri`, `bl_planar`, `bl_unsubdiv`, `bl_voxel`, `bl_quadriflow`: headless Blender arms via `orch-res run blender --` (`scripts/bench/baselines/blender_arms.py`)

Every process runs sequentially under `timeout -k` + `/usr/bin/time -v` + `prlimit --as` (process group killed on interrupt).
"""

from __future__ import annotations

import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _safety import fresh, safe_file  # noqa: E402


# FYM-DC1: the pre-DC1 plain `fymesher decimate` settings (the CLI default since DC1 is 60 / 0.5 / 90 / on)
QEM_LEGACY_FLAGS = ("--crease-deg", "35", "--crease-weight", "100", "--max-normal-turn-deg", "60", "--stall-recovery", "off")

# FYM-INT309 UV arms: `fymesher uv` at one texture size and margin (the scorer measures at the same two).
UV_TEXTURE_SIZE = 1024
UV_MARGIN_PX = 4
UV_ARM_FLAGS = {"uv": (), "uv-wrap": ("--wrap",)}

VCLUST_SCRIPT = Path(__file__).resolve().parent / "vclust.py"
STRUCTURE_SCRIPT = Path(__file__).resolve().parents[2] / "structure" / "run.py"
STRUCTURE_DECLINED_RC = 10


def structure_command(input_mesh: Path, budget: int, out_dir: Path, fymesher_bin: str,
                      python_bin: str | None = None, timeout_s: int | None = None) -> list[str]:
    """FYM-FS1 `structure` arm: the function search (terms engine) at the budget; declines (rc 10) when it finds
    nothing. Python: $FYMESHER_STRUCTURE_PYTHON, else the given / current interpreter (needs numpy + scipy)."""
    py = os.environ.get("FYMESHER_STRUCTURE_PYTHON") or python_bin or sys.executable
    cmd = [py, str(STRUCTURE_SCRIPT), "--in", str(input_mesh), "--out", str(Path(out_dir) / "structure_out"),
           "--budget", str(int(budget)), "--engine", "terms", "--fymesher", str(fymesher_bin), "--decline-exit",
           "--copy-to", str(Path(out_dir) / "candidate.glb")]
    if timeout_s is not None and int(timeout_s) > 0:
        cmd += ["--timeout", str(int(timeout_s))]
    return cmd
DEFAULT_TIMEOUT_S = 300
DEFAULT_MEM_BYTES = 8_000_000_000
MIN_PYTHON = (3, 11)  # `subprocess.Popen(process_group=)` (run_bounded) is new in Python 3.11


def python_version_error(prog: str, version: tuple[int, ...] | None = None) -> str | None:
    """One-line error when this interpreter (or `version`) is too old for the harness (run.py / score.py main), else None."""
    ver = tuple(sys.version_info[:3]) if version is None else tuple(version)
    if ver[:2] >= tuple(MIN_PYTHON):
        return None
    have = ".".join(str(x) for x in ver)
    need = ".".join(str(x) for x in MIN_PYTHON)
    return f"{prog}: needs Python >= {need} (subprocess process_group=); this is Python {have} ({sys.executable})"

_ELAPSED_RE = re.compile(r"Elapsed \(wall clock\) time \([^)]*\):\s*(\S+)")
_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_segment(name: str) -> str:
    """Turn an arm / item label into a safe single path segment (no '/', no '..')."""
    s = _SAFE_SEGMENT_RE.sub("_", str(name)).strip("._")
    if not s or s in (".", ".."):
        return "unnamed"
    return s[:128]


def parse_elapsed_seconds(text: str) -> float:
    """Parse `/usr/bin/time -v` wall time (`m:ss.cc` or `h:mm:ss`) into float seconds."""
    parts = text.strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        return float(text)
    except ValueError:
        return math.nan


def parse_time_v(path: Path) -> tuple[float, int | None]:
    """Extract `(wall_s, peak_kb)` from a `/usr/bin/time -v` output file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return math.nan, None
    wall = math.nan
    peak_kb: int | None = None
    for line in text.splitlines():
        m = _ELAPSED_RE.search(line)
        if m:
            wall = parse_elapsed_seconds(m.group(1))
        m2 = _RSS_RE.search(line)
        if m2:
            peak_kb = int(m2.group(1))
    return wall, peak_kb


# FYM-BH1: exit codes after which the CLI's output IS written: 0, and 4 (EXIT_BUDGET_MISSED: more faces than the
# budget x (1 + tolerance); the row's tris_out / the budget guards judge it as before, when such a run exited 0)
WRITTEN_RCS = (0, 4)


def classify_rc(rc: int) -> str:
    if rc == 0:
        return "ok"
    if rc == 124:
        return "timeout"
    if rc in (137, -9):
        return "oom_or_killed"
    if rc == 101:
        return "panic"
    return "arm_error"


@dataclass
class ProcessResult:
    rc: int
    stdout: str
    stderr: str
    wall_s: float
    peak_kb: int | None
    cmd: list[str]
    stdout_truncated: bool = False
    stderr_truncated: bool = False


KILL_AFTER_S = 10  # `timeout -k`: SIGKILL this long after the SIGTERM a process may ignore
CANCEL_GRACE_S = 2.0  # cancel: the same, but shorter than the add-on's second-Cancel SIGKILL (3 s, live.py)
_GRACE_POLL_S = 0.05
MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # per-stream cap (4 MiB): bounds RAM and disk even if an arm prints 10 GB
_STDERR_TAIL_BYTES = 64 * 1024


class _BoundedBuf:
    """Bounded byte accumulator for a subprocess stream (never holds > max_bytes in memory)."""

    def __init__(self, max_bytes: int, *, keep_tail: bool) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.keep_tail = keep_tail
        self.truncated = False
        self.total_bytes = 0
        self._head = bytearray()
        self._tail = bytearray()
        self._tail_cap = min(_STDERR_TAIL_BYTES, self.max_bytes // 2) if keep_tail else 0
        self._head_cap = self.max_bytes - self._tail_cap

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.total_bytes += len(chunk)
        if self.max_bytes == 0:
            self.truncated = True
            return
        if not self.truncated and len(self._head) + len(chunk) <= self.max_bytes:
            self._head.extend(chunk)
            return
        if not self.truncated:
            self.truncated = True
            if self._tail_cap > 0:
                overflow = bytes(self._head[self._head_cap:]) + chunk
                del self._head[self._head_cap:]
                self._tail.extend(overflow[-self._tail_cap:])
            else:
                rem = self.max_bytes - len(self._head)
                if rem > 0:
                    self._head.extend(chunk[:rem])
            return
        if self._tail_cap > 0:
            if len(chunk) >= self._tail_cap:
                self._tail[:] = chunk[-self._tail_cap:]
            else:
                drop = max(0, len(self._tail) + len(chunk) - self._tail_cap)
                if drop:
                    del self._tail[:drop]
                self._tail.extend(chunk)
        else:
            rem = self.max_bytes - len(self._head)
            if rem > 0:
                self._head.extend(chunk[:rem])

    def decode(self) -> str:
        if not self.truncated or self._tail_cap == 0:
            return bytes(self._head).decode("utf-8", errors="replace")
        dropped = max(0, self.total_bytes - len(self._head) - len(self._tail))
        marker = f"\n...[truncated {dropped} bytes]...\n".encode("ascii")
        head_keep = max(0, self.max_bytes - len(self._tail) - len(marker))
        raw = bytes(self._head[:head_keep]) + marker[: max(0, self.max_bytes - len(self._tail))] + bytes(self._tail)
        return raw[: self.max_bytes].decode("utf-8", errors="replace")


def _ensure_sigchld_default() -> None:
    """An inherited SIGCHLD = SIG_IGN makes the kernel reap children at exit: the exit status is lost (Popen reports 0
    for a failed arm) and proc.pid is no longer pinned when `_kill_group` signals its group. Restore SIG_DFL."""
    if signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # ValueError outside the main thread: refuse rather than run


def _has_exited_unreaped(proc: subprocess.Popen) -> bool:
    """True once proc has exited (it stays an unreaped zombie: WNOWAIT). ChildProcessError (the pid was reaped
    behind our back, exit status unknown) propagates: an OSError, so the caller fails closed."""
    if proc.returncode is not None:
        return True
    return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _pid_pinned(proc: subprocess.Popen) -> bool:
    """True while proc.pid is still our unreaped child (alive or zombie): only then can no other process or group
    own that number, so `killpg(proc.pid)` can only reach the arm's own process group."""
    if proc.returncode is not None:
        return False
    try:
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False
    return True


def _drain_nonblocking(fd: int, buf: _BoundedBuf, max_chunks: int = 32) -> None:
    for _ in range(max_chunks):
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            break
        if not chunk:
            break
        buf.feed(chunk)


def run_bounded(
    cmd: list[str],
    time_file: Path,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_bytes: int = DEFAULT_MEM_BYTES,
    env_extra: dict[str, str] | None = None,
    kill_after_s: int = KILL_AFTER_S,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> ProcessResult:
    """Run `cmd` sequentially under `timeout -k`, `/usr/bin/time -v` and `prlimit --as`.

    `Popen(..., process_group=0)` places `timeout` in its own process group (`pgid == proc.pid != os.getpgrp()`)
    before `exec`, and we wait with `os.WNOWAIT` so `proc.pid` remains pinned as an unreaped child until `_kill_group`
    has sent `SIGKILL` to `proc.pid`'s process group (eliminating PID-reuse kills of foreign processes). No process in
    the arm's process group outlives `run_bounded` (a child that calls `setsid()` leaves the process group and is
    outside POSIX group kill, though non-blocking pipe drain still ensures `run_bounded` never hangs on open FDs).
    Captured stdout and stderr are bounded to `max_output_bytes` each with zero temporary files on disk.

    On a timeout or a cancel (KeyboardInterrupt or any other exception here) the group gets SIGTERM, then up to
    `kill_after_s` (cancel: at most `CANCEL_GRACE_S`) to clean up, then SIGKILL. The grace ends as soon as the group is
    empty and is not counted in `wall_s`. After a normal exit, leftovers get SIGKILL at once.
    """
    _ensure_sigchld_default()
    time_file.parent.mkdir(parents=True, exist_ok=True)
    fresh(time_file)
    wrapped = [
        "timeout",
        "-k",
        str(int(kill_after_s)),
        str(int(timeout_s)),
        "/usr/bin/time",
        "-v",
        "-o",
        str(time_file),
        "prlimit",
        f"--as={int(mem_bytes)}",
        *cmd,
    ]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("PYTHONHASHSEED", "0")
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    r_out, w_out = os.pipe()
    r_err, w_err = os.pipe()
    os.set_blocking(r_out, False)
    os.set_blocking(r_err, False)
    out_buf = _BoundedBuf(max_output_bytes, keep_tail=False)
    err_buf = _BoundedBuf(max_output_bytes, keep_tail=True)
    proc: subprocess.Popen | None = None
    grace_end: float | None = None

    def drain() -> None:
        _drain_nonblocking(r_out, out_buf)
        _drain_nonblocking(r_err, err_buf)

    sel = selectors.DefaultSelector()
    try:
        try:
            proc = subprocess.Popen(
                wrapped,
                stdin=subprocess.DEVNULL,
                stdout=w_out,
                stderr=w_err,
                env=env,
                process_group=0,
            )
        finally:
            os.close(w_out)
            os.close(w_err)
        sel.register(r_out, selectors.EVENT_READ, out_buf)
        sel.register(r_err, selectors.EVENT_READ, err_buf)
        while sel.get_map():
            events = sel.select(timeout=0.05)
            for key, _ in events:
                fd = key.fd
                buf: _BoundedBuf = key.data
                for _ in range(16):
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        break
                    if not chunk:
                        sel.unregister(fd)
                        break
                    buf.feed(chunk)
            if sel.get_map() and _has_exited_unreaped(proc):
                break
        if not _has_exited_unreaped(proc):
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        elapsed = time.monotonic() - t0  # before the grace: cleanup time is not the arm's wall clock
        if elapsed >= timeout_s - 0.5 and _exited_124(proc):
            # `timeout` has already sent SIGTERM to the whole group, but it exits as soon as /usr/bin/time dies of it:
            # the arm itself may still be cleaning up. Do not signal again (a second SIGTERM could break the cleanup).
            grace_end = time.monotonic() + kill_after_s
            _await_group_exit(proc, grace_end, drain)
        _kill_group(proc)  # anything the arm left behind in timeout's process group dies with it
        if proc.returncode is None:
            proc.wait()
        drain()
    except BaseException:
        if proc is not None:
            try:
                cancel_end = time.monotonic() + min(kill_after_s, CANCEL_GRACE_S)
                if grace_end is not None:  # cancelled during the timeout grace: SIGTERM was already sent
                    _await_group_exit(proc, min(grace_end, cancel_end), drain)
                elif _term_group(proc):
                    _await_group_exit(proc, cancel_end, drain)
            finally:
                _kill_group(proc)  # also on a second interrupt during the grace
        raise
    finally:
        sel.close()
        os.close(r_out)
        os.close(r_err)
    stdout = out_buf.decode()
    stderr = err_buf.decode()
    rc = int(proc.returncode)
    if rc in (124, 137, -9) and elapsed >= timeout_s - 0.5:
        rc = 124
    wall_s, peak_kb = parse_time_v(time_file)
    if not math.isfinite(wall_s):
        wall_s = elapsed  # /usr/bin/time was killed with the group (timeout): wall clock from here
    return ProcessResult(
        rc=rc,
        stdout=stdout,
        stderr=stderr,
        wall_s=wall_s,
        peak_kb=peak_kb,
        cmd=wrapped,
        stdout_truncated=out_buf.truncated,
        stderr_truncated=err_buf.truncated,
    )


def _owned_pgid(proc: subprocess.Popen) -> int | None:
    """The arm's process group, or None when it is not provably ours (reaped, not our child, our own group)."""
    pgid = getattr(proc, "pid", None)
    if (
        proc.returncode is None
        and isinstance(pgid, int)
        and pgid > 1
        and pgid not in (os.getpgrp(), os.getpid())
        and _pid_pinned(proc)
    ):
        return pgid
    return None


def _exited_124(proc: subprocess.Popen) -> bool:
    """True if the unreaped `timeout` exited with 124, its status after it sent SIGTERM at the deadline."""
    info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    return info is not None and info.si_code == os.CLD_EXITED and info.si_status == 124


def _term_group(proc: subprocess.Popen) -> bool:
    """Send one SIGTERM to the arm's group; False if the group is not ours. A live `timeout` forwards SIGTERM to its
    whole group, so signal only `timeout` then: a killpg as well would deliver it to the arm twice."""
    pgid = _owned_pgid(proc)
    if pgid is None:
        return False
    try:
        if _has_exited_unreaped(proc):
            os.killpg(pgid, signal.SIGTERM)
        else:
            os.kill(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    return True


def _group_alive(pgid: int) -> bool:
    """True if a non-zombie process is in group `pgid` (killpg(pgid, 0) would also count the zombie leader)."""
    try:
        pids = [name for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return True  # unknown: use the whole grace
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat", "rb") as fh:
                fields = fh.read().rpartition(b")")[2].split()  # state ppid pgrp ...
        except OSError:
            continue  # exited meanwhile
        if len(fields) > 2 and int(fields[2]) == pgid and fields[0] not in (b"Z", b"X"):
            return True
    return False


def _await_group_exit(proc: subprocess.Popen, deadline: float, drain: Callable[[], None]) -> None:
    """Wait until the arm's group is empty or `deadline` (monotonic), draining its output. Sends no signal."""
    pgid = _owned_pgid(proc)
    if pgid is None:
        return
    # two scans: a process forked during the first one can be missing from its /proc listing
    while _group_alive(pgid) or _group_alive(pgid):
        drain()  # a full pipe must not block the cleanup
        left = deadline - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(_GRACE_POLL_S, left))


def _kill_group(proc: subprocess.Popen) -> None:
    pgid = _owned_pgid(proc)
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)  # timeout's own group, while proc.pid is still an unreaped child
        except (ProcessLookupError, PermissionError):
            pass
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        proc.wait()


def install_sigterm_handler():
    """Turn SIGTERM into KeyboardInterrupt so `run_bounded` kills its process group and no partial output stays."""

    def _handler(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt(f"signal {signum}")

    return signal.signal(signal.SIGTERM, _handler)


def _extract_module_version(arm: str, stdout: str, run_json_path: Path | None) -> str:
    if arm == "vclust":
        try:
            doc = json.loads(stdout)
            if "version" in doc:
                return f"vclust/{doc['version']}"
        except (ValueError, TypeError):
            pass
        return "vclust/1"
    if run_json_path is not None and run_json_path.is_file():
        try:
            doc = json.loads(run_json_path.read_text(encoding="utf-8"))
            parts: list[str] = []
            for st in doc.get("steps", []):
                rep = st.get("report")
                if isinstance(rep, dict) and rep.get("module"):
                    parts.append(f"{rep['module']}@{rep.get('version', '?')}")
            if parts:
                return "+".join(parts)
            if doc.get("build_id"):
                return str(doc["build_id"])
        except (OSError, ValueError, TypeError):
            pass
    return arm


def _find_builtin_mesh(run_dir: Path, run_json_path: Path) -> Path | None:
    if run_json_path.is_file():
        try:
            doc = json.loads(run_json_path.read_text(encoding="utf-8"))
            for rel in doc.get("saved", []):
                p = run_dir / rel
                if p.suffix.lower() in (".glb", ".obj", ".gltf") and p.is_file():
                    return p
                if p.is_dir():
                    lod0 = p / "lod0_v01.glb"
                    if lod0.is_file():
                        return lod0
        except (OSError, ValueError, TypeError):
            pass
    default_out = run_dir / "out.glb"
    if default_out.is_file():
        return default_out
    return None


def _resolve_recipe_path(spec: str) -> Path:
    p = Path(spec)
    if p.is_absolute() or p.is_file():
        return p
    repo_cand = BENCH_DIR.parent.parent / p
    return repo_cand if repo_cand.is_file() else p


def run_arm(
    arm: str,
    input_mesh: Path,
    budget: int,
    out_root: Path,
    work_rel: tuple[str, ...],
    *,
    fymesher_bin: str,
    python_bin: str | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_bytes: int = DEFAULT_MEM_BYTES,
) -> dict[str, Any]:
    """Execute one `(arm, input_mesh, budget)` cell under `out_root/work_rel`.

    Never raises on arm failure; always returns a dict with `rc`, `status`, `candidate`,
    `run_json`, `wall_s`, `peak_kb`, `module_version`, and `error`.
    """
    from baselines.blender_arms import is_blender_arm, run_blender_arm

    if is_blender_arm(arm):
        return run_blender_arm(
            arm,
            input_mesh,
            budget,
            out_root,
            work_rel,
            timeout_s=timeout_s,
        )

    work_dir = safe_file(out_root, *work_rel)
    work_dir.mkdir(parents=True, exist_ok=True)
    time_file = safe_file(out_root, *work_rel, "arm.time")
    cand_path = safe_file(out_root, *work_rel, "candidate.glb")
    run_dir: Path | None = None
    run_json_path: Path | None = None
    is_router_arm = arm.startswith("builtin:") or arm.startswith("recipe:")

    if arm == "qem":
        fresh(cand_path)
        # FYM-DC1 changed the defaults of `fymesher decimate`; this arm stays the legacy plain QEM (= builtin:decimate)
        cmd = [fymesher_bin, "decimate", str(input_mesh), "-o", str(cand_path), "--target-faces", str(int(budget)),
               *QEM_LEGACY_FLAGS]
    elif arm in UV_ARM_FLAGS:
        fresh(cand_path)
        cmd = [fymesher_bin, "uv", str(input_mesh), "-o", str(cand_path), "--texture-size", str(UV_TEXTURE_SIZE),
               "--margin-px", str(UV_MARGIN_PX), *UV_ARM_FLAGS[arm]]
    elif arm == "vc_ours":
        fresh(cand_path)
        cmd = [fymesher_bin, "voxel", str(input_mesh), "-o", str(cand_path), "--faces", str(int(budget))]
    elif arm == "structure":
        fresh(cand_path)
        cmd = structure_command(input_mesh, budget, work_dir, fymesher_bin, python_bin, timeout_s=timeout_s)
    elif arm == "vclust":
        fresh(cand_path)
        py = python_bin or sys.executable
        cmd = [py, str(VCLUST_SCRIPT), str(input_mesh), "-o", str(cand_path), "--target-faces", str(int(budget))]
    elif is_router_arm:
        run_dir = safe_file(out_root, *work_rel, "router_out")
        run_dir.mkdir(parents=True, exist_ok=True)
        run_json_path = safe_file(out_root, *work_rel, "router_out", "run.json")
        recipe_arg = arm if arm.startswith("builtin:") else str(_resolve_recipe_path(arm[len("recipe:"):]))
        cmd = [
            fymesher_bin,
            "run",
            recipe_arg,
            str(input_mesh),
            "-o",
            str(run_dir),
            "--set",
            f"budget.tris={int(budget)}",
        ]
        if arm == "builtin:remesh":
            cmd.extend(["--set", f"remesh.target_faces={int(budget)}"])
        elif arm == "builtin:quad":
            cmd.extend(["--set", f"quad.budgets=[{int(budget)}]"])
    else:
        return {
            "arm": arm,
            "rc": 2,
            "status": "unknown_arm",
            "candidate": None,
            "run_json": None,
            "wall_s": math.nan,
            "peak_kb": None,
            "module_version": "",
            "error": f"unknown arm {arm!r} (expected qem, vclust, vc_ours, uv, uv-wrap, structure, builtin:<recipe>, recipe:<path>, or bl_*)",
        }

    res = run_bounded(cmd, time_file, timeout_s=timeout_s, mem_bytes=mem_bytes)
    stdout_file = safe_file(out_root, *work_rel, "arm.stdout.txt")
    stderr_file = safe_file(out_root, *work_rel, "arm.stderr.txt")
    fresh(stdout_file).write_text(res.stdout, encoding="utf-8")
    fresh(stderr_file).write_text(res.stderr, encoding="utf-8")

    status = "ok" if res.rc in WRITTEN_RCS else classify_rc(res.rc)
    if arm == "structure" and res.rc == STRUCTURE_DECLINED_RC:
        status = "declined"
    actual_cand: Path | None = None
    if res.rc in WRITTEN_RCS:
        if is_router_arm:
            assert run_dir is not None and run_json_path is not None
            actual_cand = _find_builtin_mesh(run_dir, run_json_path)
            if actual_cand is None:
                status = "no_mesh_output"
        else:
            if cand_path.is_file():
                actual_cand = cand_path
            else:
                status = "missing_output"

    err_lines = [ln.strip() for ln in res.stderr.splitlines() if ln.strip()]
    error_msg = err_lines[-1][:300] if (res.rc not in WRITTEN_RCS and err_lines) else ""
    mod_ver = _extract_module_version(arm, res.stdout, run_json_path)
    return {
        "arm": arm,
        "rc": res.rc,
        "status": status,
        "candidate": str(actual_cand) if actual_cand is not None else None,
        "run_json": str(run_json_path) if (run_json_path is not None and run_json_path.is_file()) else None,
        "wall_s": res.wall_s,
        "peak_kb": res.peak_kb,
        "module_version": mod_ver,
        "error": error_msg,
    }
