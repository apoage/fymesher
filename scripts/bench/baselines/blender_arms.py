#!/usr/bin/env python3
"""Host-side runner for Blender mesh-reduction benchmark arms (FYM-B1).

Arms:
  - `bl_collapse`: Decimate modifier (COLLAPSE, use_collapse_triangulate=False)
  - `bl_collapse_tri`: Decimate modifier (COLLAPSE, use_collapse_triangulate=True)
  - `bl_planar`: Decimate modifier (DISSOLVE planar angle search) + COLLAPSE to budget
  - `bl_unsubdiv`: Decimate modifier (UNSUBDIV where it applies) + COLLAPSE to budget
  - `bl_voxel`: Remesh modifier (VOXEL size search) + COLLAPSE to exact budget
  - `bl_quadriflow`: QuadriFlow remesh to target quads (`budget // 2`)

Every real Blender call runs headless ONLY through:
  `orch-res run blender -- /usr/bin/time -v -o <time> timeout -s KILL <timeout_s> blender -b --factory-startup -P <script> -- <args>`
so the machine-wide `blender` lease is respected, the timeout bounds Blender execution (not lease wait),
and `/usr/bin/time -v` measures Blender's own wall time and peak RSS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _safety import UnsafeDest, check_output_dir, fresh, safe_file  # noqa: E402
from baselines.arms import (  # noqa: E402
    MAX_OUTPUT_BYTES,
    ProcessResult,
    _BoundedBuf,
    _drain_nonblocking,
    _ensure_sigchld_default,
    _has_exited_unreaped,
    _kill_group,
    classify_rc,
    parse_time_v,
)

BLENDER_ARMS = (
    "bl_collapse",
    "bl_collapse_tri",
    "bl_planar",
    "bl_unsubdiv",
    "bl_voxel",
    "bl_quadriflow",
)
BLENDER_REDUCE_SCRIPT = Path(__file__).resolve().parent / "blender_reduce.py"
JSON_PREFIX = "FYMESHER_BLENDER_JSON:"
DEFAULT_BLENDER_TIMEOUT_S = 900


def is_blender_arm(arm: str) -> bool:
    return arm in BLENDER_ARMS


def build_blender_command(
    arm: str,
    input_mesh: Path,
    output_mesh: Path,
    budget: int,
    time_file: Path,
    *,
    blender_bin: str | None = None,
    orch_res_bin: str | None = None,
    script_path: Path | None = None,
    timeout_s: int = DEFAULT_BLENDER_TIMEOUT_S,
    use_lease: bool = True,
) -> list[str]:
    """Construct the headless Blender command line for one arm cell.

    With `use_lease=True` (default): runs through `orch-res run blender --` with `/usr/bin/time -v`
    and `timeout -s KILL <timeout_s>` inside the lease.
    """
    if not is_blender_arm(arm):
        raise ValueError(f"unknown Blender arm {arm!r} (expected one of {', '.join(BLENDER_ARMS)})")
    if int(budget) < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")

    bl = blender_bin or os.environ.get("BLENDER_BIN", "blender")
    orch = orch_res_bin or os.environ.get("ORCH_RES_BIN", "orch-res")
    script = script_path or BLENDER_REDUCE_SCRIPT

    inner = [
        "/usr/bin/time",
        "-v",
        "-o",
        str(time_file),
        "timeout",
        "-s",
        "KILL",
        str(int(timeout_s)),
        bl,
        "-b",
        "--factory-startup",
        "-P",
        str(script),
        "--",
        "--arm",
        arm,
        "--input",
        str(input_mesh),
        "--output",
        str(output_mesh),
        "--budget",
        str(int(budget)),
    ]
    if use_lease:
        return [orch, "run", "blender", "--", *inner]
    return inner


def parse_blender_json(stdout: str) -> dict[str, Any] | None:
    """Extract the last `FYMESHER_BLENDER_JSON:{...}` line from Blender stdout, if any."""
    found: dict[str, Any] | None = None
    for line in stdout.splitlines():
        idx = line.find(JSON_PREFIX)
        if idx >= 0:
            raw = line[idx + len(JSON_PREFIX):].strip()
            try:
                doc = json.loads(raw)
                if isinstance(doc, dict):
                    found = doc
            except ValueError:
                pass
    return found


def _run_group_bounded(
    cmd: list[str],
    time_file: Path,
    *,
    timeout_s: int,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> ProcessResult:
    """Run `cmd` in its own process group with bounded stdout/stderr capture (no prlimit --as on Blender)."""
    _ensure_sigchld_default()
    time_file.parent.mkdir(parents=True, exist_ok=True)
    fresh(time_file)

    env = dict(os.environ)
    env.setdefault("PYTHONHASHSEED", "0")
    t0 = time.monotonic()
    r_out, w_out = os.pipe()
    r_err, w_err = os.pipe()
    os.set_blocking(r_out, False)
    os.set_blocking(r_err, False)
    out_buf = _BoundedBuf(max_output_bytes, keep_tail=False)
    err_buf = _BoundedBuf(max_output_bytes, keep_tail=True)
    proc: subprocess.Popen | None = None
    sel = selectors.DefaultSelector()
    try:
        try:
            proc = subprocess.Popen(
                cmd,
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
        _kill_group(proc)
        if proc.returncode is None:
            proc.wait()
        _drain_nonblocking(r_out, out_buf)
        _drain_nonblocking(r_err, err_buf)
    except BaseException:
        if proc is not None:
            _kill_group(proc)
        raise
    finally:
        sel.close()
        os.close(r_out)
        os.close(r_err)

    stdout = out_buf.decode()
    stderr = err_buf.decode()
    elapsed = time.monotonic() - t0
    rc = int(proc.returncode)
    wall_s, peak_kb = parse_time_v(time_file)
    if not math.isfinite(wall_s):
        wall_s = elapsed
    # `timeout -s KILL` exits 137 on timeout; classify as 124 when wall time reached timeout_s.
    if rc in (124, 137, -9) and wall_s >= timeout_s - 0.5:
        rc = 124
    return ProcessResult(
        rc=rc,
        stdout=stdout,
        stderr=stderr,
        wall_s=wall_s,
        peak_kb=peak_kb,
        cmd=cmd,
        stdout_truncated=out_buf.truncated,
        stderr_truncated=err_buf.truncated,
    )


def run_blender_arm(
    arm: str,
    input_mesh: Path,
    budget: int,
    out_root: Path,
    work_rel: tuple[str, ...],
    *,
    timeout_s: int = DEFAULT_BLENDER_TIMEOUT_S,
    blender_bin: str | None = None,
    orch_res_bin: str | None = None,
    script_path: Path | None = None,
    use_lease: bool | None = None,
    output_ext: str = ".glb",
) -> dict[str, Any]:
    """Execute one Blender `(arm, input_mesh, budget)` cell under `out_root/work_rel`.

    Same return contract as `baselines.arms.run_arm`. Never raises on arm failure.
    """
    if not is_blender_arm(arm):
        return {
            "arm": arm,
            "rc": 2,
            "status": "unknown_arm",
            "candidate": None,
            "run_json": None,
            "wall_s": math.nan,
            "peak_kb": None,
            "module_version": "",
            "error": f"unknown Blender arm {arm!r}",
        }

    ext = output_ext if output_ext.startswith(".") else f".{output_ext}"
    if ext.lower() not in (".glb", ".obj"):
        return {
            "arm": arm,
            "rc": 2,
            "status": "arm_error",
            "candidate": None,
            "run_json": None,
            "wall_s": math.nan,
            "peak_kb": None,
            "module_version": "",
            "error": f"unsupported Blender output extension {ext!r}",
        }

    work_dir = safe_file(out_root, *work_rel)
    work_dir.mkdir(parents=True, exist_ok=True)
    time_file = safe_file(out_root, *work_rel, "arm.time")
    cand_path = safe_file(out_root, *work_rel, f"candidate{ext.lower()}")
    meta_json_path = safe_file(out_root, *work_rel, "blender_run.json")
    stdout_file = safe_file(out_root, *work_rel, "arm.stdout.txt")
    stderr_file = safe_file(out_root, *work_rel, "arm.stderr.txt")
    fresh(cand_path)

    if use_lease is None:
        use_lease = os.environ.get("FYMESHER_BLENDER_NO_LEASE", "") != "1"

    eff_timeout = min(int(timeout_s), DEFAULT_BLENDER_TIMEOUT_S) if timeout_s > 0 else DEFAULT_BLENDER_TIMEOUT_S
    cmd = build_blender_command(
        arm,
        input_mesh,
        cand_path,
        int(budget),
        time_file,
        blender_bin=blender_bin,
        orch_res_bin=orch_res_bin,
        script_path=script_path,
        timeout_s=eff_timeout,
        use_lease=use_lease,
    )

    try:
        res = _run_group_bounded(cmd, time_file, timeout_s=eff_timeout)
    except OSError as exc:
        return {
            "arm": arm,
            "rc": 127,
            "status": "arm_error",
            "candidate": None,
            "run_json": None,
            "wall_s": math.nan,
            "peak_kb": None,
            "module_version": f"{arm}@unknown",
            "error": f"failed to launch Blender: {exc}",
        }

    fresh(stdout_file).write_text(res.stdout, encoding="utf-8")
    fresh(stderr_file).write_text(res.stderr, encoding="utf-8")

    payload = parse_blender_json(res.stdout)
    if payload is not None:
        fresh(meta_json_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bver = str(payload.get("blender_version") or "").strip() if payload else ""
    mod_ver = f"{arm}@blender-{bver}" if bver else arm

    status = classify_rc(res.rc)
    actual_cand: Path | None = None
    error_msg = ""

    if payload is not None and payload.get("status") == "not_applicable":
        status = "not_applicable"
        error_msg = str(payload.get("error") or "not applicable")[:300]
    elif res.rc == 0:
        if cand_path.is_file() and cand_path.stat().st_size > 0:
            actual_cand = cand_path
            status = "ok"
        else:
            status = "missing_output"
            error_msg = "Blender exited 0 without producing output mesh"
    else:
        if payload and payload.get("error"):
            error_msg = str(payload["error"])[:300]
        else:
            err_lines = [ln.strip() for ln in res.stderr.splitlines() if ln.strip()]
            error_msg = err_lines[-1][:300] if err_lines else f"exit code {res.rc}"

    return {
        "arm": arm,
        "rc": res.rc,
        "status": status,
        "candidate": str(actual_cand) if actual_cand is not None else None,
        "run_json": str(meta_json_path) if meta_json_path.is_file() else None,
        "wall_s": res.wall_s,
        "peak_kb": res.peak_kb,
        "module_version": mod_ver,
        "error": error_msg,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one headless Blender reduction arm via orch-res.")
    ap.add_argument("--arm", required=True, choices=list(BLENDER_ARMS))
    ap.add_argument("input", type=Path, help="input mesh (.obj, .glb, .gltf)")
    ap.add_argument("--out-dir", type=Path, required=True, help="safe output directory (checked by _safety.py)")
    ap.add_argument("--budget", type=int, required=True, help="target triangle budget")
    ap.add_argument("--timeout", type=int, default=DEFAULT_BLENDER_TIMEOUT_S)
    ap.add_argument("--blender", default=None)
    ap.add_argument("--ext", default=".glb", choices=[".glb", ".obj"])
    args = ap.parse_args(argv)

    try:
        out_root = check_output_dir(args.out_dir, "--out-dir")
    except UnsafeDest as exc:
        print(f"blender_arms: {exc}", file=sys.stderr)
        return 2

    res = run_blender_arm(
        args.arm,
        args.input,
        args.budget,
        out_root,
        (args.arm, f"b{args.budget}"),
        timeout_s=args.timeout,
        blender_bin=args.blender,
        output_ext=args.ext,
    )
    print(json.dumps(res, sort_keys=True))
    return 0 if res["rc"] == 0 and res["status"] == "ok" else (res["rc"] or 2)


if __name__ == "__main__":
    sys.exit(main())
