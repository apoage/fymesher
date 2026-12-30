#!/usr/bin/env python3
"""A fake fymesher CLI for the reader / wrapper tests: `fake_cli.py [--progress T] <cmd> [--n N] [--dt S] [--fail]`.

Writes the protocol's events (start, progress with a known fraction, heartbeat-free) to --progress or
$FYMESHER_PROGRESS (stderr | fd:N | append:PATH | PATH), one JSON result on stdout, exit 0 (or 2 with --fail)."""
from __future__ import annotations

import json
import os
import sys
import time


def main(argv: list[str]) -> int:
    target = os.environ.get("FYMESHER_PROGRESS")
    args: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--progress":
            target = argv[i + 1]
            i += 2
            continue
        args.append(argv[i])
        i += 1
    cmd = args[0] if args else "fake"
    n = int(args[args.index("--n") + 1]) if "--n" in args else 5
    dt = float(args[args.index("--dt") + 1]) if "--dt" in args else 0.12
    fail = "--fail" in args
    sink = None
    if target:
        if target == "stderr":
            sink = sys.stderr
        elif target.startswith("fd:") or target.isdigit():
            sink = os.fdopen(int(target.split(":")[-1]), "w")
        elif target.startswith("append:"):
            sink = open(target[7:], "a")
        else:
            sink = open(target, "w")
    t0 = time.monotonic()

    def ev(kind: str, k: int, **extra) -> None:
        if sink is None:
            return
        frac = k / n
        e = {"event": kind, "t": round(time.monotonic() - t0, 3), "cmd": cmd, "stage": "work", "stage_index": 0,
             "stage_count": 1, "fraction": frac, "overall": frac, "eta_s": None, "detail": {"done": k, "total": n}}
        e.update(extra)
        sink.write(json.dumps(e) + "\n")
        sink.flush()

    ev("start", 0)
    for k in range(1, n + 1):
        time.sleep(dt)
        ev("progress", k)
    if fail:
        ev("error", n, exit_code=2, reason="fake failure")
        print(json.dumps({"error": "fake failure"}))
        return 2
    ev("done", n, exit_code=0)
    print(json.dumps({"ok": True, "cmd": cmd}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
