#!/usr/bin/env python3
"""FYM-FS10: run_patches.py over the fixed bench list (models.py), one model at a time, each under a hard timeout
and an address-space limit. Usage: run_all.py OUT_DIR [--only name,name] [--organic]"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import models as M  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    only = set(x for x in a.only.split(",") if x)
    rows = []
    for name, rel in M.CAD + M.ORGANIC:          # fixed, bounded list
        if only and name not in only:
            continue
        od = Path(a.out) / name
        t0 = time.time()
        cmd = ["timeout", "-s", "KILL", str(a.timeout), "prlimit", "--as=8000000000", sys.executable,
               str(HERE / "run_patches.py"), "--in", str(M.path(rel)), "--out", str(od), "--force",
               "--levels", ",".join(map(str, M.LEVELS))]
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        row = {"model": name, "rc": r.returncode, "seconds": round(time.time() - t0, 1)}
        if r.returncode != 0:
            row["stderr"] = r.stderr[-400:]
        rows.append(row)
        print(json.dumps(row), flush=True)
    (Path(a.out) / "run_all.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
