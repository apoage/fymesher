#!/usr/bin/env python3
"""FYM-P1 measurement: progress events of the CLI on real inputs (docs/research/PROGRESS_P1.md).

    python3 scripts/progress/measure_p1.py --cli BIN --out DIR [--main-cli BIN] [--only decimate,clean] [--sizes small]

For each command x input size: one run with `--progress FILE` and one without; reports events, the longest gap
between events (and from the last event to the exit), the ETA error at 25 / 50 / 75 % of the run (the CLI's eta_s and
the reader's smoothed one), the overhead (wall with - wall without). `--overhead N`: N alternating repeats of
decimate + quad on the medium input with / without the flag (and with `--main-cli`, main's binary) for the 1 % check.
Writes DIR/progress_p1.csv, DIR/overhead_p1.csv and the event files. One CLI run at a time, each under
`timeout -s KILL 900 prlimit --as=12000000000`.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = Path.home() / ".cache" / "fymesher-bench" / "converted"
# public models (Stanford 3D scanning repository; Thingi10k): 9,970 / 345,944 / 1,087,716 triangles
SIZES = {
    "small": BENCH / "t10k-136023-violin-bracket.obj",
    "medium": BENCH / "stanford-armadillo.obj",
    "large": BENCH / "stanford-happy-buddha.obj",
}
FACES = {"small": 9970, "medium": 345944, "large": 1087716}
# remesh refuses non-manifold input (happy-buddha has 32 such edges): its large input is the dragon (871,306 tris)
REMESH_LARGE = BENCH / "stanford-dragon.obj"


def _reader():
    spec = importlib.util.spec_from_file_location("fymesher_progress_reader", HERE / "reader.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["fymesher_progress_reader"] = m
    spec.loader.exec_module(m)
    return m


R = _reader()


def commands(size: str, inp: Path, out: Path) -> dict[str, list[str]]:
    f = FACES[size]
    return {
        "decimate": ["decimate", str(inp), "-o", str(out / "dec.obj"), "--target-faces", str(max(f // 10, 500))],
        "clean": ["clean", str(inp), "-o", str(out / "clean.obj"), "--allow-open"],
        "remesh": ["remesh", str(REMESH_LARGE if size == "large" else inp), "-o", str(out / "remesh.obj"), "--target-faces", str(min(max(f // 10, 2000), 50000)),
                   "--allow-open"],
        "voxel": ["voxel", str(inp), "-o", str(out / "voxel.obj"), "--faces", str(min(max(f // 10, 2000), 50000)), "--allow-open"],
        "uv": ["uv", str(inp), "-o", str(out / "uv.obj"), "--allow-open"],
        "quad": ["quad", str(inp), "--out", str(out / "quad"), "--budgets", "5000", "--allow-open"],
    }


def run(cli: str, args: list[str], timeout: int = 900) -> tuple[int, float, str]:
    cmd = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000", cli] + args
    t0 = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
    return p.returncode, time.monotonic() - t0, p.stderr[-400:]


def clear(out: Path) -> None:
    import shutil
    for p in out.iterdir():
        if p.name.endswith(".jsonl"):
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def eta_errors(evs: list[dict], wall: float) -> dict[str, object]:
    """ETA error at 25 / 50 / 75 % of the run: (eta - actual remaining) / total, from the last event before that time."""
    res: dict[str, object] = {}
    if not evs:
        return res
    total = max(float(evs[-1]["t"]), 1e-9)
    st = R.ProgressState()
    fed = 0
    for p in (25, 50, 75):
        tp = total * p / 100
        last = None
        while fed < len(evs) and float(evs[fed]["t"]) <= tp:
            st.feed(evs[fed])
            last = evs[fed]
            fed += 1
        last = last or (evs[fed - 1] if fed else None)
        if last is None:
            continue
        actual = total - float(last["t"])
        e = last.get("eta_s")
        res[f"eta_err_{p}"] = None if e is None else round((float(e) - actual) / total, 3)
        res[f"eta_smooth_err_{p}"] = None if st.eta_s is None else round((st.eta_s - actual) / total, 3)
    return res


def measure(cli: str, out_root: Path, only: list[str], sizes: list[str]) -> list[dict]:
    rows = []
    for size in sizes:
        inp = SIZES[size]
        for name, args in commands(size, inp, out_root / "o").items():
            if only and name not in only:
                continue
            o = out_root / "o"
            o.mkdir(parents=True, exist_ok=True)
            clear(o)
            ev = out_root / f"ev_{name}_{size}.jsonl"
            rc1, w1, err1 = run(cli, args + ["--progress", str(ev)])
            clear(o)
            rc0, w0, _ = run(cli, args)
            clear(o)
            evs = [e for e in (R.parse_line(x) for x in ev.read_text().splitlines()) if e] if ev.exists() else []
            ts = [float(e["t"]) for e in evs]
            gaps = [b - a for a, b in zip(ts, ts[1:])]
            win = max((sum(1 for u in ts[k:] if u < t + 1.0) for k, t in enumerate(ts)), default=0)
            row = {"cmd": name, "size": size, "faces_in": FACES[size], "rc_with": rc1, "rc_without": rc0,
                   "wall_with_s": round(w1, 3), "wall_without_s": round(w0, 3), "overhead_s": round(w1 - w0, 3),
                   "events": len(evs), "max_events_per_1s": win,
                   "longest_gap_s": round(max(gaps), 3) if gaps else None,
                   "first_event_t": ts[0] if ts else None, "last_event": evs[-1]["event"] if evs else None,
                   "stages": len({e["stage"] for e in evs}),
                   "null_fraction_share": round(sum(1 for e in evs if e["fraction"] is None) / max(len(evs), 1), 3)}
            row.update(eta_errors(evs, w1))
            if rc1 not in (0, 3):
                row["error"] = err1.strip().splitlines()[-1] if err1.strip() else ""
            print(json.dumps(row), flush=True)
            rows.append(row)
    return rows


def overhead(cli: str, main_cli: str | None, out_root: Path, n: int) -> list[dict]:
    o = out_root / "oh"
    o.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("decimate", "quad"):
        args = commands("medium", SIZES["medium"], o)[name]
        arms = {"branch_no_flag": (cli, []), "branch_flag": (cli, ["--progress", str(o / "ev.jsonl")])}
        if main_cli:
            arms["main"] = (main_cli, [])
        walls: dict[str, list[float]] = {k: [] for k in arms}
        for _ in range(n):
            for k, (b, extra) in arms.items():
                clear(o)
                rc, w, err = run(b, args + extra)
                if rc not in (0, 3, 4):  # FYM-BH1 / BH1v: 4 = written over budget, the wall time is still valid
                    raise SystemExit(f"{name} {k}: rc {rc}: {err}")
                walls[k].append(w)
        clear(o)
        for k, ws in walls.items():
            rows.append({"cmd": name, "arm": k, "runs": len(ws), "median_s": round(statistics.median(ws), 3),
                         "min_s": round(min(ws), 3), "walls": " ".join(f"{w:.3f}" for w in ws)})
            print(json.dumps(rows[-1]), flush=True)
    return rows


# (command, size, stage to wait for): SIGTERM 0.5 s after that stage starts
CANCEL_CASES = [("decimate", "large", "decimate"), ("clean", "large", "clean"), ("remesh", "large", "remesh"),
                ("voxel", "large", "voxelize"), ("uv", "large", "uv.param"), ("uv", "large", "uv.pack"),
                ("quad", "large", "decimate"), ("quad", "large", "integer"), ("quad", "large", "lod_reduce"),
                ("decimate", "large", "load")]


def cancel_latency(cli: str, out_root: Path) -> list[dict]:
    import signal
    rows = []
    for name, size, stage in CANCEL_CASES:
        o = out_root / "c"
        o.mkdir(parents=True, exist_ok=True)
        clear(o)
        tmp = out_root / "c_tmp"
        tmp.mkdir(exist_ok=True)
        ev = out_root / f"cancel_{name}_{stage}.jsonl"
        args = commands(size, SIZES[size], o)[name] + ["--progress", str(ev)]
        p = subprocess.Popen([cli] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             env=dict(os.environ, TMPDIR=str(tmp)))
        t_start, hit = time.monotonic(), None
        while p.poll() is None and time.monotonic() - t_start < 600:
            evs = [e for e in (R.parse_line(x) for x in ev.read_text().splitlines()) if e] if ev.exists() else []
            if any(e["stage"] == stage for e in evs):
                hit = time.monotonic()
                break
            time.sleep(0.02)
        row: dict = {"cmd": name, "size": size, "stage": stage}
        if hit is None:
            p.kill()
            p.wait()
            row["result"] = "stage not reached" if p.returncode is not None else "timeout"
        else:
            time.sleep(0.5)
            if p.poll() is not None:
                row["result"] = "finished before the signal"
            else:
                t0 = time.monotonic()
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                dt = time.monotonic() - t0
                evs = [e for e in (R.parse_line(x) for x in ev.read_text().splitlines()) if e]
                last = evs[-1] if evs else {}
                row.update(result="ok" if p.returncode == 130 else f"exit {p.returncode}", exit=p.returncode,
                           latency_s=round(dt, 3), via=last.get("via"), stopped_in=last.get("stage"),
                           outputs_left=len(list(o.iterdir())), temp_left=len(list(tmp.iterdir())))
        print(json.dumps(row), flush=True)
        rows.append(row)
        clear(o)
    return rows


def write_csv(p: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--main-cli", default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", default="")
    ap.add_argument("--sizes", default="small,medium,large")
    ap.add_argument("--overhead", type=int, default=0)
    ap.add_argument("--cancel", action="store_true", help="cancel latency table instead of the event table")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    only = [x for x in a.only.split(",") if x]
    if a.cancel:
        write_csv(a.out / "cancel_p1.csv", cancel_latency(a.cli, a.out))
        return 0
    if a.overhead:
        write_csv(a.out / "overhead_p1.csv", overhead(a.cli, a.main_cli, a.out, a.overhead))
        return 0
    write_csv(a.out / "progress_p1.csv", measure(a.cli, a.out, only, [s for s in a.sizes.split(",") if s]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
