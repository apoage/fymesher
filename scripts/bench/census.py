#!/usr/bin/env python3
"""Census + robustness sweep of the benchmark set: `fymesher info` and `fymesher visibility` on every model.

Sequential, one process at a time. Models with at most --full-max-tris triangles (manifest `tris`, default 2 M): info
and visibility, each under `timeout 600 prlimit --as=12000000000`. Larger ones: info only, under
`orch-res run heavy -- timeout 1800 prlimit --as=24000000000` (the heavy lease; --no-lease drops the orch-res
prefix). Wall time and peak RSS come from /usr/bin/time (-f %e %M) around the whole wrapper chain.

Every non-zero exit (2 = clean CLI error, 101 = panic, 124 = timeout, 137 / -9 = killed, e.g. by the address-space
cap), unparsable JSON, or a suspicious number is listed in the `flags` column; flags are the FINDINGS of the sweep.
Raw JSON outputs go to <raw-dir>/<id>.info.json / .visibility.json (default <dest>/census_raw or
<dest>/private/census_raw for --private-only).

Output safety (FYM-B0r): the bench directory and the raw-output directory pass fetch_models.check_dest (not in a git
work tree, not on a mounted drive, not under a local source's directory) and every raw file name goes through
fetch_models.safe_target; the --out CSV may be in the repo (the census CSV is committed) but not on a mounted drive,
and a symlinked --out that leaves its directory is refused.

Usage: census.py --out CSV [--private] [--private-only] [--class C] [--id ID ...] [--bin FYMESHER] [--resume]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_models as fm  # noqa: E402

# path: relative to the bench directory
COLS = ["id", "class", "tris", "faces", "vertices", "components", "boundary_edges", "nonmanifold_edges",
        "degenerate_faces", "inconsistent_edges", "closed_manifold", "hidden0_faces", "hidden0_count_share",
        "hidden0_area_share", "inner_only_area_share", "load_ok", "error", "info_rc", "info_wall_s",
        "info_peak_rss_mb", "vis_rc", "vis_wall_s", "vis_peak_rss_mb", "flags", "path"]


def run(cmd: list[str], tfile: Path) -> tuple[int, str, str, float, float]:
    full = ["/usr/bin/time", "-f", "%e %M", "-o", str(tfile)] + cmd
    t0 = time.time()
    p = subprocess.run(full, capture_output=True, text=True, errors="replace")
    wall = time.time() - t0
    rss = math.nan
    try:
        parts = tfile.read_text().strip().splitlines()[-1].split()
        wall, rss = float(parts[0]), int(parts[1]) / 1024
    except (OSError, IndexError, ValueError):
        pass
    return p.returncode, p.stdout, p.stderr, wall, rss


def rc_flag(rc: int, what: str) -> str | None:
    return {0: None, 2: f"{what}:clean-error", 101: f"{what}:PANIC", 124: f"{what}:TIMEOUT",
            137: f"{what}:KILLED", -9: f"{what}:KILLED", 134: f"{what}:ABORT", 139: f"{what}:SEGV"}.get(
        rc, f"{what}:rc={rc}")


def last_line(s: str) -> str:
    lines = [ln for ln in s.strip().splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


def census_one(m: dict, path: Path, a, raw_dir: Path, dest: Path) -> dict:
    row = {k: "" for k in COLS}
    rel = path.relative_to(dest) if path.is_relative_to(dest) else path
    row.update(id=m["id"], **{"class": ";".join(m["classes"])}, tris=m.get("tris") or "", path=str(rel))
    flags = []
    if not path.exists():
        row.update(load_ok="no", error="file missing (not fetched / not converted)", flags="MISSING")
        return row
    tris = m.get("tris") or 0
    full = tris <= a.full_max_tris
    if full:
        wrap = ["timeout", "600", "prlimit", "--as=12000000000"]
    else:
        wrap = ([] if a.no_lease else ["orch-res", "run", "heavy", "--"]) + ["timeout", "1800", "prlimit",
                                                                             "--as=24000000000"]
    tfile = fm.safe_target(raw_dir, f"{m['id']}.time")
    rc, out, err, wall, rss = run(wrap + [a.bin, "info", str(path)], tfile)
    row.update(info_rc=rc, info_wall_s=f"{wall:.2f}", info_peak_rss_mb=f"{rss:.0f}")
    fm.safe_target(raw_dir, f"{m['id']}.info.json").write_text(out or json.dumps({"stderr": err[-4000:]}))
    f = rc_flag(rc, "info")
    if f:
        flags.append(f)
        row.update(load_ok="no", error=last_line(err))
    else:
        try:
            d = json.loads(out)
            t = d["topology"]
            row.update(faces=t["faces"], vertices=t["vertices"], components=t["components"],
                       boundary_edges=t["boundary_edges"], nonmanifold_edges=t["nonmanifold_edges"],
                       degenerate_faces=t["degenerate_faces"], inconsistent_edges=t["inconsistent_edges"],
                       closed_manifold=t["closed_manifold"], load_ok="yes")
            if tris and t["faces"] != tris:
                flags.append(f"faces {t['faces']} != manifest tris {tris}")
            if t["faces"] == 0:
                flags.append("info: 0 faces")
            for k in ("area", "bbox_diag"):
                v = d.get(k)
                if v is None or not math.isfinite(v) or v <= 0:
                    flags.append(f"info: {k}={v}")
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            flags.append(f"info: bad JSON ({e})")
            row.update(load_ok="no", error="unparsable info output")
    if full and row["load_ok"] == "yes":
        rc, out, err, wall, rss = run(wrap + [a.bin, "visibility", str(path)], tfile)
        row.update(vis_rc=rc, vis_wall_s=f"{wall:.2f}", vis_peak_rss_mb=f"{rss:.0f}")
        fm.safe_target(raw_dir, f"{m['id']}.visibility.json").write_text(out or json.dumps({"stderr": err[-4000:]}))
        f = rc_flag(rc, "visibility")
        if f:
            flags.append(f)
            row["error"] = last_line(err)
        else:
            try:
                d = json.loads(out)
                hs = d["hidden_share"]
                h0 = next(h for h in hs["hidden"] if h["rule"] == "score == 0")
                row.update(hidden0_faces=h0["faces"], hidden0_count_share=f"{h0['count_share']:.4f}",
                           hidden0_area_share=f"{h0['area_share']:.4f}",
                           inner_only_area_share=f"{hs['inner_only']['area_share']:.4f}")
                for k in ("count_share", "area_share"):
                    v = h0[k]
                    if not (0.0 <= v <= 1.0) or not math.isfinite(v):
                        flags.append(f"visibility: {k}={v}")
                if d["faces"] != row["faces"]:
                    flags.append(f"visibility faces {d['faces']} != info faces {row['faces']}")
            except (json.JSONDecodeError, KeyError, TypeError, StopIteration) as e:
                flags.append(f"visibility: bad JSON ({e})")
    elif not full:
        row["vis_rc"] = "skipped (> full-max-tris)"
    row["flags"] = " | ".join(flags)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dest", type=Path, default=None)
    ap.add_argument("--private", action="store_true", help="include the private set")
    ap.add_argument("--private-only", action="store_true", help="only the private set (implies --private)")
    ap.add_argument("--class", dest="cls")
    ap.add_argument("--id", dest="ids", nargs="+")
    ap.add_argument("--bin", default=os.environ.get("FYMESHER_BIN", "fymesher"))
    ap.add_argument("--full-max-tris", type=int, default=2_000_000)
    ap.add_argument("--no-lease", action="store_true", help="large models without the orch-res heavy lease")
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", help="keep rows already in --out and skip their ids")
    a = ap.parse_args()
    try:
        dest = fm.check_dest(a.dest or fm.default_dest(), what="bench directory")
        doc = fm.load_manifest(fm.MANIFEST)
        models = [] if a.private_only else list(doc["models"])
        if a.private or a.private_only:
            models += [dict(m, private=True) for m in
                       fm.load_manifest(dest / "private" / "models.local.json", allow_file=True)["models"]]
        sources = fm.source_dirs(models)
        fm.check_dest(dest, sources, "bench directory")
        sel = fm.select(models, a)
        raw_dir = fm.check_dest(a.raw_dir or (dest / "private" / "census_raw" if a.private_only
                                              else dest / "census_raw"), sources, "--raw-dir")
        out_dir = fm.check_dest(a.out.expanduser().parent, sources, "--out directory", allow_git=True)
        out = fm.safe_target(out_dir, a.out.name, allow_git=True)
        fm.protect_sources(sources)
    except fm.FetchError as e:
        print(f"census: {e}", file=sys.stderr)
        return 2
    raw_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if a.resume and out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            done = {r["id"]: r for r in csv.DictReader(f) if r["flags"] != "MISSING"}
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, m in enumerate(sel, 1):
        if m["id"] in done:
            rows.append(done[m["id"]])
            continue
        path = fm.load_path(dest, m)
        print(f"[{i}/{len(sel)}] {m['id']} ({m.get('tris')} tris)", file=sys.stderr, flush=True)
        r = census_one(m, path, a, raw_dir, dest)
        if r["flags"]:
            print(f"  FLAGS: {r['flags']}", file=sys.stderr, flush=True)
        rows.append(r)
        with open(out, "w", newline="", encoding="utf-8") as f:  # rewrite after every model: resumable
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
    print(f"census: {len(rows)} rows -> {out}; flagged {sum(1 for r in rows if r['flags'])}", file=sys.stderr)
    print("command wrapper: " + shlex.join(["timeout", "600", "prlimit", "--as=12000000000", a.bin, "info|visibility",
                                            "<path>"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
