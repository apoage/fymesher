#!/usr/bin/env python3
"""FYM-Q7f: the exit-3 cells of FYM-Q7b / FYM-Q7bv (squirrel 5000 / 20000, cleaned buddha 10000 / 50000) on the
default arm (switch off) and, where it is affordable, on main. The topology guards are default; this checks they still
remove the exit 3 with the oriented projection off.

Arms: given as name=cli pairs; `--skip main:buddha` style filters keep main's 13-minute buddha runs out.
One subprocess at a time, bounded loops, every CLI call under `timeout -s KILL` + `prlimit` (eval_q7bv.run_cli).
Usage: exit3_q7f.py --arm main=<bin> --arm default=<bin> --work <dir> --out <json> [--skip main:buddha]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quads_q7bv"))
import eval_q7bv as ev  # noqa: E402

SEEDS = [17, 42, 7]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", action="append", default=[])
    a = ap.parse_args()
    arms = dict(x.split("=", 1) for x in a.arm)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    data = json.loads(out.read_text()) if out.is_file() else {}
    any_cli = Path(next(iter(arms.values())))
    bud_raw = Path("~/.cache/fymesher-bench/raw/stanford-happy-buddha/happy_vrip.ply").expanduser()
    if not bud_raw.is_file():
        bud_raw = Path("~/.cache/fymesher-bench/converted/stanford-happy-buddha.obj").expanduser()
    bud_clean = work / "buddha_clean.glb"
    if not bud_clean.is_file():
        rc, _, err, _ = ev.run_cli(any_cli, ["clean", str(bud_raw), "-o", str(bud_clean), "--params", '{"close":"outer"}'], timeout_s=900)
        print(f"buddha clean rc={rc}", flush=True)
    cells = [
        ("squirrel", Path("~/.cache/fymesher-bench/raw/gso-squirrel/model.obj").expanduser(), [5000, 20000]),
        ("buddha", bud_clean, [10000, 50000]),
    ]
    for name, src, budgets in cells:
        V, F = ev.load_raw_exact_dedup(src)
        tmp = work / f"tmp_{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        ref = tmp / "ref.ply"
        ev.write_ascii_ply_f64(ref, V, F)
        sp, sw, st = ev.input_sharp_edge_samples(V, F, angle_deg=30.0)
        plys = {}
        for s in SEEDS:
            Vp, Fp = ev.permute_mesh(V, F, s)
            plys[s] = tmp / f"perm_{s}.ply"
            ev.write_ascii_ply_f64(plys[s], Vp, Fp)
        for b in budgets:
            for arm, cli in arms.items():
                if f"{arm}:{name}" in a.skip:
                    continue
                key = f"{name}@{b}/{arm}"
                if key in data:
                    continue
                ev.check_load()
                rec = {}
                for s in SEEDS:
                    od = tmp / f"out_{arm}_{s}"
                    rec[str(s)] = ev.eval_one_run(Path(cli), plys[s], ref, od, b, sp, sw, st, allow_open=False)
                    shutil.rmtree(od, ignore_errors=True)
                    r = rec[str(s)]
                    print(f"{key} s{s}: exit {r.get('exit')} glb_nm {r.get('glb_nm')} si {r.get('si_share')} "
                          f"vis {r.get('mean_vis')} q {r.get('quad_share')} {r.get('seconds')}s", flush=True)
                data[key] = rec
                ev.save_json(out, data)
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
