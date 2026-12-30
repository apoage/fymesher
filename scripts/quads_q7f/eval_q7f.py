#!/usr/bin/env python3
"""FYM-Q7f: both arms of the `extract.oriented_projection` switch on nested-shell cases.

Arms: `main` (main's release CLI), `default` (this branch, no params = switch off), `switch` (this branch with
`--params '{"extract":{"oriented_projection":true}}'`). Cells: the FYM-Q7 complaint inputs (scan bust, generated
sweatshirt) and the FYM-Q7bv open-foliage cell, at the budgets FYM-Q7 used, `--allow-open` (as FYM-Q7 ran them), the
unpermuted input plus the renumbering seeds of FYM-Q7bv. Metrics come from FYM-Q7bv's `eval_one_run` (same commands).

One subprocess at a time, bounded loops, every CLI call under `timeout -s KILL` + `prlimit` (eval_q7bv.run_cli).
Usage: eval_q7f.py --main-cli <bin> --branch-cli <bin> --work <dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quads_q7bv"))
import eval_q7bv as ev  # noqa: E402

SWITCH_ON = '{"extract":{"oriented_projection":true}}'
CELLS = [
    ("si-helen-keller-bust", "~/.cache/fymesher-bench/raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb", [2500, 10000]),
    ("arena-trellis-sweatshirt", "~/.cache/fymesher-bench/raw/arena-trellis-sweatshirt/a_sweatshirt.glb", [2500, 10000]),
    ("ph-anthurium-botany-01", None, [1500]),
]
SEEDS = [17, 42, 7]


def switch_wrapper(branch_cli: Path, work: Path) -> Path:
    """A wrapper CLI that adds the switch to `quad` calls only (diagnose / bench-score unchanged)."""
    w = work / "fymesher-switch-on"
    w.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = quad ]; then exec "{branch_cli}" "$@" --params \'{SWITCH_ON}\'; fi\n'
        f'exec "{branch_cli}" "$@"\n'
    )
    w.chmod(w.stat().st_mode | stat.S_IXUSR)
    return w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-cli", required=True)
    ap.add_argument("--branch-cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    arms = {"main": Path(a.main_cli), "default": Path(a.branch_cli), "switch": switch_wrapper(Path(a.branch_cli), work)}
    prereg = json.loads(ev.PREREG_PATH.read_text(encoding="utf-8"))
    paths = {m["id"]: m["path"] for m in prereg["models"]}
    out = Path(a.out)
    data = json.loads(out.read_text()) if out.is_file() else {}
    for mid, path, budgets in CELLS:
        src = Path(path or paths[mid]).expanduser()
        V, F = ev.load_raw_exact_dedup(src)
        tmp = work / "tmp_model"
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
            key = f"{mid}@{b}"
            if key in data:
                continue
            ev.check_load()
            rec = {}
            for arm, cli in arms.items():
                rec[arm] = {}
                for s in SEEDS:
                    od = tmp / f"out_{arm}_{s}"
                    rec[arm][str(s)] = ev.eval_one_run(cli, plys[s], ref, od, b, sp, sw, st, allow_open=True)
                    shutil.rmtree(od, ignore_errors=True)
                    r = rec[arm][str(s)]
                    print(f"{key} {arm} s{s}: exit {r.get('exit')} si {r.get('si_share')} vis {r.get('mean_vis')} "
                          f"q {r.get('quad_share')} {r.get('seconds')}s", flush=True)
            data[key] = rec
            ev.save_json(out, data)
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    raise SystemExit(main())
