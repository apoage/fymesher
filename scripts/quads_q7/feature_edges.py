#!/usr/bin/env python3
"""FYM-Q7 item 5: share of the input's feature-curve length that lies on output mesh edges ("eoc", the FS10 / FYM-G1q
counter of scripts/structure/patch_bench/measure.py), per quad pipeline STAGE, for `fymesher quad` vs `decimate`.

    python3 scripts/quads_q7/feature_edges.py --cli FYMESHER --desc-root DIR --out DIR [--budgets 1500,5000]
        [--models fandisk,rocker-arm] [--guides]

--desc-root holds <model>/description.json from `patch_bench/run_patches.py --in <model> --out <desc-root>/<model>`
(rocker-arm is declined by the family, its description is written all the same). Stage outputs come from the quad
pipeline's FYM_DEBUG_STAGES dumps (s1_extract, s2_cleanup, s4_lod0_reduce, s5_lod0_refit, s6_lod0_final). One CLI
process at a time, each under timeout + prlimit. Writes OUT/rows.json and prints a markdown table.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PB = HERE.parent / "structure" / "patch_bench"
sys.path.insert(0, str(PB))
sys.path.insert(0, str(HERE.parent / "guides_quads"))
sys.path.insert(0, str(HERE.parent / "structure"))
import measure as MS  # noqa: E402
import models as M  # noqa: E402

LIM = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]
STAGES = ["s1_extract", "s2_cleanup", "s4_lod0_reduce", "s5_lod0_refit", "s6_lod0_final"]


def run(cmd: list, env: dict | None = None) -> int:
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run(LIM + [str(c) for c in cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=e)
    return r.returncode


def tris(path: Path) -> int:
    n = 0
    for line in open(path):
        if line.startswith("f "):
            n += len(line.split()) - 3
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--desc-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budgets", default="1500,5000")
    ap.add_argument("--models", default="fandisk,rocker-arm")
    ap.add_argument("--params", default=None, help="--params JSON passed to quad")
    ap.add_argument("--guides", action="store_true", help="also quad --guides <desc-root>/<model>/guides_<b>.json")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rel = dict(M.CAD + M.ORGANIC)
    rows = []
    for model in a.models.split(","):
        inp = M.path(rel[model])
        desc = json.loads((Path(a.desc_root) / model / "description.json").read_text())
        polys = MS.curve_polys(desc)
        for b in [int(x) for x in a.budgets.split(",")]:
            d = out / f"{model}_{b}"
            st = d / "stages"
            cmd = [a.cli, "quad", inp, "--out", d / "quad", "--budgets", b, "--allow-open"]
            if a.params:
                cmd += ["--params", a.params]
            rc = run(cmd, {"FYM_DEBUG_STAGES": str(st)})
            row = {"model": model, "budget": b, "quad_rc": rc}
            for s in STAGES:
                f = st / f"{s}.obj"
                if f.exists():
                    row[s] = MS.curve_share(f, desc, polys)["edges_on_curves"]
            fq = d / "quad" / "lod0_quads_v01.obj"
            if fq.exists():
                row["quad_tris"] = tris(fq)
                row["quad"] = MS.curve_share(fq, desc, polys)["edges_on_curves"]
                fd = d / "decimate.obj"
                run([a.cli, "decimate", inp, "-o", fd, "--target-faces", row["quad_tris"]])
                if fd.exists():
                    row["decimate"] = MS.curve_share(fd, desc, polys)["edges_on_curves"]
            g = Path(a.desc_root) / model / f"guides_{b}.json"
            if a.guides and g.exists():
                rcg = run([a.cli, "quad", inp, "--out", d / "quad_guides", "--budgets", b, "--allow-open", "--guides", g])
                fg = d / "quad_guides" / "lod0_quads_v01.obj"
                row["guides_rc"] = rcg
                if fg.exists():
                    row["quad_guides"] = MS.curve_share(fg, desc, polys)["edges_on_curves"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=1))
    cols = STAGES + ["quad", "quad_tris", "decimate", "quad_guides"]
    print("| model | budget | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for r in rows:
        print(f"| {r['model']} | {r['budget']} | " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
