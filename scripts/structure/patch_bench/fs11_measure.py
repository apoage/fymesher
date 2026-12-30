#!/usr/bin/env python3
"""FYM-FS11 measurement: the function search WITH the patch family (`run.py --families +brep_patches`) vs WITHOUT it
(run.py terms engine default), per model and level, plus the family's own entry (run_patches.py, fixed curves).

    python3 fs11_measure.py OUT --cli FYMESHER [--only a,b] [--arms brep,default,own]

Per model and arm: run.py --levels 300,1500,6000 (timed), then per level: status, winner (from program.json's
per-region description_length rows), triangles vs budget, closed (own edge count), bench-score sil_iou_mean, share of
the feature-curve length on mesh edges (FYM-G1q counter against a fresh FS11 description of the input), seconds.
The own-entry arm writes quad share (run.py writes triangle OBJs: no quads there). One process at a time, every call
under timeout + prlimit. Rows: OUT/rows.jsonl."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "guides_quads"))
sys.path.insert(0, str(HERE.parents[0]))
import measure as MS  # noqa: E402
import models as M  # noqa: E402
from fym_io import load_any_mesh  # noqa: E402
from terms import patches as PT  # noqa: E402

LEVELS = "300,1500,6000"
CAD8 = ["f360-49896", "f360-50784", "fandisk", "rocker-arm", "t10k-cord-spool", "t10k-counter-part",
        "t10k-coverslip-holder", "t10k-violin-bracket"]
ORG4 = {"stanford-bunny": "stanford-bunny/bun_zipper.ply", "crane-spot": "crane-spot/spot_triangulated.obj",
        "crane-blub": "crane-blub/blub_triangulated.obj", "arena-spar3d-fox": "arena-spar3d-fox/a_fox.glb"}


def _lim(sec: int) -> list[str]:
    return ["timeout", "-s", "KILL", str(sec), "prlimit", "--as=8000000000"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cli", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--arms", default="brep,default,own")
    ap.add_argument("--timeout", type=int, default=2400)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rels = dict(M.CAD)
    rels.update(ORG4)
    names = [n for n in CAD8 + list(ORG4) if not a.only or n in a.only.split(",")]
    arms = a.arms.split(",")
    py = sys.executable
    for name in names:
        md = out / name
        md.mkdir(exist_ok=True)
        src = M.path(rels[name])
        inp = src
        if src.suffix.lower() not in (".obj", ".glb", ".gltf"):
            inp = md / "input.obj"
            if not inp.exists():
                Vi, Fi = load_any_mesh(src)
                PT.write_obj(inp, Vi, Fi.tolist())
        V, F = load_any_mesh(inp)
        dfile = md / "description_fs11.json"
        if not dfile.exists():
            dfile.write_text(json.dumps(PT.describe_mesh(V, F)))
        desc = json.loads(dfile.read_text())
        polys = MS.curve_polys(desc)
        for arm in arms:
            ad = md / arm
            t0 = time.time()
            if arm == "own":
                cmd = [py, str(HERE / "run_patches.py"), "--in", str(src), "--out", str(ad), "--levels", LEVELS]
            else:
                cmd = [py, str(HERE.parent / "run.py"), "--in", str(inp), "--out", str(ad), "--levels", LEVELS,
                       "--fymesher", a.cli, "--timeout", str(a.timeout - 60)]
                if arm == "brep":
                    cmd += ["--families", "+brep_patches"]
            r = subprocess.run(_lim(a.timeout) + cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
            sec = round(time.time() - t0, 1)
            (md / f"{arm}.log").write_text(r.stdout[-4000:] + "\n---\n" + r.stderr[-4000:])
            prog = {}
            if arm != "own" and (ad / "program.json").exists():
                prog = json.loads((ad / "program.json").read_text())
            own = json.loads((ad / "levels.json").read_text()) if arm == "own" and (ad / "levels.json").exists() else {}
            for b in LEVELS.split(","):
                row = {"model": name, "group": "cad" if name in CAD8 else "organic", "arm": arm, "level": int(b),
                       "rc": r.returncode, "seconds_run": sec}
                if arm == "own":
                    lr = next((x for x in own.get("levels", []) if x["level"] == b), {})
                    row.update(declined=own.get("declined"), ok=lr.get("ok"), quad_share=lr.get("quad_share"))
                    f = ad / f"level_{b}.obj"
                else:
                    lv = next((x for x in prog.get("levels") or [] if str(x.get("level")) == b), {})
                    wins = [pr.get("description_length", {}).get("winner") for pr in lv.get("per_region") or []
                            if pr.get("description_length")]
                    row.update(status=lv.get("status") or prog.get("status"), winner=wins,
                               families=[pr.get("families") for pr in lv.get("per_region") or [] if pr.get("emitted")],
                               program_tris=lv.get("program_tris"), residual_tris=lv.get("residual_tris"),
                               dl=[pr.get("description_length") for pr in lv.get("per_region") or []
                                   if pr.get("description_length")])
                    f = ad / f"level_{b}.obj"
                if f.exists():
                    st = MS.obj_stats(f)
                    row.update(st, budget_hit=st["triangles"] <= int(b), **MS.score(a.cli, inp, f),
                               **MS.curve_share(f, desc, polys))
                print(json.dumps(row), flush=True)
                with open(out / "rows.jsonl", "a") as fh:
                    fh.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
