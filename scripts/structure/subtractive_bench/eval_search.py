"""FYM-FS7: run the function search (terms_engine.analyse: the engine's own region split + search) on GT shapes and
match the found cuts against the ground truth. One JSON row per input on stdout (and appended to --rows).

    python eval_search.py --shapes DIR --variant clean|noise|voxel [--only name,name] [--rows rows.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import terms as T  # noqa: E402
import terms_engine as TE  # noqa: E402
from fym_io import load_any_mesh  # noqa: E402
from gt_match import match  # noqa: E402


def analyse_file(path: Path, cli: str | None = None, work: Path | None = None) -> dict:
    """cli given: per-face visibility from `fymesher visibility` on the welded mesh, as run.py does (the engine's
    visible-surface weighting and hidden-component cull)."""
    V, F = load_any_mesh(path)
    t = time.time()
    vis = None
    if cli:
        import fym_io
        work.mkdir(parents=True, exist_ok=True)
        TE._save_obj(work / "welded.obj", V, F)
        vis = fym_io.visibility_scores(Path(cli), work / "welded.obj", len(F), work)
    an = TE.analyse(V, F, vis)
    secs = time.time() - t
    fams, cuts, hosts = [], [], []
    accepted = False
    for r in an["regions"]:
        if not r.get("searched"):
            continue
        prog = r["program"]
        accepted |= bool(prog.accepted)
        for term in prog.terms:
            fams.append(term.family + ("" if prog.accepted else "(rejected)"))
            if term.family == "cut" and prog.accepted:
                cuts += term.params["cuts"]
                hosts.append(term.params["host"]["family"])
    return {"accepted": accepted, "families": fams, "hosts": hosts, "cuts": cuts, "seconds": round(secs, 1),
            "explained_visible_share": round(TE.explained_visible_share(an), 4), "tris": int(len(F)),
            "math": [t["math"] for t in TE.program_view(an)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", type=Path, required=True)
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--only", default="")
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--vis-cli", default="", help="fymesher CLI: weight by per-face visibility as run.py does")
    ap.add_argument("--work", type=Path, default=Path("eval_work"))
    a = ap.parse_args()
    gt = json.loads((a.shapes / "gt.json").read_text())
    names = [n for n in sorted(gt) if not a.only or n in a.only.split(",")]
    for name in names[:40]:
        res = analyse_file(a.shapes / f"{name}_{a.variant}.obj", a.vis_cli or None, a.work / f"{name}_{a.variant}")
        m = match(gt[name], res["cuts"])
        host_ok = gt[name]["host"]["family"] in res["hosts"]
        row = {"shape": name, "variant": a.variant, "visibility": bool(a.vis_cli), **{k: v for k, v in res.items() if k != "cuts"},
               "host_gt": gt[name]["host"]["family"], "host_ok": host_ok, **m,
               "found": [{k: v for k, v in c.items() if k in ("kind", "through", "inlier", "sign")} for c in res["cuts"]]}
        line = json.dumps(row, sort_keys=True)
        print(line, flush=True)
        if a.rows:
            with open(a.rows, "a") as f:
                f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
