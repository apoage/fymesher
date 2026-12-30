"""FYM-S1b driver: for every mesh with an S1 result (run_all.py --tag s1b), run the program search (lambda x beam sweep),
the curve terms, the guide export and `fymesher validate-guides`; write $TMPDIR/structure/summary_s1b_<tag>.json.
Sequential (memory rule). Meshes / S1 results come from $TMPDIR/structure/{meshes,results}.

usage: python scripts/spikes/structure/run_s1b.py [--rounding 0,1,2,3,4] [--noise 0.002] [--only a,b] [--exhaustive-r 2]
         [--cell-vox 2] [--tag main]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
import gen_testset as G  # noqa: E402
from common import find_cli, out_dir  # noqa: E402
from curve_terms import analyse_curves, export_guides  # noqa: E402
from program_search import analyse_program  # noqa: E402

ser = lambda o: o.tolist() if hasattr(o, "tolist") else float(o)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rounding", default="0,1,2,3,4")
    ap.add_argument("--noise", type=float, default=0.002)
    ap.add_argument("--only", default="")
    ap.add_argument("--exhaustive-r", type=int, default=-1, help="rounding level at which to also run the exhaustive k<=3 search")
    ap.add_argument("--exhaustive-max-hyp", type=int, default=60)
    ap.add_argument("--cell-vox", type=float, default=2.0)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--no-curves", action="store_true")
    ap.add_argument("--no-curve-profiles", action="store_true")
    ap.add_argument("--no-hidden", action="store_true")
    ap.add_argument("--reuse-prog", action="store_true", help="reuse programs_<tag>/<stem>_prog.json (curve / guide pass only)")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    md, rd = out_dir("meshes"), out_dir("results")
    pd, cd, gd = out_dir(f"programs_{a.tag}"), out_dir(f"curves_{a.tag}"), out_dir(f"guides_{a.tag}")
    cli = find_cli()
    names = a.only.split(",") if a.only else list(G.OBJECTS)
    rows = []
    for r in [int(x) for x in a.rounding.split(",")]:
        for nm in names:
            stem = f"{nm}_r{r}" + ("" if a.noise == 0.002 else f"_n{a.noise}")
            rp = rd / f"{stem}_s1b.json"
            if not rp.exists():
                print(f"{stem}: no S1 result, skipped", flush=True)
                continue
            res = json.loads(rp.read_text())
            gt = json.loads((md / f"{stem}.gt.json").read_text())
            t0 = time.time()
            pf = pd / f"{stem}_prog.json"
            if a.reuse_prog and pf.exists():
                prog = json.loads(pf.read_text())
            else:
                prog = analyse_program(md / f"{stem}.obj", res, gt, cell_vox=a.cell_vox, refine=not a.no_refine,
                                       curve_profiles=not a.no_curve_profiles, hidden=not a.no_hidden)
            if r == a.exhaustive_r and prog["n_hyp"] <= a.exhaustive_max_hyp and "exhaustive" not in prog:
                prog["exhaustive"] = exhaustive_for(md / f"{stem}.obj", res, a.cell_vox, not a.no_refine, not a.no_curve_profiles)
            (pd / f"{stem}_prog.json").write_text(json.dumps(prog, default=ser))
            cv = analyse_curves(res, prog, gt) if not a.no_curves else {"curves": [], "loops": [], "skipped_short_curves": 0}
            (cd / f"{stem}_curves.json").write_text(json.dumps(cv, default=ser))
            gpath = gd / f"{stem}_guides.json"
            gpath.write_text(json.dumps(export_guides(cv, stem, 2 * res["h"]), default=ser))
            v = subprocess.run([str(cli), "validate-guides", str(gpath)], capture_output=True, text=True)
            row = {"name": nm, "rounding": r, "noise": a.noise, "stem": stem, "s1_times": res["times"], "prog": {k: prog[k] for k in (
                "h", "cell", "grid", "n_cells", "target_cells", "n_hyp_raw", "n_hyp", "hyps", "searches", "program", "residual", "accepted_terms",
                "residual_accepted", "times", "eval",
                "eval_by_search") if k in prog}, "exhaustive": prog.get("exhaustive"),
                "curves": [{k: c.get(k) for k in ("id", "closed", "n", "length", "choice", "params", "p95_vox", "expect", "cands")} for c in cv["curves"]],
                "loops": [{k: c.get(k) for k in ("id", "choice", "params", "p95_vox", "expect", "gt_kind", "from_term", "outline", "on_term", "cands", "kind")} for c in cv["loops"]],
                "skipped_short_curves": cv["skipped_short_curves"], "validate_exit": v.returncode, "validate": v.stdout.strip()[-400:],
                "time": time.time() - t0}
            for p in row["prog"]["program"]:
                p.pop("spec", None)
            rows.append(row)
            e = prog.get("eval", {})
            print(f"{stem:22s} hyp {prog['n_hyp']:3d} prog [{', '.join(p['op'] + ' ' + p['src'] for p in prog['program'])}] "
                  f"k {e.get('k_found')}/{e.get('k_gt')} match {e.get('n_matched')} resid {prog['residual']['to_voxels_frac']:.3f} "
                  f"validate {v.returncode} {row['time']:.1f}s", flush=True)
    out = out_dir() / f"summary_s1b_{a.tag}.json"
    out.write_text(json.dumps(rows, default=ser))
    print("wrote", out)


def exhaustive_for(mesh, res, cell_vox, refine, curve_profiles):
    """Re-run the hypothesis stage and the exhaustive k<=3 search (cost study, lambda default)."""
    import numpy as np
    from common import load_obj
    from program_search import LAMBDA_DEFAULT, Grid, exhaustive, generate, occupancy, pack, refine_profile, voxelize_winding
    V, F = load_obj(mesh)
    h = float(np.median(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)))
    cell = cell_vox * h
    g = Grid(V, cell)
    T = voxelize_winding(V, F, g) > 0.5
    occs = []
    for hy in generate(res, np.array([V.min(0), V.max(0)]), h, curve_profiles=curve_profiles):
        if refine and hy["spec"]["type"] == "extrusion":
            hy["spec"], _ = refine_profile(hy["spec"], g, T, h, cell)
        o = occupancy(hy["spec"], g.P, cell)
        if o.sum() < 8 or any((o & q).sum() >= 0.98 * (o | q).sum() for q in occs):
            continue
        occs.append(o)
    out = {"n_hyp": len(occs)}
    for k in (1, 2, 3):
        out[f"k{k}"] = exhaustive([pack(o) for o in occs], pack(T), int(T.sum()), LAMBDA_DEFAULT, k)
    return out


if __name__ == "__main__":
    main()
