"""FYM-S1: generate -> pipeline -> evaluate for the whole test set; writes $TMPDIR/structure/summary_<tag>.json and
prints one line per mesh. Sequential (memory rule).

usage: python scripts/spikes/structure/run_all.py [--rounding 0,1,2,3,4] [--only a,b] [--no-gen] [--no-denoise] [--tag main]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
import gen_testset as G  # noqa: E402
from common import out_dir, save_obj  # noqa: E402
from evaluate import evaluate  # noqa: E402
from pipeline import CFG, analyse  # noqa: E402


def line(ev):
    c, l, p, r = ev["curves"], ev["loops"], ev["prims"], ev["residual"]
    e = ev["extrusions"]["0.05"]
    f = lambda x: "-" if x is None else f"{x:.2f}"
    return (f"{ev['name']:13s} r{ev['rounding']} F={ev['faces']:6d} | curves {c['curves']:3d}/{c['gt_creases']:2d} P={f(c.get('curves_precision'))} "
            f"R={f(c.get('curves_recall'))} rawP={f(c.get('raw_precision'))} | regions {ev['regions']:3d} loops {l['planar_loops_n']:2d} "
            f"R={f(l['planar_loops_recall'])} (reg {f(l['loops_region_recall'])} graph {f(l['loops_graph_recall'])}) P={f(l['planar_loops_precision'])} "
            f"| prims {p['det_types']} TP={p['TP']} val={p['valid']} FP={p['FP']} R={f(p['recall'])} | extr tol.05 TP={e['TP']} val={e['valid']} FP={e['FP']} "
            f"found {e['gt_found']}/{e['gt']} open={e['open_det']}(TP{e['open_TP']}) | IoU p={r['prims_only']['iou']:.2f} p+e={r['prims+extrusions']['iou']:.2f} "
            f"cov={r['prims+extrusions']['coverage']:.2f} | {ev['times']['total']:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounding", default="2")
    ap.add_argument("--only", default="")
    ap.add_argument("--no-gen", action="store_true")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--noise", type=float, default=0.002)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(G.OBJECTS)
    md, rd = out_dir("meshes"), out_dir("results")
    cfg = dict(CFG, denoise=not a.no_denoise)
    allev = []
    for r in [int(x) for x in a.rounding.split(",")]:
        for nm in names:
            stem = f"{nm}_r{r}" + ("" if a.noise == 0.002 else f"_n{a.noise}")
            if not a.no_gen or not (md / f"{stem}.obj").exists():
                V, F, gt = G.build(nm, r, noise=a.noise)
                save_obj(md / f"{stem}.obj", V, F)
                (md / f"{stem}.gt.json").write_text(json.dumps(gt))
            gt = json.loads((md / f"{stem}.gt.json").read_text())
            t0 = time.time()
            res = analyse(md / f"{stem}.obj", cfg)
            (rd / f"{stem}_{a.tag}.json").write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            ev = evaluate(res, gt)
            ev["noise"] = a.noise
            ev["denoise"] = cfg["denoise"]
            allev.append(ev)
            print(line(ev), flush=True)
    out = out_dir() / f"summary_{a.tag}.json"
    out.write_text(json.dumps(allev, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
