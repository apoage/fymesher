"""FYM-S1: turn $TMPDIR/structure/summary_*.json into the markdown tables of docs/research/STRUCTURE_SPIKE_v01.md.

usage: python scripts/spikes/structure/report.py [--main main] [--out $TMPDIR/structure/tables.md]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
from common import out_dir  # noqa: E402

TOLS = ("0.01", "0.02", "0.03", "0.05", "0.08", "0.12")


def f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f"{x:.{nd}f}"


def per_object(S, r):
    rows = [e for e in S if e["rounding"] == r]
    out = [f"| object | curves det/GT | curve P / R | raw-CLI P / R | regions | planar loops | loop R (region / graph / all) | loop P | junction loops | prims det (TP/valid/FP) | prim R | extr. found/GT (TP/valid/FP) @tol .05 | depth err vox | open sweeps (TP) | IoU prims / +extr | coverage | s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in rows:
        c, l, p, x, r_ = e["curves"], e["loops"], e["prims"], e["extrusions"]["0.05"], e["residual"]
        de = x["depth_err_vox"]
        out.append(
            f"| {e['name']} | {c['curves']}/{c['gt_creases']} | {f(c.get('curves_precision'))} / {f(c.get('curves_recall'))} | "
            f"{f(c.get('raw_precision'))} / {f(c.get('raw_recall'))} | {e['regions']} | {l['planar_loops_n']} | "
            f"{f(l['loops_region_recall'])} / {f(l['loops_graph_recall'])} / {f(l['planar_loops_recall'])} | {f(l['planar_loops_precision'])} | "
            f"{l['junction_loops_hit']}/{l['junction_loops_gt']} | {', '.join(p['det_types']) or '-'} ({p['TP']}/{p['valid']}/{p['FP']}) | {f(p['recall'])} | "
            f"{x['gt_found']}/{x['gt']} ({x['TP']}/{x['valid']}/{x['FP']}) | {f(float(np.median(de)), 1) if de else '-'} | {x['open_det']} ({x['open_TP']}) | "
            f"{f(r_['prims_only']['iou'])} / {f(r_['prims+extrusions']['iou'])} | {f(r_['prims+extrusions']['coverage'])} | {e['times']['total']:.1f} |")
    return "\n".join(out)


def agg(rows):
    def mean(key_fn):
        v = [key_fn(e) for e in rows]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None
    x = lambda e: e["extrusions"]["0.05"]
    gt_ex = sum(x(e)["gt"] for e in rows)
    return {
        "curve_P": mean(lambda e: e["curves"].get("curves_precision")), "curve_R": mean(lambda e: e["curves"].get("curves_recall")),
        "raw_P": mean(lambda e: e["curves"].get("raw_precision")),
        "loop_R": mean(lambda e: e["loops"]["planar_loops_recall"]), "loop_P": mean(lambda e: e["loops"]["planar_loops_precision"]),
        "prim_R": mean(lambda e: e["prims"]["recall"]),
        "prim_FP": sum(e["prims"]["FP"] for e in rows), "prim_TP": sum(e["prims"]["TP"] for e in rows),
        "ex_found": sum(x(e)["gt_found"] for e in rows), "ex_gt": gt_ex, "ex_FP": sum(x(e)["FP"] for e in rows),
        "ex_valid": sum(x(e)["valid"] for e in rows),
        "iou_p": mean(lambda e: e["residual"]["prims_only"]["iou"]), "iou_pe": mean(lambda e: e["residual"]["prims+extrusions"]["iou"]),
        "cov": mean(lambda e: e["residual"]["prims+extrusions"]["coverage"]),
    }


def rounding_table(S):
    out = ["| rounding (voxels) | curve P | curve R | raw-CLI P | loop R | loop P | prim R | prim TP / FP | extrusions found / GT | extr. valid / FP | IoU prims | IoU prims+extr | coverage |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted({e["rounding"] for e in S}):
        a = agg([e for e in S if e["rounding"] == r])
        out.append(f"| {r} | {f(a['curve_P'])} | {f(a['curve_R'])} | {f(a['raw_P'])} | {f(a['loop_R'])} | {f(a['loop_P'])} | {f(a['prim_R'])} | "
                   f"{a['prim_TP']} / {a['prim_FP']} | {a['ex_found']} / {a['ex_gt']} | {a['ex_valid']} / {a['ex_FP']} | {f(a['iou_p'])} | {f(a['iou_pe'])} | {f(a['cov'])} |")
    return "\n".join(out)


def tol_table(S):
    out = ["| tol (H80 / diam) | " + " | ".join(f"r{r} found/GT, valid, FP" for r in sorted({e['rounding'] for e in S})) + " |",
           "|---|" + "---|" * len({e['rounding'] for e in S})]
    for t in TOLS:
        cells = []
        for r in sorted({e["rounding"] for e in S}):
            rows = [e for e in S if e["rounding"] == r]
            fo = sum(e["extrusions"][t]["gt_found"] for e in rows)
            gt = sum(e["extrusions"][t]["gt"] for e in rows)
            va = sum(e["extrusions"][t]["valid"] for e in rows)
            fp = sum(e["extrusions"][t]["FP"] for e in rows)
            cells.append(f"{fo}/{gt}, {va}, {fp}")
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def fp_table(S):
    out = ["| object | r | tol | FP extrusions (loop kinds) |", "|---|---|---|---|"]
    for e in S:
        for t in TOLS:
            x = e["extrusions"][t]
            if x["FP"]:
                out.append(f"| {e['name']} | {e['rounding']} | {t} | {x['FP']} ({', '.join(x['fp_kinds'])}) |")
    return "\n".join(out)


def per_object_rounding(S, key, title):
    names = list(dict.fromkeys(e["name"] for e in S))
    rs = sorted({e["rounding"] for e in S})
    out = [f"| {title} | " + " | ".join(f"r{r}" for r in rs) + " |", "|---|" + "---|" * len(rs)]
    for n in names:
        cells = []
        for r in rs:
            e = next((e for e in S if e["name"] == n and e["rounding"] == r), None)
            cells.append(key(e) if e else "-")
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def templates_table(S, r):
    out = ["| object | PCA axis 1 | axis 2 | axis 3 |", "|---|---|---|---|"]
    for e in S:
        if e["rounding"] != r:
            continue
        cells = [f"{t['dominant']} ({t['frac']:.2f}) resid {t['resid']:.3f}, scale CV {t['scale_cv']:.2f} -> {t['profile']}" for t in e["templates"]]
        out.append(f"| {e['name']} | " + " | ".join(cells + ["-"] * (3 - len(cells))) + " |")
    return "\n".join(out)


def timing_table(S):
    e = max(S, key=lambda e: e["faces"])
    t = e["times"]
    return (f"largest mesh: {e['name']} r{e['rounding']}, {e['faces']} faces: " +
            ", ".join(f"{k} {v:.2f}s" for k, v in t.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="main")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = out_dir()
    S = json.loads((d / f"summary_{a.main}.json").read_text())
    parts = ["## per object, rounding 2 voxels", per_object(S, 2),
             "## rounding sweep (mean over the 12 objects)", rounding_table(S),
             "## extrusion tolerance sweep", tol_table(S),
             "## extrusions found per object (found/GT, valid, FP @ tol .05)",
             per_object_rounding(S, lambda e: f"{e['extrusions']['0.05']['gt_found']}/{e['extrusions']['0.05']['gt']}, {e['extrusions']['0.05']['valid']}, {e['extrusions']['0.05']['FP']}", "object"),
             "## loop recall per object", per_object_rounding(S, lambda e: f(e["loops"]["planar_loops_recall"]), "object"),
             "## IoU prims+extrusions per object", per_object_rounding(S, lambda e: f(e["residual"]["prims+extrusions"]["iou"]), "object"),
             "## false-positive extrusions", fp_table(S),
             "## template profiles (rounding 2)", templates_table(S, 2),
             "## timing", timing_table(S)]
    for extra in sorted(d.glob("summary_*.json")):
        tag = extra.stem[len("summary_"):]
        if tag in (a.main, "dev"):
            continue
        X = json.loads(extra.read_text())
        parts += [f"## ablation `{tag}`", per_object(X, X[0]["rounding"]) if X else "(empty)", rounding_table(X)]
    txt = "\n\n".join(parts) + "\n"
    out = Path(a.out) if a.out else d / "tables.md"
    out.write_text(txt)
    print("wrote", out)


if __name__ == "__main__":
    main()
