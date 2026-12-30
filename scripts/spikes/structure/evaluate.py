"""FYM-S1: score a pipeline result against the generator's ground truth (steps 2-6).

usage: python scripts/spikes/structure/evaluate.py <result.json> [<gt.json>] [--tol 0.05]
Matching rules (fixed before looking at results, stated in docs/research/STRUCTURE_SPIKE_v01.md):
  curves  : a detected crease sample is correct if within 4h of a GT crease (h = voxel); recall = GT samples within 4h
  loops   : GT loop recalled if a detected planar loop has |n.n_gt| > 0.97 and H80 <= max(0.06 diam_gt, 4h)
            (H80 = 80th-percentile symmetric Hausdorff: rounded input corners are excluded; H95 reported as strict)
  prims   : TP if same family and solid IoU >= 0.7 with the GT visible solid; 'valid' if not TP but >= 95 % of the
            detected solid lies inside the object (a correct decomposition the GT list does not name); else FP
  extrude : TP if axis within 8 deg of a GT extrusion axis and swept-solid IoU >= 0.7; valid / FP as for prims;
            on the tapered object any extrusion along the taper axis is FP (a draft misread as a prism)
  residual: object solid O (exact generating SDF < 0) on a 64^3 grid; explained E = union of detected solids
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
from common import grid_points, hausdorff, iou, out_dir, poly_length, resample, solid_occupancy  # noqa: E402
import gen_testset as G  # noqa: E402
from pipeline import decide_extrusions  # noqa: E402

GRID = None


def grid():
    global GRID
    if GRID is None:
        GRID = grid_points(64)
    return GRID


def object_solid(gt):
    obj = G.OBJECTS[gt["name"]]()
    R = np.array(gt["R"])
    return obj["sdf"](grid() @ R) < 0


def gt_crease_points(gt, sp):
    P = [resample(np.array(L["pts"]), max(8, int(poly_length(np.array(L["pts"])) / sp))) for L in gt["loops"] if L["sharp"]]
    if not P:
        return np.zeros((0, 3)), 0.0
    P = np.concatenate(P)
    cells = np.unique(np.floor(P / sp).astype(np.int64), axis=0)
    return P, len(cells) * sp


def eval_curves(res, gt):
    h = gt["voxel"]
    Gp, glen = gt_crease_points(gt, h / 2)
    out = {"gt_creases": gt["n_creases"], "gt_length": glen}
    E = np.array(res["feature_edges_pts"]).reshape(-1, 2, 3)
    M = E.mean(1)
    Lr = np.linalg.norm(E[:, 0] - E[:, 1], axis=1)
    out["raw_edges"] = len(E)
    out["raw_length"] = float(Lr.sum())
    out["raw_chains"] = len(res["curves"])
    out["raw_chains_ge10h"] = sum(c["length"] >= 10 * h for c in res["curves"])
    pc = res["pair_curves"]
    out["curves"] = sum(c["length"] >= 10 * h for c in pc)
    out["curves_length"] = float(sum(c["length"] for c in pc if c["length"] >= 10 * h))
    if len(Gp):
        if len(M):
            d, _ = cKDTree(Gp).query(M)
            out["raw_precision"] = float((Lr * (d < 4 * h)).sum() / Lr.sum())
            dg, _ = cKDTree(M).query(Gp)
            out["raw_recall"] = float((dg < 4 * h).mean())
        else:
            out["raw_precision"], out["raw_recall"] = 0.0, 0.0
        C = [np.array(c["pts"]) for c in pc if c["length"] >= 10 * h]
        if C:
            C = np.concatenate(C)
            d, _ = cKDTree(Gp).query(C)
            out["curves_precision"] = float((d < 4 * h).mean())
            dg, _ = cKDTree(C).query(Gp)
            out["curves_recall"] = float((dg < 4 * h).mean())
        else:
            out["curves_precision"], out["curves_recall"] = 0.0, 0.0
    return out


def loop_match(det, gl, h, q=80):
    P = resample(np.array(gl["pts"]), 200)
    dg = max(np.linalg.norm(P.max(0) - P.min(0)), 1e-9)
    tol = max(0.06 * dg, 4 * h)
    best = np.inf
    for L in det:
        if abs(np.dot(L["n"], gl["normal"])) < 0.97:
            continue
        H = hausdorff(P, np.array(L["pts"]), q)
        best = min(best, H)
    return best <= tol, best / dg


def eval_loops(res, gt):
    h = gt["voxel"]
    out = {}
    gls = [L for L in gt["loops"]]
    out["gt_loops"] = len(gls)
    out["gt_loops_sharp"] = sum(L["sharp"] for L in gls)
    for key in ("loops_region", "loops_graph", "planar_loops"):
        det = res[key]
        hits = [loop_match(det, L, h)[0] for L in gls]
        out[f"{key}_n"] = len(det)
        out[f"{key}_recall"] = float(np.mean(hits)) if gls else None
        out[f"{key}_hits"] = int(sum(hits))
    out["planar_loops_recall_strict_h95"] = float(np.mean([loop_match(res["planar_loops"], L, h, 95)[0] for L in gls])) if gls else None
    # precision of the combined set
    det = res["planar_loops"]
    ok = 0
    for L in det:
        if any(abs(np.dot(L["n"], g["normal"])) > 0.97 and
               hausdorff(resample(np.array(g["pts"]), 200), np.array(L["pts"]), 80)
               <= max(0.06 * np.linalg.norm(np.ptp(np.array(g["pts"]), 0)), 4 * h) for g in gls):
            ok += 1
    out["planar_loops_precision"] = ok / len(det) if det else None
    out["junction_loops_gt"] = sum(bool(L.get("junction")) for L in gls)
    out["junction_loops_hit"] = sum(bool(L.get("junction")) and loop_match(det, L, h)[0] for L in gls)
    out["cycle_rank"] = res["cycle_rank"]
    out["loop_kinds"] = {k: sum(L["kind"] == k for L in det) for k in ("cap", "junction", "rim")}
    return out


FAMILY = {"box": "box", "cyl": "cyl", "sphere": "sphere", "cone": "cone"}


def classify(det_solids, gt_items, O, key_axis=None, forbid_axes=()):
    """Returns per detection: ('TP', gt index, iou) | ('valid', None, inside) | ('FP', None, inside)."""
    occ_gt = [solid_occupancy(g["solid"], grid()) for g in gt_items]
    used = set()
    out = []
    for s, fam, axis in det_solids:
        occ = solid_occupancy(s, grid())
        vol = occ.sum()
        inside = float((occ & O).sum() / vol) if vol else 0.0
        best, bi = 0.0, None
        for gi, (g, og) in enumerate(zip(gt_items, occ_gt)):
            if key_axis is None:
                if g["type"] != fam:
                    continue
            else:
                if axis is None or abs(np.dot(axis, g["axis"])) < np.cos(np.radians(8)):
                    continue
            v = iou(occ, og)
            if v > best:
                best, bi = v, gi
        forbidden = axis is not None and any(abs(np.dot(axis, f)) > np.cos(np.radians(8)) for f in forbid_axes)
        if forbidden:
            out.append(("FP", None, inside))
        elif best >= 0.7:
            out.append(("TP", bi, best))
            used.add(bi)
        elif inside >= 0.95:
            out.append(("valid", None, inside))
        else:
            out.append(("FP", None, inside))
    return out, used


def eval_prims(res, gt, O):
    det = [(s, s["type"], None) for s in res["solids"] if not s.get("approx")]
    det_approx = [(s, s["type"], None) for s in res["solids"] if s.get("approx")]
    gts = [dict(p, solid=p["solid"]) for p in gt["prims"]]
    cl, used = classify(det, gts, O)
    cla, useda = classify(det_approx, gts, O)
    n = len(det)
    tp = sum(c[0] == "TP" for c in cl)
    out = {"gt_prims": len(gts), "det": n, "det_types": [s["type"] for s, _, _ in det], "TP": tp,
           "valid": sum(c[0] == "valid" for c in cl), "FP": sum(c[0] == "FP" for c in cl),
           "recall": len(used) / len(gts) if gts else None,
           "precision_strict": tp / n if n else None,
           "precision_lenient": (tp + sum(c[0] == "valid" for c in cl)) / n if n else None,
           "approx_det": len(det_approx), "approx_recall": len(useda) / len(gts) if gts else None}
    # hidden extent: IoU of matched detections with the FULL (hidden) GT solid
    full = []
    for (s, _, _), c in zip(det, cl):
        if c[0] == "TP":
            full.append(iou(solid_occupancy(s, grid()), solid_occupancy(gt["prims"][c[1]]["solid_full"], grid())))
    out["tp_iou_vs_full"] = full
    return out


def eval_extrusions(res, gt, O, tol, **kw):
    ex = decide_extrusions(res, tol, **kw)
    R = np.array(gt["R"])
    forbid = [R @ np.array([0, 0, 1.0])] if gt.get("taper") else []
    det = [(e["solid"], "extrusion", np.array(e["d"])) for e in ex]
    gts = [dict(g, type="extrusion") for g in gt["extrusions"]]
    cl, used = classify(det, gts, O, key_axis=True, forbid_axes=forbid)
    derr, derr_full = [], []
    for e, c in zip(ex, cl):
        if c[0] == "TP":
            g = gt["extrusions"][c[1]]
            derr.append(abs(e["depth"] - g["depth"]))
            derr_full.append(abs(e["depth"] - g["depth_full"]))
    # generating extrusions only once per axis: a GT extrusion counts as found if any TP hit it
    out = {"tol": tol, "gt": len(gts), "det": len(ex), "TP": sum(c[0] == "TP" for c in cl), "valid": sum(c[0] == "valid" for c in cl),
           "FP": sum(c[0] == "FP" for c in cl), "gt_found": len(used), "recall": len(used) / len(gts) if gts else None,
           "depth_err_vox": [d / gt["voxel"] for d in derr], "depth_err_full_vox": [d / gt["voxel"] for d in derr_full],
           "hidden_gt": sum(g["depth_full"] > g["depth"] + 1e-9 for g in gt["extrusions"]),
           "fp_kinds": [res["planar_loops"][e["i"]]["kind"] for e, c in zip(ex, cl) if c[0] == "FP"]}
    # open sweeps (no far-side loop)
    from pipeline import extrusion_solid
    op = [o for o in res["opens"] if o["depth"] >= 0.1 * res["planar_loops"][o["i"]]["diam"]]
    det_o = [(extrusion_solid(res["planar_loops"][o["i"]], None, o["d"], o["depth"]), "extrusion", np.array(o["d"])) for o in op]
    clo, usedo = classify(det_o, gts, O, key_axis=True, forbid_axes=forbid)
    out["open_det"] = len(op)
    out["open_TP"] = sum(c[0] == "TP" for c in clo)
    out["open_FP"] = sum(c[0] == "FP" for c in clo)
    out["open_gt_found_extra"] = len(usedo - used)
    return out, ex, det_o


def eval_residual(res, gt, O, ex, det_o):
    E = np.zeros(len(O), bool)
    for s in res["solids"]:
        if not s.get("approx"):
            E |= solid_occupancy(s, grid())
    Ep = E.copy()
    for e in ex:
        E |= solid_occupancy(e["solid"], grid())
    Eo = E.copy()
    for s, _, _ in det_o:
        Eo |= solid_occupancy(s, grid())
    Ea = Eo.copy()
    for s in res["solids"]:
        if s.get("approx"):
            Ea |= solid_occupancy(s, grid())
    o = O.sum()
    f = lambda X: {"coverage": float((X & O).sum() / o), "spill": float((X & ~O).sum() / o), "iou": iou(X, O)}
    return {"prims_only": f(Ep), "prims+extrusions": f(E), "+open": f(Eo), "+approx": f(Ea)}


def evaluate(res, gt, tol=0.05, tols=(0.01, 0.02, 0.03, 0.05, 0.08, 0.12)):
    O = object_solid(gt)
    out = {"name": gt["name"], "rounding": gt["rounding_vox"], "faces": res["faces"], "times": res["times"]}
    out["curves"] = eval_curves(res, gt)
    out["loops"] = eval_loops(res, gt)
    out["prims"] = eval_prims(res, gt, O)
    ex_main = None
    out["extrusions"] = {}
    for t in tols:
        e, ex, det_o = eval_extrusions(res, gt, O, t)
        out["extrusions"][str(t)] = e
        if abs(t - tol) < 1e-12:
            ex_main, det_o_main = ex, det_o
    out["residual"] = eval_residual(res, gt, O, ex_main, det_o_main)
    # ablation of the decision rule: strict variant (no absolute pair slack, 80th-percentile sweep presence)
    out["extrusions_strict"] = {str(t): eval_extrusions(res, gt, O, t, pair_slack_vox=0.0, sweep_q=80)[0] for t in (0.05, 0.08)}
    out["templates"] = [{"dominant": t["dominant"], "frac": t["dominant_frac"], "resid": t["median_resid"], "scale_cv": t["scale_cv"],
                         "profile": t["profile"]} for t in res["templates"]]
    out["regions"] = res["n_regions"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("gt", nargs="?")
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()
    res = json.loads(Path(a.result).read_text())
    gtp = Path(a.gt) if a.gt else out_dir("meshes") / (Path(res["mesh"]).stem + ".gt.json")
    gt = json.loads(gtp.read_text())
    ev = evaluate(res, gt, a.tol)
    print(json.dumps(ev, indent=1, default=float))


if __name__ == "__main__":
    main()
