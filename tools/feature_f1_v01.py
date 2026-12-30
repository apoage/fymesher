"""Crease F1 of a FEATURE-EDGE SET (not of a remesh) against the project's reference creases, with a per-part split.
Same rules as the project's frozen scorer (tools/asset_bench/staging_scorer/score_sharp_v01.py, part (b)), imported read-only:
the item's features are mapped into the bench frame (p = (p - offset) * scale), sampled every STEP_D * d, kept where
visible in the 16 S1 views of the item's own mesh; recall = share of the reference's visible crease length within d of
an item feature sample, precision = share of the item's visible feature length within d of a reference sample.
Parts (barrel only; bench frame is Y-up, axis x = z = 0): rim = |y - top| or |y - bottom| < 0.04 m and r > 0.27 m,
bung = y > top - 0.06 m and r <= 0.27 m, hoop/body = the rest.
python -I feature_f1_v01.py <prop> <mesh.glb> <edges.json> <out.json (new)>"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

GAME_PROPS = os.environ.get("FYMESHER_GAME_PROPS_ROOT") or os.path.expanduser("~/game_props")
sys.path.insert(0, os.path.join(GAME_PROPS, "tools/asset_bench/staging_scorer"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import glb_np  # noqa: E402
import sharp_common_v01 as SC  # noqa: E402

CACHE = os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/score_v01/cache_v02")


def parts(P, prop):
    if prop != "oil_barrel":
        return np.zeros(len(P), np.int64), ["all"]
    y, r = P[:, 1], np.hypot(P[:, 0], P[:, 2])
    top, bot = 0.90, 0.0
    rim = ((np.abs(y - top) < 0.04) | (np.abs(y - bot) < 0.04)) & (r > 0.27)
    bung = (y > top - 0.06) & (r <= 0.27)
    lab = np.full(len(P), 2)
    lab[rim] = 0
    lab[bung] = 1
    return lab, ["rim", "bung", "hoop_body"]


def main():
    prop, mesh, edges, out = sys.argv[1:5]
    if os.path.exists(out):
        raise SystemExit("exists " + out)
    Z = np.load(os.path.join(CACHE, "%s_orig_s1_v01.npz" % prop))
    d = float(Z["d"])
    fr = json.load(open(os.path.join(SC.BENCH, prop, "bakeref_v01.json")))["frame"]
    RV, RT = SC.load_glb_full(os.path.join(SC.BENCH, prop, "bakeref_v01.glb"))
    views = SC.make_views(RV)
    for vi, v in enumerate(views):
        v["H"], v["W"] = tuple(int(x) for x in Z["ids_%d" % vi].shape)
    V, F = glb_np.load(mesh)
    V = (V - np.array(fr["offset"])) * fr["scale"]
    E = np.array(json.load(open(edges))["edges"], np.int64).reshape(-1, 2)
    bufs = SC.render_buffers(V, F, views)
    LP, LW, _ = SC.sample_segments(V[E[:, 0]], V[E[:, 1]], SC.STEP_D * d)
    vis = SC.visible_count(LP, views, bufs) > 0
    LP, LW = LP[vis], LW[vis]
    CP, CW = Z["crease_P"], Z["crease_w"]
    dOL, _ = cKDTree(LP).query(CP, k=1)
    dLO, _ = cKDTree(CP).query(LP, k=1)
    rec = float(CW[dOL <= d].sum() / CW.sum())
    pre = float(LW[dLO <= d].sum() / LW.sum())
    res = {"prop": prop, "mesh": mesh, "edges": edges, "n_edges": int(len(E)), "d_mm": d * 1000,
           "feat_visible_m": round(float(LW.sum()), 3), "ref_visible_m": round(float(CW.sum()), 3),
           "recall": round(rec, 4), "precision": round(pre, 4), "f1": round(2 * rec * pre / max(rec + pre, 1e-12), 4),
           "chamfer_mm": round(500 * (float((CW * dOL).sum() / CW.sum()) + float((LW * dLO).sum() / LW.sum())), 2),
           "parts": {}}
    lc, names = parts(CP, prop)
    li, _ = parts(LP, prop)
    for k, nm in enumerate(names):
        mc, mi = lc == k, li == k
        r = float(CW[mc & (dOL <= d)].sum() / max(CW[mc].sum(), 1e-12))
        p = float(LW[mi & (dLO <= d)].sum() / max(LW[mi].sum(), 1e-12))
        res["parts"][nm] = {"ref_m": round(float(CW[mc].sum()), 3), "feat_m": round(float(LW[mi].sum()), 3),
                            "recall": round(r, 4), "precision": round(p, 4),
                            "ref_mean_dist_mm": round(float((CW[mc] * dOL[mc]).sum() / max(CW[mc].sum(), 1e-12)) * 1000, 2)}
    with open(out, "x") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
