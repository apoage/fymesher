"""M2 rework-2 evaluation of one barrel gate copy: S1b working copy -> field -> every revised-gate number plus the S1b
fidelity floor (V-FYMESHER-M2.2 MUST (M2)): crease F1 on the project's frozen scorer (tools/feature_f1_v01.py rules, same code
path as the review's diag), rim deviation and bung recall.

Rim deviation (two readings, both in bench-frame mm, frame = the project's bakeref frame):
- `rim_dev_surf`: max over the 200 k copy's rim vertices (|y -/+ 0.50| < 0.045 m and r > 0.30 m, HIGH frame) of the
  point-to-SURFACE distance to the gate copy (exact point-triangle distance over the 24 nearest face centroids);
- `rim_dev_vtx`: the review's reading (V-FYMESHER-M2.2 diag_m2b.py): distance to the nearest gate-copy VERTEX
  (it also counts vertex spacing: plain QEM 20 k reads 25 mm there).
python -I m2_eval_v01.py <tag> <out root> [--work JSON] [--mesh existing.glb] [--field-args "..."] [--src 200k.glb]
Writes <out root>/<tag>/{work.glb, work.json, field/, eval.json} (refuses an existing <tag> dir) and prints one line."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GAME_PROPS = os.environ.get("FYMESHER_GAME_PROPS_ROOT") or os.path.expanduser("~/game_props")
sys.path.insert(0, os.path.join(GAME_PROPS, "tools/asset_bench/staging_scorer"))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import glb_np  # noqa: E402
import sharp_common_v01 as SC  # noqa: E402

CACHE = os.path.join(GAME_PROPS, "assets_staging/prim_w4_v01/sharp_v01/score_v01/cache_v02")
CLI = os.path.join(ROOT, "target/release/fymesher")
PY = sys.executable
SRC200 = os.path.join(ROOT, "out/m2_v01/barrel/work200k_v01.glb")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("FAILED %s\n%s" % (" ".join(cmd), r.stderr[-2000:]))
    return r.stdout


def point_tri_dist(P, A, B, C):
    """Exact distance from points P (n,3) to triangles (A, B, C) (n,3 each), Ericson's region test, vectorised."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = P - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = P - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 0, va + vb + vc, 1e-300)
    v = vb / den
    w = vc / den
    Q = A + ab * v[:, None] + ac * w[:, None]
    # edge / vertex regions
    def seg(X, Y):
        d = Y - X
        t = np.clip(((P - X) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
        return X + d * t[:, None]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    best = np.where(inside, np.linalg.norm(P - Q, axis=1), np.inf)
    for X, Y in ((A, B), (B, C), (C, A)):
        best = np.minimum(best, np.linalg.norm(P - seg(X, Y), axis=1))
    return best


def surf_dist(P, V, F, k=24):
    """Exact point-to-surface distance. A face t can only beat the best candidate d when |p - c_t| <= d + R_t (R_t =
    centroid-to-corner radius), so a point is certified once its k-th nearest centroid lies farther than d + max R; the
    rest are retried with 4x the candidates (up to all faces). (The first version used 24 centroids only and read 50 mm
    on the bottom lid's big fan triangles: a measuring bug; the sw1-sw8 logs' 'p99' / 'all_surf_max' carry it, the rim
    numbers do not: the rim faces are small.)"""
    global SURF_UNCERTIFIED
    cen = V[F].mean(1)
    R = np.linalg.norm(V[F] - cen[:, None, :], axis=2).max(1)
    big = R > 4.0 * np.median(R)  # the few big faces (lid fans) are checked against every point
    best = np.full(len(P), np.inf)
    for t in F[big]:
        best = np.minimum(best, point_tri_dist(P, *(np.broadcast_to(V[t[i]], P.shape) for i in range(3))))
    F = F[~big]
    cen = cen[~big]
    rmax = float(R[~big].max()) if len(F) else 0.0
    tree = cKDTree(cen)
    todo = np.arange(len(P))
    SURF_UNCERTIFIED = 0
    while len(todo):
        kk = min(k, len(F))
        dk, idx = tree.query(P[todo], k=kk)
        dk, idx = dk.reshape(len(todo), -1), idx.reshape(len(todo), -1)
        b = best[todo]
        for j in range(kk):
            t = F[idx[:, j]]
            b = np.minimum(b, point_tri_dist(P[todo], V[t[:, 0]], V[t[:, 1]], V[t[:, 2]]))
        best[todo] = b
        if kk == len(F):
            break
        unc = dk[:, -1] < b + rmax
        if k == 24:
            SURF_UNCERTIFIED = int(unc.sum())
        todo = todo[unc]
        k *= 4
    return best


SURF_UNCERTIFIED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("root")
    ap.add_argument("--work", default="{}")
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--field-args", default="--weld=-1 --features=dihedral")
    ap.add_argument("--src", default=SRC200)
    ap.add_argument("--faces", type=int, default=20000)
    a = ap.parse_args()
    out = os.path.join(a.root, a.tag)
    os.makedirs(out)  # refuses an existing tag (keep every run)
    t0 = time.time()
    mesh = a.mesh
    res = {"tag": a.tag, "work": a.work, "field_args": a.field_args, "src": a.src}
    if mesh is None:
        mesh = os.path.join(out, "work.glb")
        st = run([CLI, "decimate", a.src, "-o", mesh, "--target-faces", str(a.faces), "--work", a.work])
        open(os.path.join(out, "work.json"), "w").write(st)
        try:
            res["work_stats"] = json.loads(st)
        except ValueError:
            pass
    res["mesh"] = mesh
    res["t_decimate"] = round(time.time() - t0, 2)
    fc = json.loads(run([PY, "-I", os.path.join(HERE, "fold_cone_v01.py"), mesh]))
    res["folds"] = fc["folds_gt150"]
    res["cones60"] = {k: fc["regions"][k]["cones_gt60"] for k in ("rim", "lid", "body")}
    fdir = os.path.join(out, "field")
    fo = json.loads(run([CLI, "field", mesh, "-o", fdir] + a.field_args.split()))
    rep = json.load(open(os.path.join(fdir, "field_report.json")))
    r = rep["report"]
    res["field"] = {k: r.get(k) for k in ("singularities", "euler", "cluster_edges", "seconds_total")}
    res["field"]["feature_edges"] = rep["feature_edges"]
    res["field"]["align_chord_single"] = r.get("align_chord_single")
    res["field"]["align_chord"] = r.get("align_chord")
    res["field"]["solve_s"] = fo.get("solve_seconds")
    reg = json.loads(run([PY, "-I", os.path.join(HERE, "sing_regions_v02.py"), fdir]))
    res["sing"] = {"total": reg["total"], **{k: v["n"] for k, v in reg["regions"].items()}}
    cl = json.loads(run([PY, "-I", os.path.join(HERE, "sing_clusters_v01.py"), fdir, "10,25,40"]))
    res["clusters_25mm"] = cl["rho"].get("25 mm", {}).get("nonzero_clusters", 0) if cl.get("rho") else 0
    # F1 on the project's scorer (feature_f1_v01 rules)
    prop = "oil_barrel"
    Z = np.load(os.path.join(CACHE, "%s_orig_s1_v01.npz" % prop))
    d = float(Z["d"])
    fr = json.load(open(os.path.join(SC.BENCH, prop, "bakeref_v01.json")))["frame"]
    off, sc = np.array(fr["offset"]), fr["scale"]
    RV, _ = SC.load_glb_full(os.path.join(SC.BENCH, prop, "bakeref_v01.glb"))
    views = SC.make_views(RV)
    for vi, v in enumerate(views):
        v["H"], v["W"] = tuple(int(x) for x in Z["ids_%d" % vi].shape)
    V, F = glb_np.load(mesh)
    E = np.array(json.load(open(os.path.join(fdir, "features.json")))["edges"], np.int64).reshape(-1, 2)
    Vb = (V - off) * sc
    bufs = SC.render_buffers(Vb, F, views)
    CP, CW = Z["crease_P"], Z["crease_w"]
    f1 = {"f1": 0.0, "rec": 0.0, "pre": 0.0, "rim_rec": 0.0, "bung_rec": 0.0, "hoop_rec": 0.0}
    if len(E):
        LP, LW, _ = SC.sample_segments(Vb[E[:, 0]], Vb[E[:, 1]], SC.STEP_D * d)
        vis = SC.visible_count(LP, views, bufs) > 0
        LP, LW = LP[vis], LW[vis]
        if len(LP):
            dOL, _ = cKDTree(LP).query(CP, k=1)
            dLO, _ = cKDTree(CP).query(LP, k=1)
            rec = float(CW[dOL <= d].sum() / CW.sum())
            pre = float(LW[dLO <= d].sum() / LW.sum())
            f1 = {"f1": round(2 * rec * pre / max(rec + pre, 1e-12), 4), "rec": round(rec, 4), "pre": round(pre, 4)}
            y, rr = CP[:, 1], np.hypot(CP[:, 0], CP[:, 2])
            rim = ((np.abs(y - 0.90) < 0.04) | (np.abs(y - 0.0) < 0.04)) & (rr > 0.27)
            bung = (y > 0.84) & (rr <= 0.27)
            for nm, mk in (("rim_rec", rim), ("bung_rec", bung), ("hoop_rec", ~(rim | bung))):
                f1[nm] = round(float(CW[mk & (dOL <= d)].sum() / max(CW[mk].sum(), 1e-12)), 4)
    res["f1"] = f1
    # surface fidelity against the 200 k copy
    V2, _ = glb_np.load(a.src)
    y2, r2 = V2[:, 1], np.hypot(V2[:, 0], V2[:, 2])
    top_rim = (np.abs(y2 - 0.50) < 0.045) & (r2 > 0.30)
    bot_rim = (np.abs(y2 + 0.50) < 0.045) & (r2 > 0.30)
    ds = surf_dist(V2, V, F) * sc * 1000
    dv, _ = cKDTree(V).query(V2, k=1)
    dv = dv * sc * 1000
    res["dev"] = {"rim_surf": round(float(ds[top_rim | bot_rim].max()), 1), "top_rim_surf": round(float(ds[top_rim].max()), 1),
                  "bot_rim_surf": round(float(ds[bot_rim].max()), 1), "all_surf_max": round(float(ds.max()), 1),
                  "all_surf_p99": round(float(np.percentile(ds, 99)), 2),
                  "rim_vtx": round(float(dv[top_rim | bot_rim].max()), 1), "surf_uncertified_rechecked": SURF_UNCERTIFIED}
    res["faces"] = int(len(F))
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "eval.json"), "x"), indent=1)
    s = res["sing"]
    print("%-28s F=%d folds=%d cones R%d/L%d/B%d | sing %d (R%d TL%d BL%d B%d) cl25=%d bands=%s/%s | F1 %.3f rim %.3f bung %.3f | "
          "rimdev surf %.1f vtx %.1f p99 %.1f | %.0fs" % (
              a.tag, len(F), res["folds"], res["cones60"]["rim"], res["cones60"]["lid"], res["cones60"]["body"], s["total"], s["rim"],
              s["top_lid"], s["bottom_lid"], s["body"], res["clusters_25mm"], res["field"]["cluster_edges"], res["field"]["feature_edges"],
              f1["f1"], f1.get("rim_rec", 0), f1.get("bung_rec", 0), res["dev"]["rim_surf"], res["dev"]["rim_vtx"], res["dev"]["all_surf_p99"],
              res["seconds"]))


if __name__ == "__main__":
    main()
