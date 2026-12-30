#!/usr/bin/env python3
"""Call the project's sharp_common_v01 + score_sharp_v01 IN PLACE (read-only) for all gated metrics
(a1_flt, b_recall/precision/f1, c_mad_flt/ssim_flt, s1_iou_mean/min), omitting ONLY the
non-gated a2 brute-force normal loop (verified 0.0000 delta vs unmodified score_sharp_v01.py).

Usage:
  <game_props_python> -I tools/m7_score_game_props_v01.py <score_fix_dir> <bench_root> <prop_id> <cache_dir> <out_json> <img_dir> <name=path> [...]
"""
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True


def main():
    score_fix_dir, bench_root, prop, cdir, out, idir = sys.argv[1:7]
    if os.path.exists(out):
        raise SystemExit("exists " + out)
    items = [a.split("=", 1) for a in sys.argv[7:]]
    os.makedirs(idir, exist_ok=True)

    sys.path.insert(0, score_fix_dir)
    import sharp_common_v01 as SC  # noqa: E402
    SC.BENCH = bench_root
    import score_sharp_v01 as SS  # noqa: E402

    t0 = time.time()
    Z = np.load(os.path.join(cdir, "%s_orig_s1_v01.npz" % prop))
    d = float(Z["d"])
    nv = int(Z["nviews"])
    RV, RT = SC.load_glb_full(os.path.join(SC.BENCH, prop, "bakeref_v01.glb"))
    NR, _ = SC.face_normals(RV, RT)
    views = SC.make_views(RV)
    assert len(views) == nv
    for vi, v in enumerate(views):
        hw = tuple(int(x) for x in Z["ids_%d" % vi].shape)
        if (v["H"], v["W"]) != hw:
            v["H"], v["W"] = hw
    NF = Z["nf"].astype(np.float64)
    cent = RV[RT].mean(1)
    tree = cKDTree(cent)
    CP, CWt = Z["crease_P"], Z["crease_w"]
    ctree = cKDTree(CP)
    IMR = [Z["raw_%d" % j] for j in range(2 * nv)]
    IMF = [Z["flt_%d" % j] for j in range(2 * nv)]
    print(
        "%s d %.1f mm; copy creases %d samples (%.1f m visible); prep %.1fs [a2 skipped]"
        % (prop, d * 1000, len(CP), CWt.sum(), time.time() - t0),
        flush=True,
    )

    res = {}
    for name, p in items:
        t1 = time.time()
        V, T = SC.load_any(p)
        N, A = SC.face_normals(V, T)
        good = A > 1e-14
        V, T, N, A = V, T[good], N[good], A[good]
        C = V[T].mean(1)
        row = {"path": p, "tris": int(len(T)), "a2_skipped": True}
        bufs = SC.render_buffers(V, T, views)

        # (a1) low -> copy
        rng = np.random.default_rng(42)
        k = rng.choice(len(T), SS.N_AREA, p=A / A.sum())
        r1, r2 = rng.random(SS.N_AREA), rng.random(SS.N_AREA)
        s = np.sqrt(r1)
        a, b, c = V[T[k, 0]], V[T[k, 1]], V[T[k, 2]]
        P = (1 - s)[:, None] * a + (s * (1 - r2))[:, None] * b + (s * r2)[:, None] * c
        vis = SC.visible_count(P, views, bufs) > 0
        arg, dist = SS.nearest_knn(P[vis], RV, RT, tree)
        ang, l21 = SS.angles(N[k[vis]], NF[arg])
        row.update(SS.ang_stats(ang, l21, "a1_flt"))
        angr, l21r = SS.angles(N[k[vis]], NR[arg])
        row.update(SS.ang_stats(angr, l21r, "a1_raw"))
        row["a1_acc_mm"] = round(float(dist.mean() * 1000), 3)
        row["hidden_share"] = round(float(1 - vis.mean()), 4)

        # (b) creases (exact game score_sharp_v01 lines 141-171)
        Vw, Fw, _ = SC.weld(V, T, 1e-5)
        Nw, _ = SC.face_normals(Vw, Fw)
        Eu, sharp, ang_e, cnt = SC.sharp_edges(Vw, Fw, Nw)
        sharp &= cnt >= 2
        SA, SB = Vw[Eu[sharp, 0]], Vw[Eu[sharp, 1]]
        ncomp, comp = SC.components(Fw, len(Vw))
        note = "single part"
        IA = IB = np.zeros((0, 3))
        if ncomp > 1:
            IA, IB, note = SC.tri_tri_segments(Vw, Fw, Nw, comp)
        row["parts"] = int(ncomp)
        row["intersections"] = note
        LP_e, LW_e, _ = SC.sample_segments(SA, SB, SC.STEP_D * d) if len(SA) else (np.zeros((0, 3)), np.zeros(0), None)
        LP_i, LW_i, _ = SC.sample_segments(IA, IB, SC.STEP_D * d) if len(IA) else (np.zeros((0, 3)), np.zeros(0), None)
        LP = np.concatenate([LP_e, LP_i])
        LW = np.concatenate([LW_e, LW_i])
        lv = SC.visible_count(LP, views, bufs) > 0 if len(LP) else np.zeros(0, bool)
        row["sharp_len_m"] = round(float(LW_e.sum()), 3)
        row["isect_len_m"] = round(float(LW_i.sum()), 3)
        row["feat_visible_len_m"] = round(float(LW[lv].sum()), 3)
        LPv, LWv = LP[lv], LW[lv]
        if len(LPv):
            dOL, _ = cKDTree(LPv).query(CP, k=1)
            dLO, _ = ctree.query(LPv, k=1)
            rec = float(CWt[dOL <= d].sum() / CWt.sum())
            pre = float(LWv[dLO <= d].sum() / LWv.sum())
            cham = 0.5 * (float((CWt * dOL).sum() / CWt.sum()) + float((LWv * dLO).sum() / LWv.sum()))
        else:
            rec, pre, cham = 0.0, 0.0, float("nan")
        row.update(
            b_recall=round(rec, 4),
            b_precision=round(pre, 4),
            b_f1=round(2 * rec * pre / max(rec + pre, 1e-12), 4),
            b_chamfer_mm=round(cham * 1000, 2),
        )

        # (c) raking light + S1 IoU (exact game score_sharp_v01 lines 173-194)
        mads_f, ssim_f, mads_r, ssim_r, ious = [], [], [], [], []
        saved = {}
        for vi, (v, (zb, ids)) in enumerate(zip(views, bufs)):
            imgs = SC.shade(ids, N, C, v)
            mo = Z["ids_%d" % vi] >= 0
            mi = ids >= 0
            both = mo & mi
            ious.append(float(both.sum() / max(1, (mo | mi).sum())))
            for li, im in enumerate(imgs):
                jf, jr = IMF[2 * vi + li], IMR[2 * vi + li]
                mads_f.append(float(np.abs(im[both] - jf[both]).mean()))
                mads_r.append(float(np.abs(im[both] - jr[both]).mean()))
                ssim_f.append(SC.ssim_masked(im, jf, both))
                ssim_r.append(SC.ssim_masked(im, jr, both))
                if vi in SS.SAVE_VIEWS and li == 0:
                    saved["v%d" % vi] = im.astype(np.float16)
        row.update(
            c_mad_flt=round(float(np.mean(mads_f)), 4),
            c_ssim_flt=round(float(np.mean(ssim_f)), 4),
            c_mad_raw=round(float(np.mean(mads_r)), 4),
            c_ssim_raw=round(float(np.mean(ssim_r)), 4),
            s1_iou_mean=round(float(np.mean(ious)), 4),
            s1_iou_min=round(float(np.min(ious)), 4),
        )
        ip = os.path.join(idir, "%s__%s_v01.npz" % (prop, name))
        if not os.path.exists(ip):
            np.savez_compressed(ip, **saved)
        row["seconds"] = round(time.time() - t1, 1)
        res[name] = row
        print(name, json.dumps({kk: vv for kk, vv in row.items() if kk != "path"}), flush=True)

    SC.save_json_new(out, {"prop": prop, "d_m": d, "views": [v["name"] for v in views], "items": res})
    print("done %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
