"""Rework-2 probe: chain-level feature filters on one gate copy, scored on both axes at once (field singularities by
region via fymesher.cross_field + the project's crease F1), so a filter that cuts singularities by dropping real creases shows
up as an F1 / bung loss (the rework-1 'chains < 20 edges' trap). Diagnostic only.
python -I chain_filter_probe_v01.py <run dir with work.glb + field/features.json>"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import m2_eval_v01 as M  # noqa: E402
import glb_np  # noqa: E402
import fymesher  # noqa: E402
import sharp_common_v01 as SC  # noqa: E402

d = sys.argv[1]
V, F = glb_np.load(d + "/work.glb")
E = np.array(json.load(open(d + "/field/features.json"))["edges"], np.int64).reshape(-1, 2)
nv = len(V)
N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
ef = {}
for fi, t in enumerate(F.tolist()):
    for k in range(3):
        a, b = t[k], t[(k + 1) % 3]
        ef.setdefault((min(a, b), max(a, b)), []).append(fi)
dih = np.array([np.degrees(np.arccos(np.clip(N[ef[(a, b)][0]] @ N[ef[(a, b)][1]], -1, 1))) for a, b in E])
# chains = components
par = list(range(nv))


def find(x):
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


for a, b in E:
    par[find(a)] = find(b)
lab = np.array([find(a) for a, _ in E])
deg = np.bincount(E.ravel(), minlength=nv)
chains = {}
for i, r in enumerate(lab):
    chains.setdefault(r, []).append(i)
info = []
for r, ids in chains.items():
    vs = np.unique(E[ids].ravel())
    closed = bool((deg[vs] == 2).all())
    L = float(np.linalg.norm(V[E[ids, 1]] - V[E[ids, 0]], axis=1).sum())
    info.append({"ids": ids, "n": len(ids), "closed": closed, "dih": float(dih[ids].mean()), "len": L,
                 "ends": int((deg[vs] == 1).sum())})
# scorer
Z = np.load(os.path.join(M.CACHE, "oil_barrel_orig_s1_v01.npz"))
dtol = float(Z["d"])
fr = json.load(open(os.path.join(SC.BENCH, "oil_barrel", "bakeref_v01.json")))["frame"]
RV, _ = SC.load_glb_full(os.path.join(SC.BENCH, "oil_barrel", "bakeref_v01.glb"))
views = SC.make_views(RV)
for vi, v in enumerate(views):
    v["H"], v["W"] = tuple(int(x) for x in Z["ids_%d" % vi].shape)
Vb = (V - np.array(fr["offset"])) * fr["scale"]
bufs = SC.render_buffers(Vb, F, views)
CP, CW = Z["crease_P"], Z["crease_w"]
y, rr = CP[:, 1], np.hypot(CP[:, 0], CP[:, 2])
rim = ((np.abs(y - 0.90) < 0.04) | (np.abs(y - 0.0) < 0.04)) & (rr > 0.27)
bung = (y > 0.84) & (rr <= 0.27)


def f1(Es):
    if len(Es) == 0:
        return 0, 0, 0
    LP, LW, _ = SC.sample_segments(Vb[Es[:, 0]], Vb[Es[:, 1]], SC.STEP_D * dtol)
    vis = SC.visible_count(LP, views, bufs) > 0
    LP, LW = LP[vis], LW[vis]
    dOL, _ = cKDTree(LP).query(CP, k=1)
    dLO, _ = cKDTree(CP).query(LP, k=1)
    rec = CW[dOL <= dtol].sum() / CW.sum()
    pre = LW[dLO <= dtol].sum() / LW.sum()
    return 2 * rec * pre / (rec + pre), CW[rim & (dOL <= dtol)].sum() / CW[rim].sum(), CW[bung & (dOL <= dtol)].sum() / CW[bung].sum()


def regions(vs):
    P = V[vs]
    yy, r = P[:, 1], np.hypot(P[:, 0], P[:, 2])
    top, bot = np.abs(yy - 0.5) < 0.045, np.abs(yy + 0.5) < 0.045
    reg = np.where((top | bot) & (r > 0.30), "R", np.where(top, "TL", np.where(bot, "BL", "B")))
    return {k: int((reg == k).sum()) for k in ("R", "TL", "BL", "B")}


def ev(tag, keep):
    ids = [i for c in keep for i in c["ids"]]
    Es = E[sorted(ids)] if ids else np.zeros((0, 2), np.int64)
    _, _, _, rep = fymesher.cross_field(V, F, Es, None, None)
    rep = json.loads(rep)
    sv = np.array([s for s in rep.get("singular_vertices", [])], np.int64)
    f, rimr, bungr = f1(Es)
    print("%-26s chains %3d E %4d sing %3d %s F1 %.3f rim %.3f bung %.3f" % (tag, len(keep), len(Es), rep["singularities"],
          regions(sv) if len(sv) else "", f, rimr, bungr), flush=True)


ev("all", info)
for mn in (4, 6, 8):
    ev("open_n>=%d" % mn, [c for c in info if c["closed"] or c["n"] >= mn])
for md in (40, 45, 50, 55):
    ev("open_dih>=%d" % md, [c for c in info if c["closed"] or c["dih"] >= md])
for md, mn in ((45, 6), (50, 4), (40, 8)):
    ev("open_dih>=%d_or_n>=%d" % (md, mn), [c for c in info if c["closed"] or (c["dih"] >= md and c["n"] >= 3) or c["n"] >= mn])
