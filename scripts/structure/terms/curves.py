"""FYM-FS3 family 3: CURVE AND EDGE TERMS (guides, not solids).

Math. A crease network: chains of mesh edges whose dihedral angle exceeds THETA_CREASE (35 deg, the default
`--crease-deg` of `fymesher decimate`), measured on bilaterally filtered face normals (Y. Zheng, H. Fu, O. K.-C. Au,
C.-L. Tai, "Bilateral normal filtering for mesh denoising", IEEE TVCG 2011; the spike's `common.bilateral_denoise`), so
noise does not create creases. Every chain is described by the structure spike's MDL curve fit (`curve_terms.fit_curve`:
the fewest-parameter model among line, circular arc, circle, ellipse, line / arc composite and cubic B-spline within the
tolerance; polyline only as the fallback).

Per curve: the model, its length, mean dihedral angle (the shading it carries) and a silhouette flag (the curve lies on
the outline in at least one of the 7 loss views: one adjacent face front-facing, the other back-facing).

Emit per level (res = LEVEL_RES[level] * diag): mesh = None; guides = the surviving curves as guide strokes
(`kind: feature`), each REFITTED at tolerance res (a curve's description gets fewer pieces at coarser levels):
    survives  iff  length >= 4 res  and  (silhouette  or  mean dihedral >= THETA_LEVEL[level])
THETA_LEVEL grows with the level: a shallow crease's shading is the first thing a low level gives up; silhouette
curves stay as long as they are long enough to be drawn. The guide JSON is the format of `fymesher validate-guides` /
`guide-check` (version 1, strokes + loops) so the decimate / quad arms can keep or align to the curves (for
`decimate --controls`, map stroke points to vertex ids: `protected_curves`).

Acceptance (a curve counts as a found term, for the false-positive test): MDL model is not the polyline fallback,
length >= 5 % diag, mean dihedral >= THETA_CREASE, and RAW-MESH SUPPORT (the bilateral filter turns rounded folds into
sharp edges): on the raw area-uniform samples within 2 * SUPPORT_R * diag of up to 12 chain edges, split into the two
sides by position (closer to which filtered side plane), the sides' mean normals differ by >= SUPPORT_MIN * theta in
the inner band, that angle does not grow by more than GROWTH_MAX in the outer band (a crease's sides are planar; a fold
keeps turning), and at most FLAT_MAX of each side's samples lie off its dominant plane (medians over the sampled edges).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

try:
    from . import _fs3_core as core
except ImportError:
    import _fs3_core as core

_ROOT = Path(__file__).resolve().parents[2]
for _d in (_ROOT / "structure", _ROOT / "spikes" / "structure"):  # FS1 promotes the spike modules to scripts/structure
    if (_d / "curve_terms.py").exists():
        sys.path.insert(0, str(_d))
        break
import curve_terms as CT  # noqa: E402
from common import bilateral_denoise, walk_cycles  # noqa: E402

FAMILY = "curves"
THETA_CREASE = 35.0
THETA_LEVEL = (20.0, 30.0, 40.0, 55.0, 75.0)
MIN_LEN_REL = 0.05
SUPPORT_R = 0.02     # x diag: radius of the raw-mesh neighbourhood that must confirm a crease
SUPPORT_MIN = 0.6    # x THETA_CREASE: required angle between the two sides' mean raw normals (band <= r)
GROWTH_MAX = 1.25    # side angle in the outer band (r..2r) / inner band: ~1 for a crease, >1 for a rounded fold
FLAT_MAX = 0.4       # 1 - fraction of each side's raw samples (within 2r) on its dominant plane (normal within DOM_DEG)
DOM_DEG = 10.0
# calibrated on: blob control (miss fraction >= 0.43 on every candidate), the bent sharp box (0.0), fandisk (<= 0.37),
# gopro clamp (0.28-1.0: a detailed part, other features inside the ball). Known cost: noisy input (n1: raw normals
# scatter, >= 0.77) and voxel staircases (n2) lose their creases; zero false creases on organic input was preferred.
# PCA normals (Nref) were tried for this measure and separate worse (blob min 0.29 vs gopro min 0.37).


def _edges_dihedral(V, F):
    n = core.face_normals(V, F)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks, fs = key[order], fid[order]
    same = (ks[1:] == ks[:-1]).all(1)
    i = np.nonzero(same)[0]
    # manifold pairs only: drop keys that occur 3+ times
    cnt = np.unique(ks, axis=0, return_counts=True)
    multi = {tuple(k) for k, c in zip(cnt[0], cnt[1]) if c > 2}
    keep = [j for j in i if tuple(ks[j]) not in multi]
    keep = np.asarray(keep, np.int64)
    e = ks[keep]
    f0, f1 = fs[keep], fs[keep + 1]
    ang = np.degrees(np.arccos(np.clip((n[f0] * n[f1]).sum(1), -1, 1)))
    return e, f0, f1, ang, n


def propose(region, theta=THETA_CREASE, denoise=True):
    V, F = core.merge_vertices(region["V"], region["F"], 1e-7 * region["diag"])
    V0 = V.copy()
    if denoise:
        # radius_vox 2.5 x h = 2.5 % diag; 10 normal / 20 vertex iterations (0.4 % diag left 90 false curves on n1)
        # memory: the filter's neighbour pairs grow with faces x radius^2; shrink the radius above 60k faces
        h = 0.01 * region["diag"] * min(1.0, (60000 / max(len(F), 1)) ** 0.5)
        V = bilateral_denoise(V, F, h, normal_iters=10, vertex_iters=20)
    e, f0, f1, ang, n = _edges_dihedral(V, F)
    sharp = ang >= theta
    chains = walk_cycles([tuple(x) for x in e[sharp]], split_at_junctions=True)
    eang = {tuple(k): a for k, a in zip(e[sharp], ang[sharp])}
    efaces = {tuple(k): (a, b) for k, a, b in zip(e[sharp], f0[sharp], f1[sharp])}
    dirs = core.view_dirs()
    # raw-mesh support: the bilateral filter sharpens smooth bends into creases; a real crease also separates the
    # RAW sample normals within SUPPORT_R*diag into two GEOMETRIC sides of the edge (not normal clusters: splitting
    # any normal set by normal similarity separates the means) whose area-weighted means
    # differ by >= SUPPORT_MIN*theta. A smooth bend gives only curvature x radius (~5 deg on the blob control).
    from scipy.spatial import cKDTree
    c0, n0 = region["P"], region["N"]  # area-uniform raw samples (big CAD faces have far centroids); band means
    # average the raw normal noise out; PCA-smoothed normals (Nref) would round the crease itself
    tree = cKDTree(c0)
    out = []
    for verts, closed in chains:
        P = V[verts]
        L = core_len(P, closed)
        if L < 0.02 * region["diag"] or len(verts) < 2:
            continue
        ks = [tuple(sorted((verts[i], verts[(i + 1) % len(verts)]))) for i in range(len(verts) - (0 if closed else 1))]
        ks = [k for k in ks if k in eang]
        if not ks:
            continue
        a = float(np.mean([eang[k] for k in ks]))
        fa = np.array([efaces[k][0] for k in ks])
        fb = np.array([efaces[k][1] for k in ks])
        s = (n[fa] @ dirs.T) * (n[fb] @ dirs.T) < 0
        sil = bool((s.mean(0) > 0.5).any())
        sup, spread = [], []
        for j in np.linspace(0, len(ks) - 1, min(len(ks), 12)).round().astype(int):
            mid = V0[list(ks[j])].mean(0)
            r = SUPPORT_R * region["diag"]
            idx = np.asarray(tree.query_ball_point(mid, 2 * r), np.int64)
            if len(idx) < 8:
                continue
            dd = np.linalg.norm(c0[idx] - mid, axis=1)
            # side by POSITION: a sample lies on side a if it is closer to side a's tangent plane
            side = np.abs((c0[idx] - mid) @ n[fa[j]]) <= np.abs((c0[idx] - mid) @ n[fb[j]])
            angs = []
            fl = []
            for sd in (side, ~side):  # side flatness: 1 - fraction of the side's samples on its dominant plane
                M = n0[idx[sd]]     # (raw normal within DOM_DEG of the most popular one; Nref blurs the planes)
                if len(M) < 4:
                    fl.append(1.0)
                    continue
                cnt = (M @ M.T >= math.cos(math.radians(DOM_DEG))).sum(1)
                fl.append(1.0 - float(cnt.max()) / len(M))
            spread.append(max(fl))
            for band in (dd <= 2 * r, dd <= r, dd > r):  # whole ball (support), inner, outer band (growth)
                A, B = idx[band & side], idx[band & ~side]
                if min(len(A), len(B)) < 3:  # sparse samples (a big CAD face): no reading for this band
                    angs.append(np.nan)
                    continue
                ma, mb = n0[A].sum(0), n0[B].sum(0)  # samples are area-uniform
                ma, mb = ma / max(np.linalg.norm(ma), 1e-30), mb / max(np.linalg.norm(mb), 1e-30)
                angs.append(math.degrees(math.acos(float(np.clip(ma @ mb, -1, 1)))))
            sup.append(angs)
        sup = np.asarray(sup, float).reshape(-1, 3)
        ok = np.isfinite(sup[:, 0])
        support = float(np.median(sup[ok, 0])) if ok.any() else 0.0
        okg = np.isfinite(sup[:, 1]) & np.isfinite(sup[:, 2])
        # no band reading anywhere (only sparse samples): growth unknown, judged by support and flatness alone
        growth = float(np.median(sup[okg, 2] / np.maximum(sup[okg, 1], 1e-6))) if okg.any() else 1.0
        flat = float(np.median(spread)) if spread else 90.0
        out.append({"family": FAMILY, "kind": "crease", "points": P.tolist(), "closed": bool(closed), "length": L,
                    "dihedral": a, "silhouette": sil, "support": support, "growth": growth, "flat": flat})
    return out


def core_len(P, closed):
    Q = np.vstack([P, P[:1]]) if closed else P
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())


def fit(candidate, region, res=None):
    """MDL curve model of one chain at tolerance res (default: level-0 resolution)."""
    res = core.level_res(0, region["diag"]) if res is None else res
    P = np.asarray(candidate["points"], float)
    Pr = CT.resample(P, max(8, min(400, int(candidate["length"] / max(res, 1e-12)))), closed=candidate["closed"])
    best, _ = CT.fit_curve(Pr, candidate["closed"], res / CT.TOL_VOX)
    p = dict(candidate)
    p["model"] = best["model"]
    p["mdl"] = {"params": best["params"], "p95_rel": best["p95_vox"] * res / CT.TOL_VOX / region["diag"],
                "describe": CT.describe(best["model"])}
    p["points"] = Pr.tolist()
    p["diag"] = region["diag"]
    loss = {"d_in": p["mdl"]["p95_rel"], "params": best["params"], "accepted": accept(p, region["diag"])}
    return p, loss


def accept(p, diag):
    return bool(p["model"]["type"] != "polyline" and p["length"] >= MIN_LEN_REL * diag and p["dihedral"] >= THETA_CREASE
                and p.get("support", 180.0) >= SUPPORT_MIN * THETA_CREASE
                and p.get("growth", 1.0) <= GROWTH_MAX and p.get("flat", 0.0) <= FLAT_MAX)


def search(region, **kw):
    """The whole crease network as one term: params = {"curves": [...], "diag"}; loss summarises acceptance."""
    curves = []
    for c in propose(region, **kw):
        p, loss = fit(c, region)
        p["accepted"] = loss["accepted"]
        curves.append(p)
    params = {"family": FAMILY, "kind": "network", "curves": curves, "diag": region["diag"]}
    acc = [c for c in curves if c["accepted"]]
    loss = {"n_curves": len(curves), "n_accepted": len(acc), "accepted": len(acc) > 0,
            "accepted_length_rel": sum(c["length"] for c in acc) / region["diag"]}
    return params, loss


def survives(c, level, diag):
    res = core.level_res(level, diag)
    return bool(c["length"] >= 4 * res and (c["silhouette"] or c["dihedral"] >= THETA_LEVEL[level]))


def emit(p, level, res=None):
    diag = p["diag"]
    res = core.level_res(level, diag) if res is None else res
    strokes = []
    for i, c in enumerate(p["curves"]):
        if not c.get("accepted", True) or not survives(c, level, diag):
            continue
        P = np.asarray(c["points"], float)
        best, _ = CT.fit_curve(P, c["closed"], res / CT.TOL_VOX)
        S = CT.sample_model(best["model"], c["closed"], max(res, 1e-3 * diag))
        strokes.append({"id": f"crease{i}", "kind": "feature", "points": np.round(S, 6).tolist(), "closed": bool(c["closed"]),
                        "weight": 1.0, "source": "auto", "describe": CT.describe(best["model"])})
    g ={"version": 1, "meta": {"model": "fymesher FS3 term library (curves)", "level": level,
                                "curves": [s.pop("describe") for s in strokes]},
         "strokes": strokes, "loops": []}
    return None, g


def describe(p):
    acc = [c for c in p["curves"] if c.get("accepted", True)]
    kinds = {}
    for c in acc:
        kinds[c["mdl"]["describe"]] = kinds.get(c["mdl"]["describe"], 0) + 1
    return f"crease network: {len(acc)} curves (" + ", ".join(f"{v} x {k}" for k, v in sorted(kinds.items())) + ")"


def term_diag(p):
    return p["diag"]


# ------------------------------------------------------------------ recovery against true feature curves

def _dist_curve(A, B):
    from scipy.spatial import cKDTree
    return float(cKDTree(B).query(A)[0].max())


def param_errors(fit_p, true_curves, diag, tol=0.02):
    """true_curves: list of point arrays. A true curve is recovered if some accepted found curve lies within tol*diag
    of it both ways (Hausdorff over the found curve's span)."""
    found = [np.asarray(c["points"]) for c in fit_p["curves"] if c.get("accepted", True)]
    tr = [np.asarray(t) for t in true_curves]
    from scipy.spatial import cKDTree
    hit = []
    for T in tr:
        dense = CT.resample(T, 200, closed=False)
        cov = np.zeros(len(dense), bool)
        for Fc in found:
            if _dist_curve(Fc, dense) <= tol * diag:
                cov |= cKDTree(Fc).query(dense)[0] <= tol * diag
        hit.append(float(cov.mean()))
    false = 0
    allT = np.concatenate([CT.resample(T, 200, closed=False) for T in tr]) if tr else np.zeros((0, 3))
    for Fc in found:
        if len(allT) == 0 or _dist_curve(Fc, allT) > tol * diag:
            false += 1
    return {"recall": float(np.mean([h >= 0.9 for h in hit])) if hit else 1.0, "coverage": hit, "false": false,
            "n_true": len(tr), "n_found": len(found)}


def recovered(err):
    return bool(err["recall"] >= 1.0 and err["false"] == 0)
