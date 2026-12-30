#!/usr/bin/env python3
"""FYM-A15: independent seam / watertight / UV-orientation counter for a textured glTF / GLB (no fymesher code).

Usage: a15_seamcheck.py <mesh.glb|gltf>   -> one JSON line

Welds bitwise-equal 3D positions (after node transforms, rounded to 1e-9), then counts over the welded edges:
`boundary` (one face), `nonmanifold` (three or more faces), `seam` (two faces whose UVs at a shared endpoint differ by
more than 1e-5 in either component), `charts` (faces joined across two-face non-seam edges), `uv_neg` / `uv_pos`
(faces with negative / positive signed UV area; a UV flip turns one into the other), `watertight` (no boundary, no
non-manifold edge). The glTF loader is scripts/attrs/tex_err.py's. System python3 with numpy, scipy, PIL; reads only.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tex_err import load_gltf  # noqa: E402


def find(p, x):
    while p[x] != x:
        p[x] = p[p[x]]
        x = p[x]
    return x


def check(path):
    P, UV, _M, _mats = load_gltf(path)
    nf = len(P)
    flat = np.round(P.reshape(-1, 3), 9)
    _, vid = np.unique(flat, axis=0, return_inverse=True)
    vid = vid.reshape(nf, 3)
    a = np.concatenate([vid[:, 0], vid[:, 1], vid[:, 2]])
    b = np.concatenate([vid[:, 1], vid[:, 2], vid[:, 0]])
    fa = np.concatenate([np.arange(nf)] * 3)
    ka = np.concatenate([np.zeros(nf, int), np.ones(nf, int), np.full(nf, 2)])
    kb = (ka + 1) % 3
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * (int(vid.max()) + 1) + hi
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    counts = np.diff(np.r_[starts, len(ks)])
    boundary = int(np.sum(counts == 1))
    nonmanifold = int(np.sum(counts >= 3))
    parent = list(range(nf))
    seam = 0
    for s in starts[counts == 2]:
        i, j = order[s], order[s + 1]
        f, g = fa[i], fa[j]
        # UV of each face at the low and high endpoint
        def uv_at(e):
            ff = fa[e]
            ua, ub = UV[ff, ka[e]], UV[ff, kb[e]]
            return (ua, ub) if a[e] <= b[e] else (ub, ua)
        (u1l, u1h), (u2l, u2h) = uv_at(i), uv_at(j)
        if np.any(np.abs(u1l - u2l) > 1e-5) or np.any(np.abs(u1h - u2h) > 1e-5):
            seam += 1
        else:
            rf, rg = find(parent, f), find(parent, g)
            if rf != rg:
                parent[max(rf, rg)] = min(rf, rg)
    charts = len({find(parent, f) for f in range(nf)})
    d1, d2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]
    sa = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    return dict(faces=nf, boundary=boundary, nonmanifold=nonmanifold, seam=seam, charts=charts,
                uv_neg=int(np.sum(sa < 0)), uv_pos=int(np.sum(sa > 0)), watertight=boundary == 0 and nonmanifold == 0)


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1])))
