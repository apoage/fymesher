#!/usr/bin/env python3
"""Horizontal (y = c) cross-section loops of a GLB mesh: closed polylines with their centroid, extent and length.
python -I slice_loops_v01.py <mesh.glb> <y> [<y> ...]  -> JSON list per y. Own code (numpy)."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_np

V, F = glb_np.load(sys.argv[1])
out = {}
for ys in sys.argv[2:]:
    c = float(ys)
    d = V[:, 1] - c
    d[np.abs(d) < 1e-12] = 1e-12
    s = np.sign(d[F])
    cross = F[(s.min(1) < 0) & (s.max(1) > 0)]
    segs = []
    keyp = {}
    def pt(a, b):
        k = (min(a, b), max(a, b))
        if k not in keyp:
            t = d[a] / (d[a] - d[b]); keyp[k] = V[a] + t * (V[b] - V[a])
        return k
    for t in cross:
        ks = []
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            if (d[a] > 0) != (d[b] > 0):
                ks.append(pt(a, b))
        if len(ks) == 2:
            segs.append(ks)
    adj = {}
    for a, b in segs:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    seen = set(); loops = []
    for s0 in adj:
        if s0 in seen: continue
        chain = [s0]; seen.add(s0); prev = None; cur = s0
        while True:
            nx = [x for x in adj[cur] if x != prev and x not in seen]
            if not nx: break
            prev, cur = cur, nx[0]; seen.add(cur); chain.append(cur)
        closed = s0 in adj[cur] and len(chain) > 2
        P = np.array([keyp[k] for k in chain])
        L = float(np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0), axis=1).sum())
        loops.append({"n": len(chain), "closed": bool(closed), "centroid": P.mean(0).round(4).tolist(), "len": round(L, 4),
                      "xmin": round(float(P[:, 0].min()), 4), "xmax": round(float(P[:, 0].max()), 4), "pts": P.round(5).tolist()})
    loops.sort(key=lambda l: -l["len"])
    out[ys] = loops
json.dump(out, sys.stdout)
