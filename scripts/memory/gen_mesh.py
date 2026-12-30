"""Seeded procedural test meshes as GLB (memory acceptance harness, scripts/memory/).
usage: gen_mesh.py out.glb ico|box N [--inner R] [--holes FRAC] [--noise AMP] [--seed S]
  ico N : icosphere, N subdivisions (20*4^N tris);  box N : cube, N x N grid per side (12 N^2 tris, 90 deg creases)
  --inner R : add an inner copy scaled by R (double-shell HIGH stand-in)
  --holes F : drop a seeded fraction F of the OUTER shell faces (exercises repairs + seal)
  --noise A : seeded radial jitter of amplitude A (relative) on every vertex"""
import sys, json, struct
import numpy as np

def icosphere(sub):
    g = (1 + 5 ** 0.5) / 2
    p = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g],
                  [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
                  [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]], np.int64)
    p /= np.linalg.norm(p, axis=1)[:, None]
    for _ in range(sub):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e.sort(axis=1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        mid = p[u[:, 0]] + p[u[:, 1]]
        mid /= np.linalg.norm(mid, axis=1)[:, None]
        m = inv.reshape(3, -1) + len(p)
        p = np.concatenate([p, mid])
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = m[0], m[1], m[2]
        f = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)])
    return p, f

def write_glb(path, p, f):
    pos = p.astype('<f4').tobytes()
    idx = f.astype('<u4').tobytes()
    pad = lambda b, c=b'\0': b + c * ((4 - len(b) % 4) % 4)
    gj = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
          "buffers": [{"byteLength": len(pos) + len(idx)}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos), "target": 34962},
                          {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx), "target": 34963}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(p), "type": "VEC3",
                         "min": p.min(0).astype(np.float32).tolist(), "max": p.max(0).astype(np.float32).tolist()},
                        {"bufferView": 1, "componentType": 5125, "count": f.size, "type": "SCALAR"}]}
    js = pad(json.dumps(gj).encode(), b' ')
    bin_ = pad(pos + idx)
    with open(path, 'wb') as o:
        o.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        o.write(struct.pack('<II', len(js), 0x4E4F534A)); o.write(js)
        o.write(struct.pack('<II', len(bin_), 0x004E4942)); o.write(bin_)

def box(n):
    g = np.linspace(-1, 1, n + 1)
    u, v = np.meshgrid(g, g, indexing='ij')
    ps, fs = [], []
    base = 0
    for ax in range(3):
        for sgn in (1.0, -1.0):
            q = np.zeros((n + 1, n + 1, 3))
            q[..., ax] = sgn; q[..., (ax + 1) % 3] = u; q[..., (ax + 2) % 3] = v
            ps.append(q.reshape(-1, 3))
            i = np.arange(n)[:, None] * (n + 1) + np.arange(n)[None, :]
            a, b, c, d = i, i + n + 1, i + n + 2, i + 1
            t = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
            if sgn < 0:
                t = t[:, ::-1]
            fs.append(t + base); base += (n + 1) ** 2
    p = np.concatenate(ps); f = np.concatenate(fs)
    # weld the duplicated cube-edge vertices exactly (rounded grid keys)
    k = np.round(p * 1e9).astype(np.int64)
    _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order))
    p = p[first[order]]; f = rank[inv.reshape(-1)][f]
    # orientation: outward normals (flip faces whose normal points inward)
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    nrm = np.cross(b - a, c - a); out = (nrm * (a + b + c)).sum(1) < 0
    f[out] = f[out][:, ::-1]
    return p, f

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('kind', choices=['ico', 'box']); ap.add_argument('n', type=int)
ap.add_argument('--inner', type=float); ap.add_argument('--holes', type=float, default=0.0)
ap.add_argument('--noise', type=float, default=0.0); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
p, f = icosphere(a.n) if a.kind == 'ico' else box(a.n)
if a.noise > 0:
    p = p * (1 + a.noise * rng.uniform(-1, 1, len(p)))[:, None]
if a.holes > 0:
    f = f[rng.uniform(0, 1, len(f)) >= a.holes]
if a.inner:
    f = np.concatenate([f, f + len(p)]); p = np.concatenate([p, p * a.inner])
write_glb(a.out, p, f)
print(a.out, len(p), "verts", len(f), "tris")
