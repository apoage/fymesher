#!/usr/bin/env python3
"""Render a quad OBJ (fymesher lod*_quads_v01.obj): 4 orthographic views, shaded faces, quad edges black, triangles
orange. usage: rb_quads_view_v01.py IN.obj OUT.png [title]"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
V, F = [], []
for line in open(sys.argv[1]):
    if line.startswith("v "): V.append([float(x) for x in line.split()[1:4]])
    elif line.startswith("f "): F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
V = np.array(V)
views = [("front +z", np.eye(3)), ("side +x", np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])), ("top +y", np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])),
         ("back -z", np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]))]
fig, axs = plt.subplots(1, 4, figsize=(24, 6.5))
for ax, (name, R) in zip(axs, views):
    P = V @ R.T
    polys, cols, depth = [], [], []
    for f in F:
        p = P[f]
        n = np.cross(p[1] - p[0], p[2] - p[0]); nz = n[2] / (np.linalg.norm(n) + 1e-30)
        if nz <= 0: continue
        polys.append(p[:, :2]); depth.append(p[:, 2].mean())
        cols.append((0.35 + 0.55 * nz,) * 3 if len(f) == 4 else (1.0, 0.6, 0.2))
    o = np.argsort(depth)
    ax.add_collection(PolyCollection([polys[i] for i in o], facecolors=[cols[i] for i in o], edgecolors="k", linewidths=0.4))
    ax.set_xlim(P[:, 0].min(), P[:, 0].max()); ax.set_ylim(P[:, 1].min(), P[:, 1].max())
    ax.set_aspect("equal"); ax.set_title(name); ax.axis("off")
if len(sys.argv) > 3: fig.suptitle(sys.argv[3])
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=70)
