#!/usr/bin/env python3
"""Render a route-B layout dump (FYM_RB_DUMP dir): 4 orthographic views, faces shaded, invalid regions yellow, cuts:
features black, traces red, repair traces blue. usage: rb_dump_view_v01.py DIR OUT.png [zoom_center_x,y,z,radius]"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
d, out = sys.argv[1], sys.argv[2]
V, F = [], []
for line in open(f"{d}/mesh.obj"):
    if line.startswith("v "): V.append([float(x) for x in line.split()[1:4]])
    elif line.startswith("f "): F.append([int(x) - 1 for x in line.split()[1:4]])
V, F = np.array(V), np.array(F)
cuts = np.array([[int(x) for x in l.split()] for l in open(f"{d}/cuts.txt")]) if open(f"{d}/cuts.txt").read().strip() else np.zeros((0, 3), int)
inv = set(int(l.split()[0]) for l in open(f"{d}/invalid_faces.txt") if l.strip())
zoom = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
views = [("front +z", np.eye(3)), ("side +x", np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])), ("top +y", np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])),
         ("back -z", np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]))]
fig, axs = plt.subplots(1, 4, figsize=(24, 6.5))
for ax, (name, R) in zip(axs, views):
    P = V @ R.T
    tri = P[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nz = n[:, 2] / (np.linalg.norm(n, axis=1) + 1e-30)
    vis = nz > 0
    order = np.argsort(tri[:, :, 2].mean(1))
    order = order[vis[order]]
    col = np.stack([0.35 + 0.55 * nz] * 3, 1)
    for i in range(len(F)):
        if i in inv: col[i] = [1.0, 0.85, 0.1]
    ax.add_collection(PolyCollection(tri[order][:, :, :2], facecolors=col[order], edgecolors="none"))
    # cut edges on visible faces only (both endpoints on a visible face)
    visv = np.zeros(len(V), bool); visv[F[vis].ravel()] = True
    for cls, c, w in [(0, "k", 1.2), (1, "r", 1.0), (2, "b", 1.0)]:
        e = cuts[(cuts[:, 2] == cls)] if len(cuts) else cuts
        e = e[visv[e[:, 0]] & visv[e[:, 1]]] if len(e) else e
        if len(e): ax.add_collection(LineCollection(P[e[:, :2]][:, :, :2], colors=c, linewidths=w))
    if zoom:
        c = np.array(zoom[:3]) @ R.T; r = zoom[3]
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r)
    else:
        ax.set_xlim(P[:, 0].min(), P[:, 0].max()); ax.set_ylim(P[:, 1].min(), P[:, 1].max())
    ax.set_aspect("equal"); ax.set_title(name); ax.axis("off")
plt.tight_layout(); plt.savefig(out, dpi=70)
