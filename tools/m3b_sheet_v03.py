#!/usr/bin/env python3
"""M3B rework-1 sheet: one prop, route-B arm (rb, guarded) LOD0..2 quads in 4 orthographic views each (grey quads,
orange triangles, black edges); each row says which route the LOD came from (route_b_report.json) and the numbers
(gate_table_v03.json if present). usage: m3b_sheet_v03.py PROP_DIR OUT.jpg TITLE [ARM]"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

d, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
arm = sys.argv[4] if len(sys.argv) > 4 else "rb"
rbr = None
try:
    rbr = json.load(open(os.path.join(d, arm, "route_b_report.json")))
except Exception:
    pass
rows = {}
try:
    for r in json.load(open(os.path.join(os.path.dirname(d.rstrip("/")), "gate_table_v03.json")))["rows"]:
        if r["prop"] == os.path.basename(d.rstrip("/")) and r["arm"] == arm:
            rows[r["lod"]] = r
except Exception:
    pass
views = [("front +z", np.eye(3)), ("side +x", np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])), ("top +y", np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])),
         ("back -z", np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]))]
fig, axs = plt.subplots(3, 4, figsize=(16, 12))
for L in range(3):
    V, F = [], []
    p = os.path.join(d, arm, "lod%d_quads_v01.obj" % L)
    if os.path.exists(p):
        for line in open(p):
            if line.startswith("v "): V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "): F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    V = np.array(V) if V else np.zeros((1, 3))
    lab = "LOD%d" % L
    if rbr and L < len(rbr["lods"]):
        c = rbr["lods"][L]
        lab += ": " + c["chosen"]
        if c.get("runs"):
            r0 = c["runs"][-1]
            lab += " (layout x%s, forced %.0f %%, fits budget %s)" % (r0.get("layout_scale_rel"), 100 * (r0.get("layout") or {}).get("forced_area_share", 0), r0.get("quant_fits_budget"))
    if L in rows:
        r = rows[L]
        lab += " | %s / %s tris, quads %s, Haus %s mm, IoU %s" % (r["tris"], r["budget"], r["quad_share"], r["haus_mm"], r["iou_mean"])
    for k, (name, R) in enumerate(views):
        ax = axs[L][k]
        P = V @ R.T
        polys, cols, depth = [], [], []
        for f in F:
            q = P[f]
            n = np.cross(q[1] - q[0], q[2] - q[0]); nz = n[2] / (np.linalg.norm(n) + 1e-30)
            if nz <= 0: continue
            polys.append(q[:, :2]); depth.append(q[:, 2].mean())
            cols.append((0.35 + 0.55 * nz,) * 3 if len(f) == 4 else (1.0, 0.6, 0.2))
        o = np.argsort(depth)
        ax.add_collection(PolyCollection([polys[i] for i in o], facecolors=[cols[i] for i in o], edgecolors="k", linewidths=0.35))
        ax.set_xlim(P[:, 0].min(), P[:, 0].max()); ax.set_ylim(P[:, 1].min(), P[:, 1].max())
        ax.set_aspect("equal"); ax.axis("off")
        if k == 0: ax.set_title(lab, loc="left", fontsize=9)
fig.suptitle(title, fontsize=11)
plt.tight_layout(); plt.savefig(out, dpi=55, pil_kwargs={"quality": 80})
print(out, os.path.getsize(out))
