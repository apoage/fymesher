"""Rework-2 diagnosis: why each singularity of a `fymesher field` run is there. Per singularity: region (barrel bands
as sing_regions_v02), |angle defect| at its vertex (cone), distance to the nearest feature-chain end / junction (chain
ends put singularities on a field), distance to the nearest feature edge. Prints counts per cause and region.
python -I sing_cause_v01.py <mesh.glb> <field dir> [--list]"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import glb_np  # noqa: E402

V, F = glb_np.load(sys.argv[1])
fd = sys.argv[2]
S = json.load(open(fd + "/singularities.json"))["singularities"]
E = np.array(json.load(open(fd + "/features.json"))["edges"], np.int64).reshape(-1, 2)
nv = len(V)
ang = np.zeros(nv)
for k in range(3):
    a, b, c = V[F[:, k]], V[F[:, (k + 1) % 3]], V[F[:, (k + 2) % 3]]
    u, w = b - a, c - a
    cs = (u * w).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-300)
    np.add.at(ang, F[:, k], np.arccos(np.clip(cs, -1, 1)))
K = np.degrees(2 * np.pi - ang)
deg = np.bincount(E.ravel(), minlength=nv) if len(E) else np.zeros(nv, int)
ends = np.nonzero((deg == 1) | (deg >= 3))[0]
fv = np.unique(E.ravel()) if len(E) else np.zeros(0, int)
te = cKDTree(V[ends]) if len(ends) else None
tf = cKDTree(V[fv]) if len(fv) else None
me = np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1).mean()
rows = []
for s in S:
    v = s["vertex"]
    p = V[v]
    y, r = p[1], np.hypot(p[0], p[2])
    top, bot = abs(y - 0.5) < 0.045, abs(y + 0.5) < 0.045
    reg = "rim" if (top or bot) and r > 0.30 else ("top_lid" if top else ("bottom_lid" if bot else "body"))
    de = te.query(p)[0] / me if te is not None else 99
    df = tf.query(p)[0] / me if tf is not None else 99
    cause = "cone" if abs(K[v]) > 30 else ("chain_end" if de <= 1.5 else ("near_feature" if df <= 1.5 else "free"))
    rows.append((reg, cause, s["index4"], round(float(K[v]), 1), round(float(de), 2), round(float(df), 2), v))
out = {}
for reg, cause, *_ in rows:
    out.setdefault(reg, {}).setdefault(cause, 0)
    out[reg][cause] += 1
print(json.dumps({"total": len(S), "by_region_cause": out, "chain_ends": int(len(ends)), "mean_edge": round(float(me), 5)}))
if "--list" in sys.argv:
    for r in sorted(rows):
        print(r)
