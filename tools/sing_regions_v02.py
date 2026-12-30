"""Singularities of a `fymesher field` output by barrel region (HIGH frame: Y up, axis x = z = 0, top y ~ +0.50, bottom
~ -0.50): rim (within 0.045 m of top / bottom, r > 0.30 m), top_lid / bottom_lid (same bands, r <= 0.30), body.
v02 of sing_regions_v01.py: the lids are split (the rework-1 gate: <= 4 on the bottom lid).
python -I sing_regions_v02.py <field dir>"""
import json
import sys

import numpy as np

S = json.load(open(sys.argv[1] + "/singularities.json"))["singularities"]
P = np.array([s["position"] for s in S]).reshape(-1, 3)
I = np.array([s["index4"] for s in S])
y, r = P[:, 1], np.hypot(P[:, 0], P[:, 2])
top, bot = np.abs(y - 0.50) < 0.045, np.abs(y + 0.50) < 0.045
reg = np.where((top | bot) & (r > 0.30), "rim", np.where(top, "top_lid", np.where(bot, "bottom_lid", "body")))
out = {k: {"n": int((reg == k).sum()), "pos": int(((reg == k) & (I > 0)).sum()), "neg": int(((reg == k) & (I < 0)).sum()),
           "net_quarters": int(I[reg == k].sum())} for k in ("rim", "top_lid", "bottom_lid", "body")}
print(json.dumps({"total": len(S), "net_quarters": int(I.sum()), "regions": out}))
