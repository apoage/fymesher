"""Count singularities of a `fymesher field` output by region (barrel, HIGH frame: Y up, axis x = z = 0, top y ~ +0.50,
bottom ~ -0.50): rim (within 0.045 m of top/bottom, r > 0.30 m), lid (within 0.045 of top/bottom, r <= 0.30), body.
python -I sing_regions_v01.py <field dir>"""
import json, sys
import numpy as np
S = json.load(open(sys.argv[1] + "/singularities.json"))["singularities"]
P = np.array([s["position"] for s in S]).reshape(-1, 3)
I = np.array([s["index4"] for s in S])
y, r = P[:, 1], np.hypot(P[:, 0], P[:, 2])
end = (np.abs(y - 0.50) < 0.045) | (np.abs(y + 0.50) < 0.045)
reg = np.where(end & (r > 0.30), "rim", np.where(end, "lid", "body"))
out = {k: {"n": int((reg == k).sum()), "pos": int(((reg == k) & (I > 0)).sum()), "neg": int(((reg == k) & (I < 0)).sum()),
           "big(|i|>1)": int(((reg == k) & (np.abs(I) > 1)).sum())} for k in ("rim", "lid", "body")}
print(json.dumps({"total": len(S), "regions": out}))
